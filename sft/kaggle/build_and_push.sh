#!/usr/bin/env bash
# Assemble (and optionally push) the Kaggle payload + the kernel that runs it.
#
# R3-2g INVARIANT — PUSH=1 MEANS PUSH OR FAIL. This script cannot reach exit 0 on a requested
# push unless Kaggle was afterwards READ BACK and holds bytes identical to what was staged.
# The bug that forced this unit: `SMOKE=1 PUSH=1` found no kaggle.json, printed "No push" and
# exited 0 — so the operator launched a run against the STALE R2f-era kernel still resident under
# the committed metadata id, and nothing anywhere said the upload had never happened. A no-op that
# reports success is the failure class; every path that could produce one is closed below.
#
#   bash sft/kaggle/build_and_push.sh --dry-run --out /tmp/p   # assemble payload only
#   bash sft/kaggle/build_and_push.sh                          # assemble + stage; [push] SKIPPED (PUSH=0)
#   SMOKE=1 PUSH=1 bash sft/kaggle/build_and_push.sh           # smoke flag, push, READBACK-verify
#   KERNEL=kernel_r3.py PUSH=1 bash sft/kaggle/build_and_push.sh
#   PREF=1 PUSH=1 bash sft/kaggle/build_and_push.sh            # PROBE (default): observe, train NOTHING
#   PREF=1 PROBE=0 PUSH=1 bash sft/kaggle/build_and_push.sh    # TRAIN — only after r3_pref_probe.py
#
# sft/kaggle/.push/ is the ONLY supported push path. The committed sft/kaggle/kernel-metadata.json
# is a SENTINEL whose code_file does not exist, so a bare `kaggle kernels push` from sft/kaggle/
# fails loudly instead of shipping an unstaged, unpinned kernel under a stale id (STEP 4).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
KDIR="$ROOT/sft/kaggle"
OUT="$KDIR/dataset"
STAGE="${STAGE:-$KDIR/.push}"
DRY=0
# The kernel to push. NOT read from the committed kernel-metadata.json — that file is the
# raw-push sentinel now, and inheriting an id/code_file across kernels is exactly how a baseline
# push landed on the R2f kernel id.
# R3-2v: CAND=1 stages the SAMPLED candidate kernel. It has no screen path and no arm path, so it
# carries neither SCREEN_N_LINE nor ARM_FLAG_LINE — the marker set is chosen by CAND below, and the
# CAND=0 path is left byte-for-byte as it was.
# R3-3p: PREF=1 stages the PREFERENCE-TRAINING kernel. Same dialect as CAND — its own kernel, its
# own marker (PROBE_FLAG_LINE), and neither SCREEN_N_LINE nor ARM_FLAG_LINE, so the CAND=0 baseline
# path is left byte-for-byte as it was.
CAND="${CAND:-0}"
PREF="${PREF:-0}"
# CAND and PREF select DIFFERENT kernels, so an `elif` would silently stage one and drop the other —
# a request that cannot be honoured reporting exit 0, which is the failure class this script exists
# to close. Name it instead.
if [ "$CAND" = "1" ] && [ "$PREF" = "1" ]; then
  echo "[stage] CAND=1 and PREF=1 select different kernels (kernel_r3_cand.py vs" \
       "kernel_r3_pref.py) — refusing to stage one and silently ignore the other." >&2
  exit 2
fi
if [ "$CAND" = "1" ]; then
  KERNEL="${KERNEL:-kernel_r3_cand.py}"
elif [ "$PREF" = "1" ]; then
  KERNEL="${KERNEL:-kernel_r3_pref.py}"
else
  KERNEL="${KERNEL:-kernel_r3_baseline.py}"
fi
KAGGLE_OWNER="${KAGGLE_OWNER:-nvatopoulos}"
# Bounded readback poll: Kaggle can lag a few seconds behind a push. Never pass on timeout.
READBACK_TRIES="${READBACK_TRIES:-5}"
READBACK_SLEEP="${READBACK_SLEEP:-6}"

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

# --dry-run assembles and pushes NOTHING. Combining it with PUSH=1 is a request that cannot be
# honoured, so it is an error rather than a silently unperformed push.
if [ "$DRY" = "1" ] && [ "${PUSH:-0}" = "1" ]; then
  echo "[push] --dry-run and PUSH=1 are contradictory — refusing to exit 0 on an unperformed push" >&2
  exit 2
fi

# Manifest-driven assembly + hash verification (fails hard on missing/drifted file).
python "$KDIR/payload.py" build --out "$OUT"

if [ "$DRY" = "1" ]; then
  echo "dry-run: payload assembled at $OUT (no kernel edit, no push)"
  exit 0
fi

# --- STAGE the kernel that will actually be pushed (R3-2f) ----------------------------------
# Editing the repo copy is forbidden: kernel_r2f.py and kernel_r3.py are PAYLOAD files with frozen
# sha256s, so mutating them makes the next build fail on hash drift. Copy to $STAGE, rewrite THERE,
# push from THERE. Repo files stay pristine.
CODE_FILE="$KERNEL"
[ -f "$KDIR/$CODE_FILE" ] || { echo "KERNEL=$CODE_FILE not found in $KDIR" >&2; exit 2; }
# R3-3p: NEVER OVERWRITE AN EXISTING STAGED PATH. The default sft/kaggle/.push is gitignored
# scratch and is recycled exactly as before. An OVERRIDDEN STAGE — which is how the offline staging
# rehearsal gets two independent temp dirs instead of sharing one .push (the R3-3g flake suspect) —
# must be fresh, so a rehearsal can never land on, or wipe, a path that already holds a staged push.
if [ "$STAGE" != "$KDIR/.push" ] && [ -n "$(ls -A "$STAGE" 2>/dev/null)" ]; then
  echo "[stage] STAGE=$STAGE already exists and is NOT empty — refusing to overwrite a staged" \
       "path. Point STAGE at a fresh directory." >&2
  exit 2
fi
rm -rf "$STAGE"; mkdir -p "$STAGE"
cp "$KDIR/$CODE_FILE" "$STAGE/$CODE_FILE"
# R3-2q-b: normalize to LF HERE, before any marker is counted, rewritten or read back. On Windows the
# checked-out working copy is CRLF, so a `# MARKER$` regex matches nothing under GNU grep (the CR sits
# between the marker and end-of-line) while MSYS grep tolerates it — i.e. the marker assertions would
# pass on the host and fail in the hermetic container, or worse, silently no-op somewhere else. The
# artifact was already normalized at the END of staging (D49); doing it FIRST makes every rewrite and
# every readback in between line-ending-independent.
python -c "import sys;p=sys.argv[1];b=open(p,'rb').read();open(p,'wb').write(b.replace(b'\r\n',b'\n').replace(b'\r',b'\n'))" "$STAGE/$CODE_FILE"

# --- STEP 3: metadata is DERIVED from the staged kernel, never inherited ---------------------
# id/title carry the staged kernel's OWN unit tag, so a baseline push can no longer land on the
# R2f-era kernel id. The generator also asserts the staged file exists and that its identity line
# names THIS code_file — a kernel whose announced identity disagrees with the file being pushed is
# a mismatch that must die here, before anything is uploaded.
KERNEL_ID="$(
  STAGE="$STAGE" CODE_FILE="$CODE_FILE" KAGGLE_OWNER="$KAGGLE_OWNER" python - <<'PY'
import json, os, re, sys
stage, code_file, owner = os.environ["STAGE"], os.environ["CODE_FILE"], os.environ["KAGGLE_OWNER"]
path = os.path.join(stage, code_file)
if not os.path.isfile(path):
    sys.exit(f"[meta] staged code_file {code_file} does not exist in {stage}")
src = open(path, encoding="utf-8").read()
unit = re.search(r'^KERNEL_UNIT = "([^"]+)"', src, re.M)
if not unit:
    sys.exit(f"[meta] {code_file} declares no KERNEL_UNIT — cannot derive a kernel id from it")
ident = re.search(r'^KERNEL_IDENTITY = f"\[kernel\] unit=\{KERNEL_UNIT\} script=([^"]+)"', src, re.M)
if not ident:
    sys.exit(f"[meta] {code_file} has no KERNEL_IDENTITY line to check the unit tag against")
if ident.group(1) != code_file:
    sys.exit(f"[meta] unit/kernel mismatch: pushing {code_file} but its identity announces "
             f"script={ident.group(1)} — metadata and kernel disagree, refusing to push")
unit = unit.group(1)
stem = code_file[:-3]
stem = stem[len("kernel_"):] if stem.startswith("kernel_") else stem
slug = re.sub(r"[^a-z0-9]+", "-", f"rtlforge-{unit}-{stem}".lower()).strip("-")
json.dump({
    "id": f"{owner}/{slug}",
    "title": slug,
    "code_file": code_file,
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "dataset_sources": [f"{owner}/rtlforge-sft-r2e"],
    "competition_sources": [],
    "kernel_sources": [],
}, open(os.path.join(stage, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
print(f"[meta] derived {owner}/{slug} from {code_file} (unit={unit})", file=sys.stderr)
print(f"{owner}/{slug}")
PY
)"

# --- R3-2q-b: every marker rewrite is COUNTED and READ BACK ----------------------------------
# The failure this closes: `sed -i -E` that matches ZERO lines exits 0 and changes nothing, and one
# that matches SEVERAL rewrites them all — both silently. Only the SCREEN_N!=0 case was ever
# verified, so the mode a run would execute could be decided by a no-op nobody saw. Now each marker
# must appear EXACTLY once before the rewrite, and the rewritten line must read back VERBATIM after.
assert_one_marker() {   # assert_one_marker <MARKER>
  local n
  # [[:space:]]*$ tolerates a stray CR even though the staged file is normalized above — this guard
  # must never be the thing that silently stops matching.
  n="$(grep -cE "# $1[[:space:]]*\$" "$STAGE/$CODE_FILE" || true)"
  [ "$n" = "1" ] || {
    echo "[stage] $1: expected EXACTLY 1 marker line in $CODE_FILE, found $n — refusing to push a" \
         "kernel whose run mode cannot be pinned (0 = the rewrite would be a silent no-op;" \
         ">1 = every copy is rewritten and the last one silently wins)" >&2
    exit 3
  }
}
assert_readback() {     # assert_readback <MARKER> <exact expected line>
  grep -qxF "$2" "$STAGE/$CODE_FILE" || {
    echo "[stage] $1 READBACK FAILED — the staged kernel does not contain the line that was" \
         "requested. Expected verbatim:" >&2
    echo "    $2" >&2
    echo "  got:" >&2
    grep -E "# $1\$" "$STAGE/$CODE_FILE" >&2 || echo "    (no line carrying this marker)" >&2
    exit 3
  }
  echo "[stage] $2"
}

SMOKE="${SMOKE:-0}"
[ "$SMOKE" = "1" ] && FLAG=True || FLAG=False
# R3-3p: kernel_r3_pref.py has NO smoke path and therefore carries no SMOKE_FLAG_LINE. Asserting a
# marker that must not exist would abort a CORRECT push — the mirror of the failure
# assert_one_marker was written for (the same reasoning the CAND branch already applies to
# SCREEN_N_LINE / ARM_FLAG_LINE). Every non-PREF push is byte-for-byte as it was.
if [ "$PREF" != "1" ]; then
  assert_one_marker SMOKE_FLAG_LINE
  sed -i -E "s/^SMOKE = (True|False).*# SMOKE_FLAG_LINE/SMOKE = ${FLAG}   # SMOKE_FLAG_LINE/" "$STAGE/$CODE_FILE"
  assert_readback SMOKE_FLAG_LINE "SMOKE = ${FLAG}   # SMOKE_FLAG_LINE"
fi
# R3-2o determinism screen: SCREEN_N>0 makes the kernel regenerate the first N public tasks under
# the LEG-A load config into a SEPARATE artifact. Only kernel_r3_baseline.py carries the line, so
# the sed is a no-op elsewhere — hence the explicit verify when a screen was actually asked for.
SCREEN_N="${SCREEN_N:-0}"
if [ "$SMOKE" = "1" ] && [ "$SCREEN_N" != "0" ]; then
  echo "SMOKE=1 with SCREEN_N=${SCREEN_N} is contradictory: SMOKE returns before the screen runs" >&2
  exit 2
fi
# R3-2t ARM: regenerate the SAME 197 leg-A tasks under the SAME load config into r3_arm_preds.jsonl.
# BAKED, not env-passed — a Kaggle session inherits nothing from this shell (the R3-2q-b lesson).
ARM="${ARM:-0}"
[ "$ARM" = "1" ] && ARMFLAG=True || ARMFLAG=False
if [ "$ARMFLAG" = "True" ] && { [ "$SMOKE" = "1" ] || [ "$SCREEN_N" != "0" ]; }; then
  echo "ARM=1 with SMOKE=${SMOKE} / SCREEN_N=${SCREEN_N} is contradictory: each returns early" >&2
  exit 2
fi
# R3-2v: same dialect for the CANDIDATE run. Each path writes its own artifact and returns, so any
# pair would silently hand back the FIRST path's file under the SECOND path's name.
if [ "$CAND" = "1" ] && { [ "$SMOKE" = "1" ] || [ "$SCREEN_N" != "0" ] || [ "$ARM" = "1" ]; }; then
  echo "CAND=1 with SMOKE=${SMOKE} / SCREEN_N=${SCREEN_N} / ARM=${ARM} is contradictory: each" \
       "writes its own artifact and returns. Pick exactly one path." >&2
  exit 2
fi
if [ "$CAND" = "1" ]; then
  # kernel_r3_cand.py carries CAND_FLAG_LINE and NEITHER of the two below. Asserting a marker that
  # must not exist would abort a CORRECT push, which is the mirror of the failure assert_one_marker
  # was written for — so the cand path asserts its OWN marker, just as loudly (exit 3 when absent).
  assert_one_marker CAND_FLAG_LINE
  sed -i -E "s/^CAND = (True|False).*# CAND_FLAG_LINE/CAND = True   # CAND_FLAG_LINE/" "$STAGE/$CODE_FILE"
  assert_readback CAND_FLAG_LINE "CAND = True   # CAND_FLAG_LINE"
  # R3-2w-a: SHARD="i/N" splits generation across sessions (D76). BAKED exactly like CAND and for
  # exactly the same reason — an env-only SHARD never reaches a Kaggle session, so the run would
  # silently generate the WHOLE 82-problem selection in a session budgeted for half of it and blow
  # the 9.0h ceiling all over again. Empty SHARD stages the unsharded R3-2v behaviour unchanged.
  SHARD="${SHARD:-}"
  case "$SHARD" in
    ""|[0-9]*/[0-9]*) ;;
    *) echo "[stage] SHARD=${SHARD} is malformed: expected 'i/N' (e.g. 0/2) or empty" >&2; exit 2 ;;
  esac
  assert_one_marker SHARD_FLAG_LINE
  sed -i -E "s|^SHARD = \".*\".*# SHARD_FLAG_LINE|SHARD = \"${SHARD}\"   # SHARD_FLAG_LINE|" "$STAGE/$CODE_FILE"
  assert_readback SHARD_FLAG_LINE "SHARD = \"${SHARD}\"   # SHARD_FLAG_LINE"
  # R3-3f: SEGMENT picks WHICH pinned ids artifact the kernel reads (D94). BAKED for the third
  # time and for the third identical reason — a Kaggle session inherits no operator environment
  # (R3-2q-b), so a segment chosen in this shell has to arrive as kernel SOURCE or not at all.
  #
  # SEGMENT UNSET STAGES EXACTLY WHAT IT STAGED BEFORE THIS BLOCK EXISTED: no marker is asserted,
  # no sed runs, so the segment-1 bytes cannot be perturbed by the mere existence of segment 2.
  # Each known SEGMENT names its ids artifact AND its problem count; the count is what the banner
  # below turns into an expected-problem claim the operator can check against the run's own output.
  case "${SEGMENT:-}" in
    "")             SELECTED_NAME="r3_cand_selected_ids.json";            SEG_N=82 ;;
    pool_growth_01) SELECTED_NAME="r3_pool_growth_01_selected_ids.json";  SEG_N=24 ;;
    *) echo "[stage] SEGMENT=${SEGMENT} is not a known segment — expected 'pool_growth_01' or" \
            "empty (segment 1). Refusing to push a kernel whose selection cannot be named." >&2
       exit 2 ;;
  esac
  if [ -n "${SEGMENT:-}" ]; then
    assert_one_marker SEGMENT_FLAG_LINE
    sed -i -E "s|^SELECTED_NAME = \".*\".*# SEGMENT_FLAG_LINE|SELECTED_NAME = \"${SELECTED_NAME}\"  # SEGMENT_FLAG_LINE|" "$STAGE/$CODE_FILE"
    assert_readback SEGMENT_FLAG_LINE "SELECTED_NAME = \"${SELECTED_NAME}\"  # SEGMENT_FLAG_LINE"
    # The rewrite only changes which NAME the kernel opens; if the payload does not carry that
    # file the run dies on the GPU, after the session is spent. Assert it in the ASSEMBLED payload.
    [ -f "$OUT/$SELECTED_NAME" ] || {
      echo "[stage] SEGMENT=${SEGMENT} selects ${SELECTED_NAME}, which is NOT in the assembled" \
           "payload at $OUT — add it to sft/kaggle/payload.py FILES and re-freeze the manifest" \
           "(python sft/kaggle/payload.py freeze). Refusing to push a kernel that would open a" \
           "file that will not be there." >&2
      exit 3
    }
  fi
  # Problems this session will actually generate: the shard slice of SEG_N, same arithmetic as
  # scripts/r3_shard_plan.shard_bounds. Unsharded means the whole segment.
  if [ -n "$SHARD" ]; then
    SEG_I="${SHARD%%/*}"; SEG_NS="${SHARD##*/}"
    EXPECT_N=$(( (SEG_I + 1) * SEG_N / SEG_NS - SEG_I * SEG_N / SEG_NS ))
  else
    EXPECT_N="$SEG_N"
  fi
elif [ "$PREF" = "1" ]; then
  # R3-3p: PREFERENCE TRAINING under D103's frozen recipe. PROBE is the SAFE side and the kernel's
  # COMMITTED DEFAULT, so an unstaged kernel cannot train (D105 d): PROBE=0 here is the only way to
  # bake a training run, and it is asserted and read back exactly like SEGMENT/SHARD/CAND.
  if [ "$SMOKE" = "1" ] || [ "$SCREEN_N" != "0" ] || [ "$ARM" = "1" ]; then
    echo "[stage] PREF=1 with SMOKE=${SMOKE} / SCREEN_N=${SCREEN_N} / ARM=${ARM} is contradictory:" \
         "each path writes its own artifact and returns. Pick exactly one." >&2
    exit 2
  fi
  # A SEGMENT here would be silently ignored — kernel_r3_pref.py carries no SEGMENT_FLAG_LINE.
  if [ -n "${SEGMENT:-}" ]; then
    echo "[stage] SEGMENT=${SEGMENT} requires CAND=1: kernel_r3_pref.py carries no" \
         "SEGMENT_FLAG_LINE, so this SEGMENT would be silently ignored." >&2
    exit 2
  fi
  PROBE="${PROBE:-1}"
  case "$PROBE" in
    0|1) ;;
    *) echo "[stage] PROBE=${PROBE} is malformed: expected 1 (PROBE, the default — observe the DPO" \
            "environment and train nothing) or 0 (TRAIN)" >&2; exit 2 ;;
  esac
  [ "$PROBE" = "1" ] && PROBEFLAG=True || PROBEFLAG=False
  assert_one_marker PROBE_FLAG_LINE
  sed -i -E "s/^PROBE = (True|False).*# PROBE_FLAG_LINE/PROBE = ${PROBEFLAG}   # PROBE_FLAG_LINE/" "$STAGE/$CODE_FILE"
  assert_readback PROBE_FLAG_LINE "PROBE = ${PROBEFLAG}   # PROBE_FLAG_LINE"
  # The kernel opens these BY NAME out of the payload — the frozen contract it EXECUTES and asserts
  # by sha (r3_train_contract_02.json since the R3-3w retarget: read_contract reads THIS name and no
  # other, so it is the address that MUST be reachable), contract 01 shipped ALONGSIDE it (the R3-3u
  # positive control and the R3-3r recorded refusal, reproducible only from a loadable payload), the
  # ADMITTED pair set it trains on, and the referent preds it reads the LEG_A id list off for the
  # disjointness check. An absent file kills the run on the GPU, after the session is spent, so
  # assert them in the ASSEMBLED payload (the SEGMENT precedent — four files now, both contracts).
  for PREF_FILE in r3_train_contract_02.json r3_train_contract_01.json \
                   pairs.union_None_pool_growth_01.jsonl r3_baseline_preds.jsonl; do
    [ -f "$OUT/$PREF_FILE" ] || {
      echo "[stage] PREF=1 needs ${PREF_FILE} in the assembled payload at $OUT — add it to" \
           "sft/kaggle/payload.py FILES and re-freeze the manifest (python sft/kaggle/payload.py" \
           "freeze). Refusing to push a kernel that would open a file that will not be there." >&2
      exit 3
    }
  done
else
  # A SEGMENT asked for on a non-CAND push would be silently ignored — the exact no-op-that-
  # reports-success class this script exists to close. Name it instead.
  if [ -n "${SEGMENT:-}" ]; then
    echo "[stage] SEGMENT=${SEGMENT} requires CAND=1: only the sampled candidate kernel carries" \
         "SEGMENT_FLAG_LINE, so this SEGMENT would be silently ignored." >&2
    exit 2
  fi
  assert_one_marker SCREEN_N_LINE
  sed -i -E "s/^SCREEN_N = [0-9]+.*# SCREEN_N_LINE/SCREEN_N = ${SCREEN_N}   # SCREEN_N_LINE/" "$STAGE/$CODE_FILE"
  # UNCONDITIONAL readback (R3-2q-b). The old assertion was short-circuited by `[ "$SCREEN_N" = "0" ]`,
  # so the one path that actually shipped — the default, SCREEN_N=0 — was the one path never checked.
  assert_readback SCREEN_N_LINE "SCREEN_N = ${SCREEN_N}   # SCREEN_N_LINE"
  assert_one_marker ARM_FLAG_LINE
  sed -i -E "s/^ARM = (True|False).*# ARM_FLAG_LINE/ARM = ${ARMFLAG}   # ARM_FLAG_LINE/" "$STAGE/$CODE_FILE"
  assert_readback ARM_FLAG_LINE "ARM = ${ARMFLAG}   # ARM_FLAG_LINE"
fi
# Pin the payload this kernel was built against: _preflight aborts when a DIFFERENT dataset
# version is attached ("new dataset version, stale kernel" — the pairing that cost the R2f run).
MAN_SHA="$(python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$OUT/payload_manifest.json")"
assert_one_marker PINNED_MANIFEST_SHA_LINE
sed -i -E "s|^PINNED_MANIFEST_SHA = \".*\".*# PINNED_MANIFEST_SHA_LINE|PINNED_MANIFEST_SHA = \"${MAN_SHA}\"   # PINNED_MANIFEST_SHA_LINE|" "$STAGE/$CODE_FILE"
assert_readback PINNED_MANIFEST_SHA_LINE "PINNED_MANIFEST_SHA = \"${MAN_SHA}\"   # PINNED_MANIFEST_SHA_LINE"
# --- THE MODE THIS PUSH WILL RUN, stated in one line -------------------------------------------
# R3-2q-b root cause: an omitted SCREEN_N and a deliberate baseline push were the SAME command with
# the SAME exit 0. They are still the same command — but they no longer look the same.
if [ "$CAND" = "1" ]; then
  echo "[push] MODE: CAND SHARD=${SHARD:-(none)} -> SAMPLED candidate generation (k=8 over the" \
       "sha-pinned selection). Writes r3_cand_preds*.jsonl + r3_cand_env*.json +" \
       "r3_cand_banner*.txt + pip_freeze*.txt. NOT evaluated by P1-P4, produces no R3 number" \
       "(docs/specs/r3_cand_contract.md + docs/specs/r3_cand_shard_amendment.json)."
  # WHICH problems, in one line the operator can check the run's own output against (D94).
  echo "[push] SEGMENT=${SEGMENT:-(none, segment 1)} SELECTED_NAME=${SELECTED_NAME}" \
       "-> ${EXPECT_N} problems this session (of ${SEG_N} in the segment), ${EXPECT_N} x k=8 =" \
       "$((EXPECT_N * 8)) sampled candidates."
elif [ "$PREF" = "1" ]; then
  if [ "$PROBE" = "1" ]; then
    echo "[push] MODE: PREF PROBE -> the DPO environment is OBSERVED and NOTHING is trained. Writes" \
         "probe_receipt.json (library + version, the trainer/config __init__ parameter sets, the" \
         "stack versions, the accelerator). Validate it on the host with" \
         "scripts/r3_pref_probe.py BEFORE staging PROBE=0 (D105 c)."
  else
    echo "[push] MODE: PREF TRAIN -> DPO PREFERENCE TRAINING under the FROZEN contract" \
         "docs/specs/r3_train_contract_01.json (D103): 183 admitted pairs, adapter only, ~2 epochs" \
         "of T4. Writes r3_pref_adapter/ + train_receipt.json. If you meant the environment probe," \
         "ABORT and re-run with PROBE=1." >&2
  fi
elif [ "$SMOKE" = "1" ]; then
  echo "[push] MODE: SMOKE -> 2-row probe into r3_baseline_preds.SMOKE.jsonl (NOT gradeable)."
elif [ "$SCREEN_N" != "0" ]; then
  echo "[push] MODE: SCREEN_N=${SCREEN_N} -> DETERMINISM SCREEN. Writes r3_screen_preds.jsonl +" \
       "r3_screen_env.json. The frozen baseline artifact is NOT written."
else
  echo "[push] MODE: SCREEN_N=0 -> FULL BASELINE (leg A 197 + leg B 155 rows, ~1.75h of T4)." \
       "If you meant the 30-row determinism screen, ABORT and re-run with SCREEN_N=30." >&2
fi
# Emit the staged kernel with canonical LF endings so the pushed ARTIFACT is line-ending-neutral and
# the readback compares like with like (D49). On this MINGW `sed` the rewrites above already strip CR,
# but that is a sed-build detail, not a guarantee — make it explicit.
python -c "import sys;p=sys.argv[1];b=open(p,'rb').read();open(p,'wb').write(b.replace(b'\r\n',b'\n').replace(b'\r',b'\n'))" "$STAGE/$CODE_FILE"
echo "staged $CODE_FILE -> $STAGE (kernel $KERNEL_ID)"
grep -n "SMOKE_FLAG_LINE\|SCREEN_N_LINE\|ARM_FLAG_LINE\|CAND_FLAG_LINE\|SHARD_FLAG_LINE\|SEGMENT_FLAG_LINE\|PROBE_FLAG_LINE\|PINNED_MANIFEST_SHA_LINE" "$STAGE/$CODE_FILE"   # what will run — read this
grep -q "^PINNED_MANIFEST_SHA = \"${MAN_SHA}\"" "$STAGE/$CODE_FILE" \
  || { echo "FAILED to pin the manifest sha in $CODE_FILE (missing PINNED_MANIFEST_SHA_LINE?)" >&2; exit 3; }

if [ "${PUSH:-0}" != "1" ]; then
  echo "[push] SKIPPED (PUSH=0)"
  echo "  staged $STAGE/$CODE_FILE for $KERNEL_ID — re-run with PUSH=1 to upload it"
  exit 0
fi

# --- STEP 1: PUSH=1 attempts the push UNCONDITIONALLY -----------------------------------------
# No credentials pre-check gates the attempt (that check is what turned a missing kaggle.json into
# a green no-op). The CLI errors, we capture its exit code, name the likely cause and exit non-zero.
KCFG="${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/kaggle.json"
run_kaggle() {   # run_kaggle <dir> <kaggle args...>
  local dir="$1"; shift
  local rc=0
  ( cd "$dir" && kaggle "$@" ) || rc=$?
  if [ "$rc" != "0" ]; then
    [ -f "$KCFG" ] || echo "[push] kaggle credentials not found at $KCFG — PUSH=1 cannot proceed" >&2
    echo "[push] FAILED (exit $rc): kaggle $*" >&2
    exit "$rc"
  fi
}

run_kaggle "$OUT"   datasets version -m "R2f/R3 payload (manifest-pinned)" -d --dir-mode tar
run_kaggle "$STAGE" kernels push

# --- STEP 2: POST-PUSH READBACK (LF-normalized; see D49) --------------------------------------
# "The CLI returned 0" is not evidence. Pull the kernel back and require the SAME SOURCE. The
# comparison is LF-normalized because the pulled file's line endings are set by how the kaggle CLI
# WRITES the file on this OS (Windows text-mode -> CRLF), not by the artifact — a raw CRLF-vs-LF cmp
# was a false mismatch that failed every readback attempt (the staging pipeline already emits LF, so
# any CR is introduced on the pulled side). Normalization is guarded so it cannot mask a real diff:
# LF-normalized CONTENT must match AND the identity line AND the PINNED_MANIFEST_SHA literal must
# match exactly, both extracted from the PULLED bytes. Poll a bounded number of times for
# propagation lag, then FAIL — never on timeout.
readback_compare() {   # $1 = pulled path. Prints "OK <sha>" or "MISMATCH <reason>"; 0 iff match.
  STAGED="$STAGE/$CODE_FILE" GOT="$1" python - <<'PY'
import hashlib, os, re, sys
def norm(p): return open(p, "rb").read().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
s, g = norm(os.environ["STAGED"]), norm(os.environ["GOT"])
def line(b, key):
    m = re.search(rb"(?m)^" + re.escape(key) + rb".*$", b)
    return m.group(0) if m else None
if s != g:
    print("MISMATCH content"); sys.exit(1)
for key, label in ((b"KERNEL_IDENTITY = ", "identity-line"),
                   (b"PINNED_MANIFEST_SHA = ", "pinned-manifest-sha")):
    if line(g, key) is None or line(s, key) != line(g, key):
        print("MISMATCH " + label); sys.exit(1)
print("OK " + hashlib.sha256(s).hexdigest())
PY
}
PULL="$STAGE/.readback"
RES=""; GOT=""
attempt=1
while [ "$attempt" -le "$READBACK_TRIES" ]; do
  rm -rf "$PULL"; mkdir -p "$PULL"
  if ( cd "$PULL" && kaggle kernels pull "$KERNEL_ID" -p . ) >/dev/null 2>&1; then
    GOT="$(find "$PULL" -maxdepth 1 -name '*.py' | head -1 || true)"
    if [ -n "$GOT" ]; then
      RES="$(readback_compare "$GOT" || true)"
      if [ "${RES%% *}" = "OK" ]; then
        echo "[push] readback OK: Kaggle holds ${RES#OK } (LF-normalized, $KERNEL_ID <- $CODE_FILE)"
        exit 0
      fi
    else
      RES="MISMATCH no-.py-in-pull-dir"
    fi
  else
    RES="MISMATCH pull-failed"
  fi
  attempt=$((attempt + 1))
  if [ "$attempt" -le "$READBACK_TRIES" ]; then sleep "$READBACK_SLEEP"; fi
done
# Preserve the bytes for forensics (STEP 0) — under .push/, which is gitignored. Keep the pull dir.
DBG="$STAGE/readback_debug"; rm -rf "$DBG"; mkdir -p "$DBG"
cp "$STAGE/$CODE_FILE" "$DBG/staged.py" 2>/dev/null || true
[ -n "$GOT" ] && cp "$GOT" "$DBG/pulled.py" 2>/dev/null || true
echo "[push] readback mismatch: Kaggle holds a different script than was staged (last: ${RES:-none})" >&2
echo "[push] evidence: $DBG/staged.py + $DBG/pulled.py, pull dir kept at $PULL; $READBACK_TRIES" \
     "attempts of $KERNEL_ID over ~$((READBACK_TRIES * READBACK_SLEEP))s. DO NOT run this kernel." >&2
exit 4
