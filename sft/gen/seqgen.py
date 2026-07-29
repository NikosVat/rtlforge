"""R2f programmatic sequential-corpus generator.

Golden RTL is PROGRAM-GENERATED from parameterized templates (NOT model-sampled)
and admitted to the pool only if the hermetic R0 verifier passes it. This applies
the project's grounding thesis to the corpus itself: capability the base model
lacks (the 91 both_fail sequential problems) cannot be added by imitating more
self-generated traces, so the goldens come from correct-by-construction templates,
each proven by iverilog+vvp (tests_passed) and yosys (synthesizes, no latch).

Reuses (does NOT reinvent): the R0 verifier (rtlforge.verifier.evaluate, run
hermetically inside rtlforge-verifier:r0 under --network none) and the R2a-R2d
overlap guard primitives (eval.contamination). Emits records in the exact R2
train.jsonl flat schema plus provenance fields, so R2f-2 can concatenate directly.

CLI:
  python -m sft.gen.seqgen --seed 20260729 \
      --out sft/data/r2f_seq_pool.jsonl \
      --report sft/data/r2f_seq_pool.report.json

NOTE: admission needs iverilog/vvp/yosys, so this must run INSIDE the verifier
container (host Windows has no EDA tools). See scripts/unit_gate.sh / DoD.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from eval.contamination import _ngrams  # R2a-R2d guard primitive (8-gram sets)

ROOT = Path(__file__).resolve().parent.parent.parent
PUBLIC_PATH = ROOT / "eval" / "tasks" / "public.jsonl"
HELDOUT_PATH = ROOT / "eval" / "tasks" / "held_out.jsonl"

# --- corpus-level constants --------------------------------------------------
FAMILY_ORDER = ("fsm", "edge", "counters", "shift")
FAMILY_TARGETS = {"fsm": 140, "edge": 70, "counters": 50, "shift": 40}
# family -> existing R2 category vocab (so R2f-2 concatenation stays coherent).
FAMILY_CATEGORY = {
    "fsm": "fsm",
    "edge": "edge_pulse_datapath",
    "counters": "counters",
    "shift": "shift_registers",
}
SOURCE = "programmatic-seqgen-r2f"   # NOT self-sft-r2: these are program-generated
VERIFIER = "r0"
BASE_SHA = "programmatic"            # no sampling model — honest, non-empty sentinel
CAP_PER_TEMPLATE = 12
VERIFY_BUDGET = 16                   # verify at most this many survivors per template
PER_TEMPLATE_GEN = 40               # candidate param variants built per template (>=3x)
OVERLAP_THRESHOLD = 0.5             # drop item if spec OR rtl 8-gram overlap exceeds
TIMEOUT_S = 10.0
MAX_WORKERS = 6

# Shared grid axes (order matters — it feeds deterministic expansion).
_SR = ["sync", "async"]
_ENC = ["binary", "onehot"]

# The provenance keys added on top of the R2 train.jsonl schema.
PROVENANCE_KEYS = ("family", "template_id", "params", "seed",
                   "tests_passed", "latches", "synthesizes")

VERILOG_KEYWORDS = {
    "module", "endmodule", "input", "output", "inout", "wire", "reg", "always",
    "assign", "begin", "end", "if", "else", "case", "casez", "endcase", "posedge",
    "negedge", "or", "and", "not", "default", "parameter", "localparam", "integer",
    "initial", "for", "while", "repeat", "generate", "endgenerate", "genvar",
    "signed", "unsigned", "function", "endfunction", "task", "endtask",
}


# --- verilog helpers ---------------------------------------------------------

def vec(w: int) -> str:
    return "" if w <= 1 else f"[{w-1}:0]"


def lit(w: int, v: int) -> str:
    return f"{w}'d{v & ((1 << w) - 1)}"


def _clog2(n: int) -> int:
    return max(1, math.ceil(math.log2(n))) if n > 1 else 1


# --- item / design containers ------------------------------------------------

@dataclass
class Design:
    dut_top: str
    in_ports: list          # [(name,width)] excluding clk
    out_ports: list         # [(name,width)]
    output_kind: str        # 'registered' | 'combinational'
    rtl: str
    mutant_rtl: str
    stim: list              # [ {name:int} ]  (excludes clk)
    expected: list          # [ {out_name:int} ]
    spec: str
    testbench: str = ""


@dataclass
class Cand:
    id: int
    family: str
    template_id: str
    params: dict
    seed: int
    design: Design
    ov_pub: float = 0.0
    ov_held: float = 0.0


# --- self-checking testbench builder (shared) --------------------------------

def build_tb(d: Design) -> str:
    n = len(d.stim)
    L = ["`timescale 1ns/1ps", "module tb;", "  reg clk;"]
    for nm, w in d.in_ports:
        L.append(f"  reg {vec(w)} {nm};")
    for nm, w in d.out_ports:
        L.append(f"  wire {vec(w)} {nm};")
    L.append("  integer i; integer errors;")
    for nm, w in d.in_ports:
        L.append(f"  reg {vec(w)} {nm}_s [0:{n-1}];")
    for nm, w in d.out_ports:
        L.append(f"  reg {vec(w)} {nm}_e [0:{n-1}];")
    conn = ".clk(clk)"
    for nm, _w in d.in_ports + d.out_ports:
        conn += f", .{nm}({nm})"
    L.append(f"  {d.dut_top} dut({conn});")
    L.append("  initial clk = 0;")
    L.append("  always #5 clk = ~clk;")
    L.append("  initial begin")
    L.append("    errors = 0;")
    for i in range(n):
        for nm, w in d.in_ports:
            L.append(f"    {nm}_s[{i}] = {lit(w, d.stim[i][nm])};")
        for nm, w in d.out_ports:
            L.append(f"    {nm}_e[{i}] = {lit(w, d.expected[i][nm])};")
    L.append(f"    for (i = 0; i < {n}; i = i + 1) begin")
    L.append("      @(negedge clk);")
    for nm, _w in d.in_ports:
        L.append(f"      {nm} = {nm}_s[i];")
    if d.output_kind == "combinational":
        L.append("      #1;")
        for nm, _w in d.out_ports:
            L.append(f"      if (i > 0 && {nm} !== {nm}_e[i]) errors = errors + 1;")
        L.append("      @(posedge clk);")
    else:
        L.append("      @(posedge clk);")
        L.append("      #1;")
        for nm, _w in d.out_ports:
            L.append(f"      if ({nm} !== {nm}_e[i]) errors = errors + 1;")
    L.append("    end")
    L.append('    if (errors == 0) $display("RTLFORGE_PASS");')
    L.append('    else $display("RTLFORGE_FAIL errors=%0d", errors);')
    L.append("    $finish;")
    L.append("  end")
    L.append("endmodule")
    return "\n".join(L) + "\n"


def gen_stim(rng: random.Random, in_ports, reset, n: int) -> list:
    """Deterministic stimulus. Reset asserted cycles 0-1, occasional re-assert."""
    rn, ra = reset
    de = 1 - ra
    stim = []
    for i in range(n):
        row = {}
        for nm, w in in_ports:
            if nm == rn:
                if i < 2:
                    row[nm] = ra
                elif i < n - 2 and rng.random() < 0.10:
                    row[nm] = ra
                else:
                    row[nm] = de
            else:
                row[nm] = rng.randrange(1 << w)
        stim.append(row)
    return stim


# --- normalization / overlap (reuse eval.contamination primitives) -----------

def _rtl_tokens(rtl: str) -> list:
    import re
    s = re.sub(r"//[^\n]*", " ", rtl)
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    return re.findall(r"[A-Za-z_]\w*|\d+'[bdhoBDHO][0-9a-fA-FxXzZ_]+|\d+|\S", s)


def normalize_rtl(rtl: str) -> str:
    """Identifier-normalized, comment/whitespace-stripped RTL fingerprint.

    Alpha-renames non-keyword identifiers to canonical id0,id1,... so two
    structurally identical modules collide; numeric literals are preserved so
    different widths/moduli stay distinct.
    """
    import re
    mapping = {}
    out = []
    for t in _rtl_tokens(rtl):
        if re.fullmatch(r"[A-Za-z_]\w*", t) and t not in VERILOG_KEYWORDS:
            if t not in mapping:
                mapping[t] = f"id{len(mapping)}"
            out.append(mapping[t])
        else:
            out.append(t)
    return " ".join(out)


def _norm_ws(text: str) -> str:
    import re
    return re.sub(r"\s+", " ", text).strip().lower()


def rtl_hash(rtl: str) -> str:
    return hashlib.sha256(normalize_rtl(rtl).encode()).hexdigest()


def spec_fp(spec: str) -> str:
    return hashlib.sha256(_norm_ws(spec).encode()).hexdigest()


def _load_eval(path) -> list:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


class OverlapGuard:
    """R2a-R2d overlap guard: 8-gram similarity of an item's spec and golden RTL
    against BOTH eval splits, plus exact-duplicate hard-fail."""

    def __init__(self, public: list, held: list):
        self.pub_spec = self._union(p["prompt"] for p in public)
        self.pub_rtl = self._union(p["reference"] for p in public)
        self.held_spec = self._union(p["prompt"] for p in held)
        self.held_rtl = self._union(p["reference"] for p in held)
        self.eval_ids = {p["id"] for p in public} | {p["id"] for p in held}
        self.eval_spec_fps = {spec_fp(p["prompt"]) for p in public + held}
        self.eval_rtl_hashes = {rtl_hash(p["reference"]) for p in public + held}

    @staticmethod
    def _union(texts) -> set:
        u = set()
        for t in texts:
            u |= _ngrams(t)
        return u

    @staticmethod
    def _ratio(grams: set, ref: set) -> float:
        return len(grams & ref) / len(grams) if grams else 0.0

    def hard_dup(self, dut_top: str, spec: str, rtl: str) -> bool:
        return (dut_top in self.eval_ids
                or spec_fp(spec) in self.eval_spec_fps
                or rtl_hash(rtl) in self.eval_rtl_hashes)

    def sims(self, spec: str, rtl: str) -> tuple:
        sg, rg = _ngrams(spec), _ngrams(rtl)
        pub = max(self._ratio(sg, self.pub_spec), self._ratio(rg, self.pub_rtl))
        held = max(self._ratio(sg, self.held_spec), self._ratio(rg, self.held_rtl))
        return pub, held


# --- FSM emitter + simulator (shared by all fsm templates) -------------------

def _fsm_encoding(n_states: int, encoding: str):
    if encoding == "onehot":
        return n_states, [1 << i for i in range(n_states)]
    sw = _clog2(n_states)
    return sw, list(range(n_states))


def emit_fsm(name, n_states, inputs, outputs, trans, out_fn, mealy,
             encoding, reset_kind, reset_idx):
    """Emit a synthesizable FSM. inputs=[(name,width)] data inputs (<=4 bits total,
    enumerable); outputs=[(name,width)]; trans(s,indict)->next; out_fn(s,indict)->
    {out:val}. Reset is a dedicated active-high 'rst'."""
    sw, enc = _fsm_encoding(n_states, encoding)
    inw = sum(w for _n, w in inputs)
    incat = inputs[0][0] if len(inputs) == 1 else (
        "{" + ",".join(n for n, _w in inputs) + "}" if inputs else "")

    def decode(combo):
        d = {}
        pos = inw
        for nm, w in inputs:
            pos -= w
            d[nm] = (combo >> pos) & ((1 << w) - 1)
        return d

    L = [f"module {name} ("]
    L.append("    input wire clk,")
    L.append("    input wire rst,")
    for nm, w in inputs:
        L.append(f"    input wire {vec(w)} {nm},")
    outdecl = [f"    output reg {vec(w)} {nm}" for nm, w in outputs]
    L.append(",\n".join(outdecl))
    L.append(");")
    for i in range(n_states):
        L.append(f"    localparam S{i} = {sw}'d{enc[i]};")
    L.append(f"    reg [{sw-1}:0] state, nstate;")
    # next-state comb
    L.append("    always @(*) begin")
    L.append("        nstate = state;")
    L.append("        case (state)")
    for s in range(n_states):
        if inw == 0:
            L.append(f"            S{s}: nstate = S{trans(s, {})};")
        else:
            body = f"S{s}: begin "
            first = True
            for combo in range(1 << inw):
                nx = trans(s, decode(combo))
                kw = "if" if first else "else if"
                body += f"{kw} ({incat} == {inw}'d{combo}) nstate = S{nx}; "
                first = False
            body += "end"
            L.append("            " + body)
    L.append(f"            default: nstate = S{reset_idx};")
    L.append("        endcase")
    L.append("    end")
    # output comb
    L.append("    always @(*) begin")
    for nm, w in outputs:
        L.append(f"        {nm} = {lit(w, 0)};")
    L.append("        case (state)")
    for s in range(n_states):
        if not mealy:
            ov = out_fn(s, {})
            asg = " ".join(f"{nm} = {lit(w, ov[nm])};" for nm, w in outputs)
            L.append(f"            S{s}: begin {asg} end")
        else:
            body = f"S{s}: begin "
            first = True
            combos = range(1 << inw) if inw else [0]
            for combo in combos:
                ov = out_fn(s, decode(combo) if inw else {})
                asg = " ".join(f"{nm} = {lit(w, ov[nm])};" for nm, w in outputs)
                if inw == 0:
                    body += asg + " "
                else:
                    kw = "if" if first else "else if"
                    body += f"{kw} ({incat} == {inw}'d{combo}) begin {asg} end "
                    first = False
            body += "end"
            L.append("            " + body)
    L.append("        endcase")
    L.append("    end")
    # state register
    if reset_kind == "async":
        L.append("    always @(posedge clk or posedge rst) begin")
    else:
        L.append("    always @(posedge clk) begin")
    L.append(f"        if (rst) state <= S{reset_idx};")
    L.append("        else state <= nstate;")
    L.append("    end")
    L.append("endmodule")
    return "\n".join(L) + "\n"


def _decode(inputs, combo):
    d = {}
    inw = sum(w for _n, w in inputs)
    pos = inw
    for nm, w in inputs:
        pos -= w
        d[nm] = (combo >> pos) & ((1 << w) - 1)
    return d


def _pick_mut_idx(n_states, reset_idx, inputs, out_fn, mealy):
    """Choose a mutant reset state that maximizes observable divergence. For Moore
    a different-output state is guaranteed caught at the post-reset cycle; for
    Mealy pick the state differing for the most inputs."""
    inw = sum(w for _n, w in inputs)
    combos = list(range(1 << inw)) if inw else [0]
    best, best_score = None, -1
    for j in range(n_states):
        if j == reset_idx:
            continue
        if not mealy:
            score = 1 if out_fn(j, {}) != out_fn(reset_idx, {}) else 0
        else:
            score = sum(1 for c in combos
                        if out_fn(j, _decode(inputs, c)) != out_fn(reset_idx, _decode(inputs, c)))
        if score > best_score:
            best, best_score = j, score
    return best if best is not None else (reset_idx + 1) % n_states


def simulate_fsm(n_states, inputs, outputs, trans, out_fn, mealy, reset_idx,
                 stim, reset, reset_kind):
    rn, ra = reset
    s = None
    exp = []
    for row in stim:
        indict = {nm: row[nm] for nm, _w in inputs}
        rst_now = row[rn] == ra
        if mealy:
            # async reset forces the state (and hence the combinational output)
            # the instant rst is asserted; sync reset only takes effect at the edge.
            if reset_kind == "async" and rst_now:
                cur = reset_idx
            else:
                cur = reset_idx if s is None else s
            exp.append(dict(out_fn(cur, indict)))
            s = reset_idx if rst_now else trans(cur, indict)
        else:
            if rst_now or s is None:
                s = reset_idx
            else:
                s = trans(s, indict)
            exp.append(dict(out_fn(s, indict)))
    return exp


# --- naming / fingerprints ---------------------------------------------------

def _fp(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _seeded(seed: int, template_id: str) -> random.Random:
    return random.Random(int(_fp([seed, template_id])[:12], 16))


def _item_seed(seed: int, template_id: str, params: dict) -> int:
    return int(_fp([seed, template_id, params])[:12], 16)


def expand_grid(grid: dict, rng: random.Random) -> list:
    """Deterministic cartesian product of a param grid, shuffled, capped."""
    import itertools
    keys = sorted(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    rng.shuffle(combos)
    return combos[:PER_TEMPLATE_GEN]


# ============================================================================
# TEMPLATES
# Each template is (template_id, grid, build_fn). build_fn(params) -> (Design,
# model_fn). build_fn owns its reset-branch mutation (mutant_rtl). model_fn(stim)
# -> expected list. stim/expected/testbench are filled by build_candidates.
# ============================================================================

def _reset_flip(val: int, w: int) -> int:
    return (~val) & ((1 << w) - 1)


# ---- counters ----

def t_up_counter(p):
    W, N, rk, name = p["W"], p["N"], p["reset_kind"], p["name"]
    rv = 0

    def rtl(mut):
        r = _reset_flip(rv, W) if mut else rv
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        L = [f"module {name} (", "    input wire clk,", "    input wire rst,",
             "    input wire en,", f"    output reg [{W-1}:0] q", ");",
             f"always @({sens}) begin", "    if (rst)", f"        q <= {lit(W, r)};",
             "    else if (en)", f"        q <= (q == {N-1}) ? {lit(W, 0)} : q + {lit(W, 1)};",
             "    else", "        q <= q;", "end", "endmodule"]
        return "\n".join(L) + "\n"

    def model(stim):
        q = 0
        exp = []
        for row in stim:
            if row["rst"]:
                q = rv
            elif row["en"]:
                q = 0 if q == N - 1 else q + 1
            exp.append({"q": q})
        return exp

    spec = (f"Design a synchronous mod-{N} up counter `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and "
            f"count enable `en`. Output `q` is {W}-bit. On reset `q` clears to 0; when "
            f"`en` is high `q` increments each clock, wrapping from {N-1} back to 0; when "
            f"`en` is low `q` holds.")
    return Design(name, [("rst", 1), ("en", 1)], [("q", W)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_down_counter(p):
    W, N, rk, name = p["W"], p["N"], p["reset_kind"], p["name"]

    def rtl(mut):
        rv = N - 1
        r = _reset_flip(rv, W) if mut else rv
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        L = [f"module {name} (", "    input wire clk,", "    input wire rst,",
             "    input wire en,", f"    output reg [{W-1}:0] q", ");",
             f"always @({sens}) begin", "    if (rst)", f"        q <= {lit(W, r)};",
             "    else if (en)",
             f"        q <= (q == {lit(W, 0)}) ? {lit(W, N-1)} : q - {lit(W, 1)};",
             "    else", "        q <= q;", "end", "endmodule"]
        return "\n".join(L) + "\n"

    def model(stim):
        q = N - 1
        exp = []
        for row in stim:
            if row["rst"]:
                q = N - 1
            elif row["en"]:
                q = N - 1 if q == 0 else q - 1
            exp.append({"q": q})
        return exp

    spec = (f"Design a synchronous mod-{N} down counter `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and "
            f"enable `en`. The {W}-bit output `q` resets to {N-1}; when `en` is high it "
            f"decrements, wrapping from 0 to {N-1}; otherwise it holds.")
    return Design(name, [("rst", 1), ("en", 1)], [("q", W)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_updown_counter(p):
    W, N, rk, name = p["W"], p["N"], p["reset_kind"], p["name"]

    def rtl(mut):
        r = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        L = [f"module {name} (", "    input wire clk,", "    input wire rst,",
             "    input wire en,", "    input wire up,", f"    output reg [{W-1}:0] q", ");",
             f"always @({sens}) begin", "    if (rst)", f"        q <= {lit(W, r)};",
             "    else if (en) begin", "        if (up)",
             f"            q <= (q == {N-1}) ? {lit(W, 0)} : q + {lit(W, 1)};", "        else",
             f"            q <= (q == {lit(W, 0)}) ? {lit(W, N-1)} : q - {lit(W, 1)};",
             "    end", "    else", "        q <= q;", "end", "endmodule"]
        return "\n".join(L) + "\n"

    def model(stim):
        q = 0
        exp = []
        for row in stim:
            if row["rst"]:
                q = 0
            elif row["en"]:
                if row["up"]:
                    q = 0 if q == N - 1 else q + 1
                else:
                    q = N - 1 if q == 0 else q - 1
            exp.append({"q": q})
        return exp

    spec = (f"Design a mod-{N} up/down counter `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, "
            f"enable `en`, and direction `up`. The {W}-bit output `q` resets to 0; when "
            f"`en` is high it counts up if `up` else down, wrapping modulo {N}; otherwise "
            f"it holds.")
    return Design(name, [("rst", 1), ("en", 1), ("up", 1)], [("q", W)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_modn_tc_counter(p):
    W, N, rk, name = p["W"], p["N"], p["reset_kind"], p["name"]

    def rtl(mut):
        r = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        L = [f"module {name} (", "    input wire clk,", "    input wire rst,",
             "    input wire en,", f"    output reg [{W-1}:0] q,", "    output reg tc", ");",
             f"always @({sens}) begin", "    if (rst) begin", f"        q <= {lit(W, r)};",
             "        tc <= 1'b0;", "    end else if (en) begin",
             f"        if (q == {N-1}) begin q <= {lit(W, 0)}; tc <= 1'b1; end",
             f"        else begin q <= q + {lit(W, 1)}; tc <= 1'b0; end",
             "    end else begin", "        q <= q;", "        tc <= 1'b0;", "    end",
             "end", "endmodule"]
        return "\n".join(L) + "\n"

    def model(stim):
        q, tc = 0, 0
        exp = []
        for row in stim:
            if row["rst"]:
                q, tc = 0, 0
            elif row["en"]:
                if q == N - 1:
                    q, tc = 0, 1
                else:
                    q, tc = q + 1, 0
            else:
                tc = 0
            exp.append({"q": q, "tc": tc})
        return exp

    spec = (f"Design a mod-{N} counter `{name}` (N not a power of two) with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and "
            f"enable `en`. The {W}-bit output `q` counts 0..{N-1} and the terminal-count "
            f"output `tc` pulses high for the single cycle when `q` wraps from {N-1} to 0.")
    return Design(name, [("rst", 1), ("en", 1)], [("q", W), ("tc", 1)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_gray_counter(p):
    W, rk, name = p["W"], p["reset_kind"], p["name"]

    def rtl(mut):
        r = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        L = [f"module {name} (", "    input wire clk,", "    input wire rst,",
             "    input wire en,", f"    output wire [{W-1}:0] g", ");",
             f"    reg [{W-1}:0] bin;", f"always @({sens}) begin", "    if (rst)",
             f"        bin <= {lit(W, r)};", "    else if (en)",
             f"        bin <= bin + {lit(W, 1)};",
             "    else", "        bin <= bin;", "end", "    assign g = bin ^ (bin >> 1);",
             "endmodule"]
        return "\n".join(L) + "\n"

    def model(stim):
        b = 0
        exp = []
        for row in stim:
            if row["rst"]:
                b = 0
            elif row["en"]:
                b = (b + 1) & ((1 << W) - 1)
            exp.append({"g": b ^ (b >> 1)})
        return exp

    spec = (f"Design a {W}-bit Gray-code counter `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and "
            f"enable `en`. Internally count a binary value (reset to 0, increment when "
            f"`en` high) and drive output `g` with its Gray-code encoding `bin ^ (bin>>1)`.")
    return Design(name, [("rst", 1), ("en", 1)], [("g", W)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_ring_counter(p):
    L_, rk, name = p["Ln"], p["reset_kind"], p["name"]

    def rtl(mut):
        rv = 1
        r = _reset_flip(rv, L_) if mut else rv
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        out = ["module " + name + " (", "    input wire clk,", "    input wire rst,",
               "    input wire en,", "    output reg [" + str(L_ - 1) + ":0] q", ");",
               "always @(" + sens + ") begin", "    if (rst)",
               "        q <= " + lit(L_, r) + ";", "    else if (en)",
               "        q <= {q[" + str(L_ - 2) + ":0], q[" + str(L_ - 1) + "]};",
               "    else", "        q <= q;", "end", "endmodule"]
        return "\n".join(out) + "\n"

    def model(stim):
        q = 1
        exp = []
        mask = (1 << L_) - 1
        for row in stim:
            if row["rst"]:
                q = 1
            elif row["en"]:
                q = ((q << 1) | (q >> (L_ - 1))) & mask
            exp.append({"q": q})
        return exp

    spec = (f"Design a {L_}-bit ring counter `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and "
            f"enable `en`. On reset `q` is the one-hot value {L_}'d1; when `en` is high the "
            f"single set bit rotates left one position each clock (MSB wraps to LSB).")
    return Design(name, [("rst", 1), ("en", 1)], [("q", L_)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_load_clear_counter(p):
    W, rk, name = p["W"], p["reset_kind"], p["name"]

    def rtl(mut):
        r = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        L = [f"module {name} (", "    input wire clk,", "    input wire rst,",
             "    input wire clr,", "    input wire load,", "    input wire en,",
             f"    input wire [{W-1}:0] din,", f"    output reg [{W-1}:0] q", ");",
             f"always @({sens}) begin", "    if (rst)", f"        q <= {lit(W, r)};",
             "    else if (clr)", f"        q <= {lit(W, 0)};", "    else if (load)",
             "        q <= din;", "    else if (en)", f"        q <= q + {lit(W, 1)};",
             "    else", "        q <= q;", "end", "endmodule"]
        return "\n".join(L) + "\n"

    def model(stim):
        q = 0
        exp = []
        mask = (1 << W) - 1
        for row in stim:
            if row["rst"]:
                q = 0
            elif row["clr"]:
                q = 0
            elif row["load"]:
                q = row["din"] & mask
            elif row["en"]:
                q = (q + 1) & mask
            exp.append({"q": q})
        return exp

    spec = (f"Design a {W}-bit loadable up counter `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, "
            f"synchronous clear `clr`, parallel `load` of `din`, and enable `en`. Priority "
            f"is rst > clr > load > en. On reset or clear `q` is 0; load sets `q<=din`; "
            f"enable increments; otherwise `q` holds.")
    return Design(name, [("rst", 1), ("clr", 1), ("load", 1), ("en", 1), ("din", W)],
                  [("q", W)], "registered", rtl(False), rtl(True), [], [], spec), model


COUNTERS = [
    ("cnt_up", {"W": [3, 4, 5, 6, 7, 8], "N": [5, 10, 12], "reset_kind": _SR},
     t_up_counter),
    ("cnt_down", {"W": [3, 4, 5, 6, 7, 8], "N": [6, 9, 12], "reset_kind": _SR}, t_down_counter),
    ("cnt_updown", {"W": [3, 4, 5, 6, 7], "N": [7, 10, 12], "reset_kind": _SR}, t_updown_counter),
    ("cnt_modn_tc", {"W": [4, 5, 6, 7], "N": [6, 10, 12, 20], "reset_kind": _SR},
     t_modn_tc_counter),
    ("cnt_gray", {"W": [3, 4, 5, 6, 7, 8], "reset_kind": _SR}, t_gray_counter),
    ("cnt_ring", {"Ln": [3, 4, 5, 6, 7, 8], "reset_kind": _SR}, t_ring_counter),
    ("cnt_loadclear", {"W": [4, 5, 6, 7, 8], "reset_kind": _SR}, t_load_clear_counter),
]


# ---- shift ----

def t_siso(p):
    W, rk, name = p["W"], p["reset_kind"], p["name"]

    def rtl(mut):
        r = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        out = ["module " + name + " (", "    input wire clk,", "    input wire rst,",
               "    input wire sin,", "    output wire sout", ");",
               "    reg [" + str(W - 1) + ":0] sr;", "always @(" + sens + ") begin",
               "    if (rst)", "        sr <= " + lit(W, r) + ";", "    else",
               "        sr <= {sr[" + str(W - 2) + ":0], sin};", "end",
               "    assign sout = sr[" + str(W - 1) + "];", "endmodule"]
        return "\n".join(out) + "\n"

    def model(stim):
        sr = 0
        exp = []
        mask = (1 << W) - 1
        for row in stim:
            if row["rst"]:
                sr = 0
            else:
                sr = ((sr << 1) | (row["sin"] & 1)) & mask
            exp.append({"sout": (sr >> (W - 1)) & 1})
        return exp

    spec = (f"Design a {W}-bit serial-in serial-out shift register `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and "
            f"serial input `sin`. Each clock the register shifts left, sampling `sin` into "
            f"bit 0; output `sout` is bit {W-1}. Reset clears the register to 0.")
    return Design(name, [("rst", 1), ("sin", 1)], [("sout", 1)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_sipo(p):
    W, rk, name = p["W"], p["reset_kind"], p["name"]

    def rtl(mut):
        r = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        out = ["module " + name + " (", "    input wire clk,", "    input wire rst,",
               "    input wire sin,", "    output reg [" + str(W - 1) + ":0] q", ");",
               "always @(" + sens + ") begin", "    if (rst)",
               "        q <= " + lit(W, r) + ";", "    else",
               "        q <= {q[" + str(W - 2) + ":0], sin};", "end", "endmodule"]
        return "\n".join(out) + "\n"

    def model(stim):
        q = 0
        exp = []
        mask = (1 << W) - 1
        for row in stim:
            if row["rst"]:
                q = 0
            else:
                q = ((q << 1) | (row["sin"] & 1)) & mask
            exp.append({"q": q})
        return exp

    spec = (f"Design a {W}-bit serial-in parallel-out shift register `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and "
            f"serial input `sin`. Each clock the register shifts left with `sin` entering "
            f"bit 0; the full {W}-bit contents are exposed on `q`. Reset clears `q` to 0.")
    return Design(name, [("rst", 1), ("sin", 1)], [("q", W)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_piso(p):
    W, rk, name = p["W"], p["reset_kind"], p["name"]

    def rtl(mut):
        r = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        out = ["module " + name + " (", "    input wire clk,", "    input wire rst,",
               "    input wire load,", "    input wire [" + str(W - 1) + ":0] din,",
               "    output wire sout", ");", "    reg [" + str(W - 1) + ":0] sr;",
               "always @(" + sens + ") begin", "    if (rst)",
               "        sr <= " + lit(W, r) + ";", "    else if (load)", "        sr <= din;",
               "    else", "        sr <= {sr[" + str(W - 2) + ":0], 1'b0};", "end",
               "    assign sout = sr[" + str(W - 1) + "];", "endmodule"]
        return "\n".join(out) + "\n"

    def model(stim):
        sr = 0
        exp = []
        mask = (1 << W) - 1
        for row in stim:
            if row["rst"]:
                sr = 0
            elif row["load"]:
                sr = row["din"] & mask
            else:
                sr = (sr << 1) & mask
            exp.append({"sout": (sr >> (W - 1)) & 1})
        return exp

    spec = (f"Design a {W}-bit parallel-in serial-out shift register `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, a "
            f"`load` control, and parallel input `din`. When `load` is high the register "
            f"captures `din`; otherwise it shifts left (0 into LSB). Output `sout` is the "
            f"MSB. Reset clears the register.")
    return Design(name, [("rst", 1), ("load", 1), ("din", W)], [("sout", 1)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_barrel(p):
    W, direction, rk, name = p["W"], p["direction"], p["reset_kind"], p["name"]
    sw = _clog2(W)

    def rtl(mut):
        r = _reset_flip(0, W) if mut else 0
        op = "<<" if direction == "left" else ">>"
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        out = ["module " + name + " (", "    input wire clk,", "    input wire rst,",
               "    input wire [" + str(W - 1) + ":0] din,",
               "    input wire [" + str(sw - 1) + ":0] sh,",
               "    output reg [" + str(W - 1) + ":0] q", ");",
               "always @(" + sens + ") begin", "    if (rst)",
               "        q <= " + lit(W, r) + ";", "    else",
               "        q <= din " + op + " sh;", "end", "endmodule"]
        return "\n".join(out) + "\n"

    def model(stim):
        q = 0
        exp = []
        mask = (1 << W) - 1
        for row in stim:
            if row["rst"]:
                q = 0
            elif direction == "left":
                q = (row["din"] << row["sh"]) & mask
            else:
                q = (row["din"] >> row["sh"]) & mask
            exp.append({"q": q})
        return exp

    spec = (f"Design a {W}-bit logical barrel shifter `{name}` with `clk`, synchronous "
            f"active-high `rst`, a {W}-bit data input `din`, and a {sw}-bit shift amount "
            f"`sh`. Register the result: each clock `q` becomes `din` shifted "
            f"{'left' if direction == 'left' else 'right'} by `sh` positions (zero fill). "
            f"Reset clears `q`.")
    return Design(name, [("rst", 1), ("din", W), ("sh", sw)], [("q", W)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_arith_shift(p):
    W, rk, name = p["W"], p["reset_kind"], p["name"]
    sw = _clog2(W)

    def rtl(mut):
        r = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        out = ["module " + name + " (", "    input wire clk,", "    input wire rst,",
               "    input wire [" + str(W - 1) + ":0] din,",
               "    input wire [" + str(sw - 1) + ":0] sh,", "    input wire arith,",
               "    output reg [" + str(W - 1) + ":0] q", ");",
               "always @(" + sens + ") begin", "    if (rst)",
               "        q <= " + lit(W, r) + ";", "    else if (arith)",
               "        q <= $signed(din) >>> sh;", "    else", "        q <= din >> sh;",
               "end", "endmodule"]
        return "\n".join(out) + "\n"

    def model(stim):
        q = 0
        exp = []
        mask = (1 << W) - 1
        for row in stim:
            if row["rst"]:
                q = 0
            else:
                d, sh = row["din"] & mask, row["sh"]
                if row["arith"]:
                    sign = (d >> (W - 1)) & 1
                    v = d >> sh
                    if sign and sh > 0:
                        v |= (mask << (W - sh)) & mask
                    q = v & mask
                else:
                    q = (d >> sh) & mask
            exp.append({"q": q})
        return exp

    spec = (f"Design a {W}-bit shifter `{name}` selecting arithmetic vs logical right "
            f"shift, with `clk`, synchronous active-high `rst`, data `din`, {sw}-bit shift "
            f"amount `sh`, and mode `arith`. Register the result: when `arith` is high `q` "
            f"is the sign-extending (`>>>`) right shift of `din`, else the zero-filling "
            f"(`>>`) shift. Reset clears `q`.")
    return Design(name, [("rst", 1), ("din", W), ("sh", sw), ("arith", 1)], [("q", W)],
                  "registered", rtl(False), rtl(True), [], [], spec), model


def t_lfsr(p):
    W, tap, name = p["W"], p["tap"], p["name"]
    seed = (1 << W) - 1

    def rtl(mut):
        r = _reset_flip(seed, W) if mut else seed
        out = ["module " + name + " (", "    input wire clk,", "    input wire rst,",
               "    input wire en,", "    output reg [" + str(W - 1) + ":0] lfsr", ");",
               "    wire fb = lfsr[" + str(W - 1) + "] ^ lfsr[" + str(tap) + "];",
               "always @(posedge clk) begin", "    if (rst)",
               "        lfsr <= " + lit(W, r) + ";", "    else if (en)",
               "        lfsr <= {lfsr[" + str(W - 2) + ":0], fb};", "    else",
               "        lfsr <= lfsr;", "end", "endmodule"]
        return "\n".join(out) + "\n"

    def model(stim):
        s = seed
        exp = []
        mask = (1 << W) - 1
        for row in stim:
            if row["rst"]:
                s = seed
            elif row["en"]:
                fb = ((s >> (W - 1)) & 1) ^ ((s >> tap) & 1)
                s = ((s << 1) | fb) & mask
            exp.append({"lfsr": s})
        return exp

    spec = (f"Design a {W}-bit Fibonacci LFSR `{name}` with `clk`, synchronous active-high "
            f"`rst`, and enable `en`. The feedback bit is the XOR of taps at positions "
            f"{W-1} and {tap}. On reset `lfsr` loads the all-ones seed; when `en` is high "
            f"it shifts left with the feedback bit into bit 0; otherwise it holds.")
    return Design(name, [("rst", 1), ("en", 1)], [("lfsr", W)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


SHIFT = [
    ("sh_siso", {"W": [3, 4, 5, 6, 7, 8], "reset_kind": _SR}, t_siso),
    ("sh_sipo", {"W": [3, 4, 5, 6, 7, 8], "reset_kind": _SR}, t_sipo),
    ("sh_piso", {"W": [3, 4, 5, 6, 7, 8], "reset_kind": _SR}, t_piso),
    ("sh_barrel", {"W": [4, 8], "direction": ["left", "right"], "reset_kind": _SR}, t_barrel),
    ("sh_arith", {"W": [4, 8], "reset_kind": _SR}, t_arith_shift),
    ("sh_lfsr", {"W": [4, 5, 6, 7, 8], "tap": [0, 1, 2]}, t_lfsr),
]


# ---- edge / pulse ----

def _edge_detect(p, mode):
    W = p.get("W", 1)
    rk, name = p["reset_kind"], p["name"]
    expr = {"rising": "x & ~prev", "falling": "~x & prev", "either": "x ^ prev"}[mode]
    mask = (1 << W) - 1

    def rtl(mut):
        ry = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        L = [f"module {name} (", "    input wire clk,", "    input wire rst,",
             f"    input wire {vec(W)} x,", f"    output reg {vec(W)} y", ");",
             f"    reg {vec(W)} prev;",
             f"always @({sens}) begin", "    if (rst) begin", f"        prev <= {lit(W, 0)};",
             f"        y <= {lit(W, ry)};", "    end else begin", f"        y <= {expr};",
             "        prev <= x;", "    end", "end", "endmodule"]
        return "\n".join(L) + "\n"

    def model(stim):
        prev, y = 0, 0
        exp = []
        for row in stim:
            if row["rst"]:
                prev, y = 0, 0
            else:
                x = row["x"] & mask
                if mode == "rising":
                    y = x & (~prev & mask)
                elif mode == "falling":
                    y = (~x & mask) & prev
                else:
                    y = x ^ prev
                prev = x
            exp.append({"y": y})
        return exp

    human = {"rising": "rising", "falling": "falling",
             "either": "either (rising or falling)"}[mode]
    bus = f"{W}-bit " if W > 1 else ""
    perbit = "each `y[i]` pulses" if W > 1 else "`y` pulses"
    perx = "`x[i]`" if W > 1 else "`x`"
    spec = (f"Design a {bus}per-bit {human}-edge detector `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, "
            f"{bus}input `x`, and {bus}registered output `y`. Sample `x` each clock; "
            f"{perbit} high for one cycle on a {human} edge of {perx}. Reset clears the "
            f"internal history and `y`.")
    return Design(name, [("rst", 1), ("x", W)], [("y", W)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_rising_edge(p):
    return _edge_detect(p, "rising")


def t_falling_edge(p):
    return _edge_detect(p, "falling")


def t_either_edge(p):
    return _edge_detect(p, "either")


def t_pulse_stretch(p):
    K, rk, name = p["K"], p["reset_kind"], p["name"]
    cw = _clog2(K + 1)

    def rtl(mut):
        r = _reset_flip(0, cw) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        out = ["module " + name + " (", "    input wire clk,", "    input wire rst,",
               "    input wire x,", "    output wire y", ");", "    reg prev;",
               "    reg [" + str(cw - 1) + ":0] cnt;", "always @(" + sens + ") begin",
               "    if (rst) begin", "        prev <= 1'b0;",
               "        cnt <= " + lit(cw, r) + ";", "    end else begin", "        prev <= x;",
               "        if (x & ~prev)", "            cnt <= " + lit(cw, K) + ";",
               "        else if (cnt != 0)", "            cnt <= cnt - " + lit(cw, 1) + ";",
               "    end", "end", "    assign y = (cnt != 0);", "endmodule"]
        return "\n".join(out) + "\n"

    def model(stim):
        prev, cnt = 0, 0
        exp = []
        for row in stim:
            if row["rst"]:
                prev, cnt = 0, 0
            else:
                x = row["x"] & 1
                rising = x & (1 - prev)
                prev = x
                if rising:
                    cnt = K
                elif cnt != 0:
                    cnt = cnt - 1
            exp.append({"y": 1 if cnt != 0 else 0})
        return exp

    spec = (f"Design a pulse stretcher `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, input "
            f"`x`, and output `y`. On each rising edge of `x`, drive `y` high for {K} "
            f"clock cycles (retriggerable). Reset clears the internal counter so `y` is low.")
    return Design(name, [("rst", 1), ("x", 1)], [("y", 1)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_one_shot(p):
    W = p.get("W", 1)
    rk, name = p["reset_kind"], p["name"]
    mask = (1 << W) - 1

    def rtl(mut):
        ry = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        L = [f"module {name} (", "    input wire clk,", "    input wire rst,",
             f"    input wire {vec(W)} x,", f"    output reg {vec(W)} y", ");",
             f"    reg {vec(W)} armed;",
             f"always @({sens}) begin", "    if (rst) begin", f"        armed <= {lit(W, mask)};",
             f"        y <= {lit(W, ry)};", "    end else begin", "        y <= x & armed;",
             "        armed <= ~x;", "    end", "end", "endmodule"]
        return "\n".join(L) + "\n"

    def model(stim):
        armed, y = mask, 0
        exp = []
        for row in stim:
            if row["rst"]:
                armed, y = mask, 0
            else:
                x = row["x"] & mask
                y = x & armed
                armed = (~x) & mask
            exp.append({"y": y})
        return exp

    bus = f"{W}-bit " if W > 1 else ""
    perbit = "each bit of `y` pulses" if W > 1 else "`y` pulses"
    perx = "the corresponding `x` bit" if W > 1 else "`x`"
    spec = (f"Design a {bus}one-shot (single-pulse) detector `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, "
            f"{bus}input `x`, and {bus}output `y`. {perbit} for exactly one cycle when "
            f"{perx} first goes high, then stays quiet until that input returns low and "
            f"rises again. Reset arms the detector with `y` low.")
    return Design(name, [("rst", 1), ("x", W)], [("y", W)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_synchronizer(p):
    W, stages, rk, name = p["W"], p["stages"], p["reset_kind"], p["name"]

    def rtl(mut):
        r = _reset_flip(0, W) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        out = ["module " + name + " (", "    input wire clk,", "    input wire rst,",
               "    input wire [" + str(W - 1) + ":0] d,",
               "    output wire [" + str(W - 1) + ":0] q", ");"]
        for s in range(stages):
            out.append("    reg [" + str(W - 1) + ":0] s" + str(s) + ";")
        out.append("always @(" + sens + ") begin")
        out.append("    if (rst) begin")
        for s in range(stages):
            out.append("        s" + str(s) + " <= " + lit(W, r) + ";")
        out.append("    end else begin")
        out.append("        s0 <= d;")
        for s in range(1, stages):
            out.append("        s" + str(s) + " <= s" + str(s - 1) + ";")
        out.append("    end")
        out.append("end")
        out.append("    assign q = s" + str(stages - 1) + ";")
        out.append("endmodule")
        return "\n".join(out) + "\n"

    def model(stim):
        regs = [0] * stages
        exp = []
        for row in stim:
            if row["rst"]:
                regs = [0] * stages
            else:
                new = [0] * stages
                new[0] = row["d"]
                for s in range(1, stages):
                    new[s] = regs[s - 1]
                regs = new
            exp.append({"q": regs[stages - 1]})
        return exp

    spec = (f"Design a {stages}-stage, {W}-bit synchronizer `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, input "
            f"`d`, and output `q`. Pass `d` through {stages} back-to-back registers so `q` "
            f"is `d` delayed by {stages} clocks. Reset clears all stages to 0.")
    return Design(name, [("rst", 1), ("d", W)], [("q", W)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


def t_debouncer(p):
    Wc, rk, name = p["window"], p["reset_kind"], p["name"]
    cw = _clog2(Wc + 1)

    def rtl(mut):
        r = _reset_flip(0, 1) if mut else 0
        sens = "posedge clk or posedge rst" if rk == "async" else "posedge clk"
        out = ["module " + name + " (", "    input wire clk,", "    input wire rst,",
               "    input wire noisy,", "    output reg clean", ");",
               "    reg [" + str(cw - 1) + ":0] cnt;", "always @(" + sens + ") begin",
               "    if (rst) begin", "        clean <= 1'b" + str(r) + ";",
               "        cnt <= " + lit(cw, 0) + ";", "    end else begin",
               "        if (noisy == clean) begin", "            cnt <= " + lit(cw, 0) + ";",
               "        end else if (cnt == " + lit(cw, Wc - 1) + ") begin",
               "            clean <= noisy;", "            cnt <= " + lit(cw, 0) + ";",
               "        end else begin", "            cnt <= cnt + " + lit(cw, 1) + ";",
               "        end", "    end", "end", "endmodule"]
        return "\n".join(out) + "\n"

    def model(stim):
        clean, cnt = 0, 0
        exp = []
        for row in stim:
            if row["rst"]:
                clean, cnt = 0, 0
            else:
                nz = row["noisy"] & 1
                if nz == clean:
                    cnt = 0
                elif cnt == Wc - 1:
                    clean = nz
                    cnt = 0
                else:
                    cnt = cnt + 1
            exp.append({"clean": clean})
        return exp

    spec = (f"Design a debouncer `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, a "
            f"`noisy` input, and a `clean` output. The output only follows `noisy` after "
            f"the input has held its new level for {Wc} consecutive clocks; any change "
            f"before then restarts the count. Reset drives `clean` low.")
    return Design(name, [("rst", 1), ("noisy", 1)], [("clean", 1)], "registered",
                  rtl(False), rtl(True), [], [], spec), model


EDGE = [
    ("edge_rising", {"W": [1, 2, 3, 4, 5, 6], "reset_kind": _SR}, t_rising_edge),
    ("edge_falling", {"W": [1, 2, 3, 4, 5, 6], "reset_kind": _SR}, t_falling_edge),
    ("edge_either", {"W": [1, 2, 3, 4, 5, 6], "reset_kind": _SR}, t_either_edge),
    ("edge_pulse_stretch", {"K": [2, 3, 4, 5, 6, 7], "reset_kind": _SR}, t_pulse_stretch),
    ("edge_one_shot", {"W": [1, 2, 3, 4, 5, 6], "reset_kind": _SR}, t_one_shot),
    ("edge_sync2ff", {"W": [1, 2, 4, 8], "stages": [2, 3], "reset_kind": _SR}, t_synchronizer),
    ("edge_debounce", {"window": [2, 3, 4, 5, 6, 7], "reset_kind": _SR}, t_debouncer),
]


# ---- fsm (all via emit_fsm / simulate_fsm) ----

def _fallback(pattern, k):
    for length in range(k - 1, 0, -1):
        if pattern[:length] == pattern[k - length:k]:
            return length
    return 0


def _seqdet(p, mealy, overlap):
    pattern = p["pat"]
    m = len(pattern)
    enc, rk, name = p["encoding"], p["reset_kind"], p["name"]

    if mealy:
        n_states = m

        def trans(s, ind):
            bit = ind["x"]
            k = s
            while True:
                if k < m and pattern[k] == bit:
                    nxt = k + 1
                    break
                if k == 0:
                    nxt = 0
                    break
                k = _fallback(pattern, k)
            if nxt == m:
                return _fallback(pattern, m) if overlap else 0
            return nxt

        def out_fn(s, ind):
            bit = ind["x"]
            k = s
            while True:
                if k < m and pattern[k] == bit:
                    nxt = k + 1
                    break
                if k == 0:
                    nxt = 0
                    break
                k = _fallback(pattern, k)
            return {"found": 1 if nxt == m else 0}
    else:
        n_states = m + 1

        def trans(s, ind):
            bit = ind["x"]
            if s == m:
                s = (_fallback(pattern, m) if overlap else 0)
            k = s
            while True:
                if k < m and pattern[k] == bit:
                    return k + 1
                if k == 0:
                    return 0
                k = _fallback(pattern, k)

        def out_fn(s, ind):
            return {"found": 1 if s == m else 0}

    kind = "overlapping" if overlap else "non-overlapping"
    style = "Mealy" if mealy else "Moore"
    ps = "".join(str(b) for b in pattern)
    tail = ("combinationally on the cycle the final bit completes the pattern"
            if mealy else "for one cycle when the pattern has just been recognized")
    spec = (f"Design a {style} finite state machine `{name}` that detects the "
            f"{kind} bit sequence {ps} on serial input `x`, with `clk` and "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`. "
            f"Assert output `found` {tail}. Reset returns the machine to its initial state.")
    return _fsm_design(name, n_states, [("x", 1)], [("found", 1)], trans, out_fn,
                       mealy, enc, rk, 0, spec)


def t_moore_seqdet_ovl(p):
    return _seqdet(p, mealy=False, overlap=True)


def t_mealy_seqdet_ovl(p):
    return _seqdet(p, mealy=True, overlap=True)


def t_moore_seqdet_novl(p):
    return _seqdet(p, mealy=False, overlap=False)


def t_mealy_seqdet_novl(p):
    return _seqdet(p, mealy=True, overlap=False)


def t_traffic(p):
    g, y, r = p["g"], p["y"], p["r"]
    enc, rk, name = p["encoding"], p["reset_kind"], p["name"]
    seq = ["G"] * g + ["Y"] * y + ["R"] * r
    n = len(seq)
    lights = {"G": 1, "Y": 2, "R": 4}

    def trans(s, ind):
        return s if ind["hold"] else (s + 1) % n

    def out_fn(s, ind):
        return {"light": lights[seq[s]]}

    spec = (f"Design a traffic-light controller `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and a "
            f"`hold` input, driving a 3-bit one-hot `light` (bit0 green, bit1 yellow, bit2 "
            f"red). It cycles green for {g}, yellow for {y}, then red for {r} clock(s) and "
            f"repeats; while `hold` is high it freezes on the current light. Reset starts "
            f"at green.")
    return _fsm_design(name, n, [("hold", 1)], [("light", 3)], trans, out_fn,
                       False, enc, rk, 0, spec)


def t_arbiter(p):
    N, rk, enc, name = p["N"], p["reset_kind"], p["encoding"], p["name"]

    def trans(s, ind):
        req = ind["req"]
        for off in range(1, N + 1):
            idx = (s + off) % N
            if (req >> idx) & 1:
                return idx
        return s

    def out_fn(s, ind):
        req = ind["req"]
        for off in range(1, N + 1):
            idx = (s + off) % N
            if (req >> idx) & 1:
                return {"grant": 1 << idx}
        return {"grant": 0}

    spec = (f"Design a {N}-way round-robin arbiter `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, an "
            f"{N}-bit request bus `req`, and an {N}-bit one-hot `grant`. Starting just past "
            f"the last-granted index, grant the next requesting channel (rotating), so "
            f"service is fair. When no request is active `grant` is 0. Reset points the "
            f"pointer at channel 0.")
    return _fsm_design(name, N, [("req", N)], [("grant", N)], trans, out_fn,
                       True, enc, rk, 0, spec)


def t_pattern_gen(p):
    pat = p["pat"]
    enc, rk, name = p["encoding"], p["reset_kind"], p["name"]
    n = len(pat)

    def trans(s, ind):
        return (s + 1) % n if ind["en"] else s

    def out_fn(s, ind):
        return {"y": pat[s]}

    ps = "".join(str(b) for b in pat)
    spec = (f"Design a Moore sequence generator `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and "
            f"an `en` input, driving a 1-bit output `y`. While `en` is high it walks a "
            f"{n}-state ring and outputs the repeating pattern {ps} (one bit per state); "
            f"when `en` is low it holds. Reset returns to the first state.")
    return _fsm_design(name, n, [("en", 1)], [("y", 1)], trans, out_fn,
                       False, enc, rk, 0, spec)


def t_handshake(p):
    k, rk, enc, name = p["k"], p["reset_kind"], p["encoding"], p["name"]
    n = 1 + k

    def trans(s, ind):
        if s == 0:
            return 1 if ind["req"] else 0
        if s == n - 1:
            return 0
        return s + 1

    def out_fn(s, ind):
        return {"busy": 1 if s != 0 else 0, "ack": 1 if s == n - 1 else 0}

    spec = (f"Design a request/acknowledge handshake controller `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, a "
            f"`req` input, and outputs `busy` and `ack`. When idle and `req` is seen it "
            f"asserts `busy` for {k} clock(s), pulses `ack` high on the final busy cycle, "
            f"then returns to idle. Reset returns to idle with both outputs low.")
    return _fsm_design(name, n, [("req", 1)], [("busy", 1), ("ack", 1)], trans, out_fn,
                       False, enc, rk, 0, spec)


def t_saturating(p):
    M, rk, enc, name = p["M"], p["reset_kind"], p["encoding"], p["name"]
    n = M + 1
    ow = _clog2(n)

    def trans(s, ind):
        return min(M, s + 1) if ind["up"] else max(0, s - 1)

    def out_fn(s, ind):
        return {"level": s, "at_max": 1 if s == M else 0}

    spec = (f"Design a saturating up/down level counter `{name}` (range 0..{M}) with "
            f"`clk`, {'asynchronous' if rk == 'async' else 'synchronous'} active-high "
            f"`rst`, a direction input `up`, a {ow}-bit `level` output, and an `at_max` "
            f"flag. Each clock `level` moves toward {M} when `up` is high and toward 0 "
            f"otherwise, saturating at the ends (no wrap). `at_max` is high only at {M}. "
            f"Reset sets `level` to 0.")
    return _fsm_design(name, n, [("up", 1)], [("level", ow), ("at_max", 1)], trans, out_fn,
                       False, enc, rk, 0, spec)


def t_state_ring(p):
    n, rk, enc, name = p["n"], p["reset_kind"], p["encoding"], p["name"]

    def trans(s, ind):
        return (s + 1) % n if ind["en"] else s

    def out_fn(s, ind):
        return {"onehot": 1 << s}

    spec = (f"Design a {n}-state one-hot sequencer `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and "
            f"an `en` input, driving an {n}-bit one-hot output `onehot`. While `en` is high "
            f"the active position advances one step per clock and wraps after {n-1}; when "
            f"`en` is low it holds. Reset activates position 0 (`onehot`={n}'d1).")
    return _fsm_design(name, n, [("en", 1)], [("onehot", n)], trans, out_fn,
                       False, enc, rk, 0, spec)


def t_divider(p):
    D, rk, enc, name = p["D"], p["reset_kind"], p["encoding"], p["name"]
    n = D

    def trans(s, ind):
        return (s + 1) % n if ind["en"] else s

    def out_fn(s, ind):
        return {"tick": 1 if s == n - 1 else 0}

    spec = (f"Design a divide-by-{D} clock-tick generator `{name}` with `clk`, "
            f"{'asynchronous' if rk == 'async' else 'synchronous'} active-high `rst`, and "
            f"an `en` input, producing output `tick`. While `en` is high it advances "
            f"through {D} states per period and pulses `tick` high for exactly one cycle "
            f"each period; when `en` is low it holds. Reset returns to the first state.")
    return _fsm_design(name, n, [("en", 1)], [("tick", 1)], trans, out_fn,
                       False, enc, rk, 0, spec)


def t_vending(p):
    price, rk, enc, name = p["price"], p["reset_kind"], p["encoding"], p["name"]
    n = price + 1

    def trans(s, ind):
        c = ind["coin"]
        if c == 0:
            return s
        ns = s + (1 if c == 1 else 2)
        return 0 if ns >= price else ns

    def out_fn(s, ind):
        c = ind["coin"]
        if c == 0:
            return {"dispense": 0}
        ns = s + (1 if c == 1 else 2)
        return {"dispense": 1 if ns >= price else 0}

    spec = (f"Design a vending-machine controller `{name}` for a drink costing {price} "
            f"units, with `clk`, {'asynchronous' if rk == 'async' else 'synchronous'} "
            f"active-high `rst`, a 2-bit `coin` input (0=none, 1=one unit, 2=two units), "
            f"and a `dispense` output. Accumulate inserted coins; the cycle the total "
            f"reaches or exceeds {price} assert `dispense` and return to zero credit. Reset "
            f"clears the credit.")
    return _fsm_design(name, n, [("coin", 2)], [("dispense", 1)], trans, out_fn,
                       True, enc, rk, 0, spec)


def _fsm_design(name, n_states, inputs, outputs, trans, out_fn, mealy, enc, rk,
                reset_idx, spec):
    """Wrap emit_fsm + simulate_fsm into (Design, model). Mutation flips the reset
    state to a different valid state (reset-branch mutation)."""
    mut_idx = _pick_mut_idx(n_states, reset_idx, inputs, out_fn, mealy)
    golden = emit_fsm(name, n_states, inputs, outputs, trans, out_fn, mealy, enc, rk, reset_idx)
    mutant = emit_fsm(name, n_states, inputs, outputs, trans, out_fn, mealy, enc, rk, mut_idx)
    kind = "combinational" if mealy else "registered"

    def model(stim):
        return simulate_fsm(n_states, inputs, outputs, trans, out_fn, mealy,
                            reset_idx, stim, ("rst", 1), rk)

    return Design(name, [("rst", 1)] + list(inputs), list(outputs), kind,
                  golden, mutant, [], [], spec), model


_PATTERNS = [(1, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1), (0, 0, 1),
             (1, 0, 1, 1), (1, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 1, 1, 0),
             (0, 1, 0, 1), (1, 0, 1, 0), (1, 1, 0, 0)]

FSM = [
    ("fsm_moore_seqdet_ovl", {"pat": _PATTERNS, "encoding": _ENC, "reset_kind": _SR},
     t_moore_seqdet_ovl),
    ("fsm_mealy_seqdet_ovl", {"pat": _PATTERNS, "encoding": _ENC, "reset_kind": _SR},
     t_mealy_seqdet_ovl),
    ("fsm_moore_seqdet_novl", {"pat": _PATTERNS, "encoding": _ENC, "reset_kind": _SR},
     t_moore_seqdet_novl),
    ("fsm_mealy_seqdet_novl", {"pat": _PATTERNS, "encoding": _ENC, "reset_kind": _SR},
     t_mealy_seqdet_novl),
    ("fsm_traffic",
     {"g": [1, 2, 3], "y": [1, 2], "r": [1, 2, 3], "encoding": _ENC, "reset_kind": _SR},
     t_traffic),
    ("fsm_arbiter", {"N": [2, 3, 4], "encoding": _ENC, "reset_kind": _SR}, t_arbiter),
    ("fsm_pattern_gen", {"pat": _PATTERNS, "encoding": _ENC, "reset_kind": _SR}, t_pattern_gen),
    ("fsm_handshake", {"k": [1, 2, 3, 4, 5], "encoding": _ENC, "reset_kind": _SR},
     t_handshake),
    ("fsm_saturating", {"M": [3, 4, 5, 6, 7], "encoding": _ENC, "reset_kind": _SR},
     t_saturating),
    ("fsm_state_ring", {"n": [3, 4, 5, 6, 7, 8], "encoding": _ENC, "reset_kind": _SR},
     t_state_ring),
    ("fsm_divider", {"D": [2, 3, 4, 5, 6, 7, 8], "encoding": _ENC, "reset_kind": _SR},
     t_divider),
    ("fsm_vending", {"price": [3, 4, 5, 6, 7], "encoding": _ENC, "reset_kind": _SR},
     t_vending),
]

REGISTRY = {"counters": COUNTERS, "shift": SHIFT, "edge": EDGE, "fsm": FSM}


# --- candidate construction --------------------------------------------------

def _stim_len(family: str, params: dict) -> int:
    base = 44
    for k in ("N", "n", "price", "D", "M", "window", "K", "k", "Ln", "W"):
        if k in params:
            base = max(base, 3 * int(params[k]) + 24)
    return base


def build_candidates(seed: int, families) -> list:
    cands = []
    cid = 0
    for family in families:
        for template_id, grid, build_fn in REGISTRY[family]:
            rng = _seeded(seed, template_id)
            for params in expand_grid(grid, rng):
                iseed = _item_seed(seed, template_id, params)
                name = f"{template_id}_{_fp([template_id, params])[:8]}"
                p = dict(params, name=name)
                design, model = build_fn(p)
                srng = random.Random(iseed)
                design.stim = gen_stim(srng, design.in_ports, ("rst", 1),
                                       _stim_len(family, params))
                design.expected = model(design.stim)
                design.testbench = build_tb(design)
                store = {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in params.items()}
                cands.append(Cand(cid, family, template_id, store, iseed, design))
                cid += 1
    return cands


# --- grading (injectable; default = real R0 verifier) ------------------------

def real_grader(rtl: str, testbench: str, timeout: float = TIMEOUT_S) -> dict:
    from rtlforge.verifier import evaluate
    r = evaluate(rtl, testbench, timeout_s=timeout)
    return {"compiles": r.compiles, "simulates": r.simulates,
            "tests_passed": r.tests_passed, "synthesizes": r.synthesizes,
            "latches_inferred": r.latches_inferred}


def _verify_one(grader, cand: Cand):
    g = grader(cand.design.rtl, cand.design.testbench)
    m = grader(cand.design.mutant_rtl, cand.design.testbench)
    return cand.id, g, m


# --- admission pipeline ------------------------------------------------------

def generate(seed: int, families=FAMILY_ORDER, targets=None, grader=None,
             workers=MAX_WORKERS):
    if grader is None:
        grader = real_grader
    targets = targets or FAMILY_TARGETS
    public = _load_eval(PUBLIC_PATH)
    held = _load_eval(HELDOUT_PATH)
    guard = OverlapGuard(public, held)

    cands = build_candidates(seed, families)
    generated = Counter(c.family for c in cands)

    # cheap pre-filters (deterministic order) -> verify queue
    seen_rtl, seen_spec = set(), set()
    per_tmpl_budget = Counter()
    rejections = Counter()
    dedupe_drops = 0
    queue = []
    for c in cands:
        d = c.design
        if guard.hard_dup(d.dut_top, d.spec, d.rtl):
            raise RuntimeError(
                f"HARD FAIL: generated item {d.dut_top} is an exact task-level "
                f"duplicate of an eval problem")
        if per_tmpl_budget[(c.family, c.template_id)] >= VERIFY_BUDGET:
            rejections["cap"] += 1
            continue
        rk_, sk_ = rtl_hash(d.rtl), spec_fp(d.spec)
        if rk_ in seen_rtl or sk_ in seen_spec:
            dedupe_drops += 1
            rejections["duplicate"] += 1
            continue
        ov_pub, ov_held = guard.sims(d.spec, d.rtl)
        c.ov_pub, c.ov_held = ov_pub, ov_held
        if max(ov_pub, ov_held) > OVERLAP_THRESHOLD:
            rejections["overlap"] += 1
            continue
        seen_rtl.add(rk_)
        seen_spec.add(sk_)
        per_tmpl_budget[(c.family, c.template_id)] += 1
        queue.append(c)

    # verify queue (parallel; deterministic results keyed by id)
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for cid, g, m in ex.map(lambda c: _verify_one(grader, c), queue):
            results[cid] = (g, m)

    # partition survivors per (family, template) in deterministic order
    passing = {}
    for c in queue:
        g, m = results[c.id]
        if not g["tests_passed"]:
            rejections["verify_fail"] += 1
            continue
        if g["latches_inferred"]:
            rejections["latch"] += 1
            continue
        if not g["synthesizes"]:
            rejections["synth_fail"] += 1
            continue
        if m["tests_passed"]:
            rejections["mutation_vacuous"] += 1
            continue
        passing.setdefault((c.family, c.template_id), []).append(c)

    # admit round-robin across a family's templates (registry order), capped, so
    # the corpus spreads across templates (distinct template_id >= 6 per family)
    # instead of exhausting the target on the first few.
    admitted = []
    for fam in families:
        tids = [tid for tid, _grid, _fn in REGISTRY[fam]]
        lists = {t: passing.get((fam, t), [])[:CAP_PER_TEMPLATE] for t in tids}
        for t in tids:
            rejections["cap"] += max(0, len(passing.get((fam, t), [])) - CAP_PER_TEMPLATE)
        idx = {t: 0 for t in tids}
        count = 0
        target = targets[fam]
        progress = True
        while count < target and progress:
            progress = False
            for t in tids:
                if count >= target:
                    break
                if idx[t] < len(lists[t]):
                    admitted.append(lists[t][idx[t]])
                    idx[t] += 1
                    count += 1
                    progress = True
        # leftover passing (beyond what target needed) -> target_reached
        for t in tids:
            rejections["target_reached"] += len(lists[t]) - idx[t]

    admitted.sort(key=lambda c: (FAMILY_ORDER.index(c.family), c.template_id,
                                 c.design.dut_top))
    report = _build_report(seed, families, targets, admitted, generated, rejections,
                           dedupe_drops)
    return admitted, report


def design_from_record(rec: dict) -> Design:
    """Rebuild the exact Design (rtl, mutant_rtl, testbench) for a pool record, so
    tests can re-verify a pooled item from scratch. Deterministic: the rebuilt rtl
    and testbench are byte-identical to what generation produced."""
    family, tid = rec["family"], rec["template_id"]
    build_fn = {t: fn for t, _grid, fn in REGISTRY[family]}[tid]
    params = dict(rec["params"])
    p = dict(params, name=rec["task_id"])
    if "pat" in p and isinstance(p["pat"], list):
        p["pat"] = tuple(p["pat"])
    design, model = build_fn(p)
    srng = random.Random(rec["seed"])
    design.stim = gen_stim(srng, design.in_ports, ("rst", 1), _stim_len(family, params))
    design.expected = model(design.stim)
    design.testbench = build_tb(design)
    return design


def to_record(c: Cand) -> dict:
    return {
        "base_model_sha": BASE_SHA,
        "category": FAMILY_CATEGORY[c.family],
        "completion": c.design.rtl,
        "prompt": c.design.spec,
        "source": SOURCE,
        "task_id": c.design.dut_top,
        "verifier": VERIFIER,
        "family": c.family,
        "template_id": c.template_id,
        "params": c.params,
        "seed": c.seed,
        "tests_passed": True,
        "latches": 0,
        "synthesizes": True,
    }


def _build_report(seed, families, targets, admitted, generated, rejections, dedupe_drops):
    per_family = {}
    for fam in families:
        items = [c for c in admitted if c.family == fam]
        tmpls = Counter(c.template_id for c in items)
        per_family[fam] = {
            "target": targets[fam],
            "generated": generated[fam],
            "admitted": len(items),
            "distinct_template_ids": len(tmpls),
            "per_template": dict(sorted(tmpls.items())),
        }
    tok = sorted(len(_rtl_tokens(c.design.rtl)) for c in admitted)
    med = statistics.median(tok) if tok else 0
    ov_pub = [c.ov_pub for c in admitted]
    ov_held = [c.ov_held for c in admitted]

    def _mm(xs):
        return {"max": max(xs) if xs else 0.0,
                "mean": (sum(xs) / len(xs)) if xs else 0.0}
    return {
        "seed": seed,
        "families": list(families),
        "per_family": per_family,
        "totals": {"generated": sum(generated[f] for f in families),
                   "admitted": len(admitted)},
        "rejections": dict(sorted(rejections.items())),
        "dedupe_drops": dedupe_drops,
        "overlap": {"public": _mm(ov_pub), "held_out": _mm(ov_held)},
        "median_completion_tokens": med,
    }


def dump_jsonl(records) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)


def dump_report(report) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


# --- CLI ---------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R2f programmatic sequential-corpus generator")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--families", default=",".join(FAMILY_ORDER),
                    help="comma-separated subset (dev)")
    ap.add_argument("--smoke", type=int, default=0,
                    help="dev: override per-family target to this small N")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args(argv)

    families = tuple(f.strip() for f in args.families.split(",") if f.strip())
    targets = None
    if args.smoke:
        targets = {f: args.smoke for f in families}

    admitted, report = generate(args.seed, families=families, targets=targets,
                                workers=args.workers)
    records = [to_record(c) for c in admitted]
    Path(args.out).write_text(dump_jsonl(records), encoding="utf-8", newline="\n")
    Path(args.report).write_text(dump_report(report), encoding="utf-8", newline="\n")
    print(f"wrote {len(records)} items -> {args.out}")
    for fam in families:
        pf = report["per_family"][fam]
        print(f"  {fam}: admitted={pf['admitted']}/{pf['target']} "
              f"generated={pf['generated']} templates={pf['distinct_template_ids']}")
    print(f"  rejections={report['rejections']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
