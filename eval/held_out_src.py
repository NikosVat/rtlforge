"""Hand-authored, ORIGINAL held-out probe set for RTLForge R1.

Genuinely fresh spec-to-RTL problems (not copied or paraphrased from VerilogEval).
Each entry is authored here once; eval/normalize.py generates held_out.jsonl and
held_out_refs/<id>.v from this list so there is a single source of truth.

Schema per problem: {id, prompt, dut_top, reference, testbench}
  - prompt     : natural-language spec (our own wording + our own module names)
  - dut_top    : name of the module under test
  - reference  : golden RTL (must be functional_pass AND synth_clean)
  - testbench  : top module `tb`, prints RTLFORGE_PASS on success else RTLFORGE_FAIL

Testbench convention: an `errors` counter, exhaustive sweep for small input
spaces, directed vectors for sequential parts; a single verdict print at the end.
"""
from __future__ import annotations

# --- reusable testbench tail: one verdict line in the R0 sentinel protocol ---
_VERDICT = (
    '    if (errors == 0) $display("RTLFORGE_PASS");\n'
    '    else $display("RTLFORGE_FAIL errors=%0d", errors);\n'
    "    $finish;\n"
)


PROBLEMS: list[dict] = [
    {
        "id": "and2",
        "dut_top": "and2",
        "prompt": (
            "Design a combinational block `and2` with two single-bit inputs `a` and "
            "`b` and one single-bit output `y`. Drive `y` high only when both inputs "
            "are high; otherwise drive it low."
        ),
        "reference": (
            "module and2(input a, input b, output y);\n"
            "  assign y = a & b;\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg a, b; wire y; integer i, errors;\n"
            "  and2 dut(.a(a), .b(b), .y(y));\n"
            "  initial begin\n"
            "    errors = 0;\n"
            "    for (i = 0; i < 4; i = i + 1) begin\n"
            "      {a, b} = i[1:0]; #1;\n"
            "      if (y !== (a & b)) errors = errors + 1;\n"
            "    end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "or3",
        "dut_top": "or3",
        "prompt": (
            "Build a combinational block `or3` that takes three single-bit inputs "
            "`a`, `b`, `c` and produces one single-bit output `y` equal to the "
            "logical OR of the three inputs."
        ),
        "reference": (
            "module or3(input a, input b, input c, output y);\n"
            "  assign y = a | b | c;\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg a, b, c; wire y; integer i, errors;\n"
            "  or3 dut(.a(a), .b(b), .c(c), .y(y));\n"
            "  initial begin\n"
            "    errors = 0;\n"
            "    for (i = 0; i < 8; i = i + 1) begin\n"
            "      {a, b, c} = i[2:0]; #1;\n"
            "      if (y !== (a | b | c)) errors = errors + 1;\n"
            "    end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "xnor2",
        "dut_top": "xnor2",
        "prompt": (
            "Create a combinational block `xnor2` with two single-bit inputs `a` and "
            "`b` and a single-bit output `y`. Output high when the two inputs are "
            "equal and low when they differ (an equality / XNOR behaviour)."
        ),
        "reference": (
            "module xnor2(input a, input b, output y);\n"
            "  assign y = ~(a ^ b);\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg a, b; wire y; integer i, errors;\n"
            "  xnor2 dut(.a(a), .b(b), .y(y));\n"
            "  initial begin\n"
            "    errors = 0;\n"
            "    for (i = 0; i < 4; i = i + 1) begin\n"
            "      {a, b} = i[1:0]; #1;\n"
            "      if (y !== ~(a ^ b)) errors = errors + 1;\n"
            "    end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "mux2",
        "dut_top": "mux2",
        "prompt": (
            "Design a 2-to-1 selector `mux2`. It has single-bit data inputs `d0` and "
            "`d1`, a single-bit select `sel`, and a single-bit output `y`. When "
            "`sel` is 0 forward `d0` to `y`; when `sel` is 1 forward `d1`."
        ),
        "reference": (
            "module mux2(input d0, input d1, input sel, output y);\n"
            "  assign y = sel ? d1 : d0;\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg d0, d1, sel; wire y; integer i, errors;\n"
            "  mux2 dut(.d0(d0), .d1(d1), .sel(sel), .y(y));\n"
            "  initial begin\n"
            "    errors = 0;\n"
            "    for (i = 0; i < 8; i = i + 1) begin\n"
            "      {sel, d1, d0} = i[2:0]; #1;\n"
            "      if (y !== (sel ? d1 : d0)) errors = errors + 1;\n"
            "    end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "mux4_1bit",
        "dut_top": "mux4_1bit",
        "prompt": (
            "Implement a 4-way selector `mux4_1bit`. The data is a 4-bit bus `d` "
            "(bits d[0]..d[3]), the select is a 2-bit input `sel`, and the output "
            "`y` is one bit. Route bit `d[sel]` to `y`."
        ),
        "reference": (
            "module mux4_1bit(input [3:0] d, input [1:0] sel, output y);\n"
            "  assign y = d[sel];\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg [3:0] d; reg [1:0] sel; wire y; integer i, j, errors;\n"
            "  mux4_1bit dut(.d(d), .sel(sel), .y(y));\n"
            "  initial begin\n"
            "    errors = 0;\n"
            "    for (i = 0; i < 16; i = i + 1)\n"
            "      for (j = 0; j < 4; j = j + 1) begin\n"
            "        d = i[3:0]; sel = j[1:0]; #1;\n"
            "        if (y !== d[sel]) errors = errors + 1;\n"
            "      end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "add4",
        "dut_top": "add4",
        "prompt": (
            "Design an unsigned 4-bit adder `add4` with two 4-bit inputs `a` and `b` "
            "and a 5-bit output `sum`. `sum` must equal a + b, with sum[4] acting as "
            "the carry-out."
        ),
        "reference": (
            "module add4(input [3:0] a, input [3:0] b, output [4:0] sum);\n"
            "  assign sum = a + b;\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg [3:0] a, b; wire [4:0] sum; integer i, j, errors;\n"
            "  add4 dut(.a(a), .b(b), .sum(sum));\n"
            "  initial begin\n"
            "    errors = 0;\n"
            "    for (i = 0; i < 16; i = i + 1)\n"
            "      for (j = 0; j < 16; j = j + 1) begin\n"
            "        a = i[3:0]; b = j[3:0]; #1;\n"
            "        if (sum !== (a + b)) errors = errors + 1;\n"
            "      end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "eq4",
        "dut_top": "eq4",
        "prompt": (
            "Create a 4-bit equality comparator `eq4`. It has two 4-bit inputs `a` "
            "and `b` and a single-bit output `eq`. Assert `eq` high exactly when the "
            "two input words are bit-for-bit equal."
        ),
        "reference": (
            "module eq4(input [3:0] a, input [3:0] b, output eq);\n"
            "  assign eq = (a == b);\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg [3:0] a, b; wire eq; integer i, j, errors;\n"
            "  eq4 dut(.a(a), .b(b), .eq(eq));\n"
            "  initial begin\n"
            "    errors = 0;\n"
            "    for (i = 0; i < 16; i = i + 1)\n"
            "      for (j = 0; j < 16; j = j + 1) begin\n"
            "        a = i[3:0]; b = j[3:0]; #1;\n"
            "        if (eq !== (a == b)) errors = errors + 1;\n"
            "      end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "dec2to4",
        "dut_top": "dec2to4",
        "prompt": (
            "Design a 2-to-4 one-hot decoder `dec2to4`. Given a 2-bit input `sel`, "
            "drive a 4-bit output `y` in which exactly the bit indexed by `sel` is "
            "high and the remaining three bits are low."
        ),
        "reference": (
            "module dec2to4(input [1:0] sel, output [3:0] y);\n"
            "  assign y = 4'b0001 << sel;\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg [1:0] sel; wire [3:0] y; integer i, errors;\n"
            "  dec2to4 dut(.sel(sel), .y(y));\n"
            "  initial begin\n"
            "    errors = 0;\n"
            "    for (i = 0; i < 4; i = i + 1) begin\n"
            "      sel = i[1:0]; #1;\n"
            "      if (y !== (4'b0001 << sel)) errors = errors + 1;\n"
            "    end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "parity8",
        "dut_top": "parity8",
        "prompt": (
            "Build an even-parity generator `parity8`. Input `d` is 8 bits wide; "
            "output `p` is one bit. Set `p` so that the total number of 1s across "
            "`d` and `p` together is even (i.e. `p` is the XOR of all eight bits)."
        ),
        "reference": (
            "module parity8(input [7:0] d, output p);\n"
            "  assign p = ^d;\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg [7:0] d; wire p; integer i, errors;\n"
            "  parity8 dut(.d(d), .p(p));\n"
            "  initial begin\n"
            "    errors = 0;\n"
            "    for (i = 0; i < 256; i = i + 1) begin\n"
            "      d = i[7:0]; #1;\n"
            "      if (p !== (^d)) errors = errors + 1;\n"
            "    end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "dff",
        "dut_top": "dff",
        "prompt": (
            "Design a positive-edge-triggered D flip-flop `dff` with inputs `clk` and "
            "`d` and output `q`. On each rising edge of `clk`, `q` captures the value "
            "of `d`; between edges `q` holds its value."
        ),
        "reference": (
            "module dff(input clk, input d, output reg q);\n"
            "  always @(posedge clk) q <= d;\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg clk, d; wire q; integer i, errors; reg expected;\n"
            "  dff dut(.clk(clk), .d(d), .q(q));\n"
            "  always #5 clk = ~clk;\n"
            "  initial begin\n"
            "    errors = 0; clk = 0; d = 0; expected = 0;\n"
            "    @(negedge clk);\n"
            "    for (i = 0; i < 20; i = i + 1) begin\n"
            "      d = $random; @(posedge clk); expected = d; #1;\n"
            "      if (q !== expected) errors = errors + 1;\n"
            "    end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "counter4",
        "dut_top": "counter4",
        "prompt": (
            "Implement a 4-bit binary up-counter `counter4` with inputs `clk` and "
            "`rst` and a 4-bit output `cnt`. `rst` is a synchronous, active-high "
            "reset: on a rising clock edge, if `rst` is high `cnt` becomes 0, "
            "otherwise `cnt` increments by one (wrapping from 15 back to 0)."
        ),
        "reference": (
            "module counter4(input clk, input rst, output reg [3:0] cnt);\n"
            "  always @(posedge clk)\n"
            "    if (rst) cnt <= 4'd0;\n"
            "    else     cnt <= cnt + 4'd1;\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg clk, rst; wire [3:0] cnt; integer i, errors; reg [3:0] model;\n"
            "  counter4 dut(.clk(clk), .rst(rst), .cnt(cnt));\n"
            "  always #5 clk = ~clk;\n"
            "  initial begin\n"
            "    errors = 0; clk = 0; rst = 1; model = 0;\n"
            "    @(posedge clk); #1; model = 0;\n"
            "    if (cnt !== model) errors = errors + 1;\n"
            "    rst = 0;\n"
            "    for (i = 0; i < 25; i = i + 1) begin\n"
            "      @(posedge clk); model = model + 4'd1; #1;\n"
            "      if (cnt !== model) errors = errors + 1;\n"
            "    end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
    {
        "id": "shiftreg4",
        "dut_top": "shiftreg4",
        "prompt": (
            "Design a 4-bit left-shift register `shiftreg4` with inputs `clk` and "
            "`sin` and a 4-bit output `q`. On every rising clock edge, shift `q` "
            "left by one position and load the serial input `sin` into the "
            "least-significant bit (q <= {q[2:0], sin})."
        ),
        "reference": (
            "module shiftreg4(input clk, input sin, output reg [3:0] q);\n"
            "  always @(posedge clk) q <= {q[2:0], sin};\n"
            "endmodule\n"
        ),
        "testbench": (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "  reg clk, sin; wire [3:0] q; integer i, errors; reg [3:0] model;\n"
            "  shiftreg4 dut(.clk(clk), .sin(sin), .q(q));\n"
            "  always #5 clk = ~clk;\n"
            "  initial begin\n"
            "    errors = 0; clk = 0; sin = 0; model = 0;\n"
            "    @(negedge clk);\n"
            "    // No reset: flops power up as X, so ignore the first 4 shifts\n"
            "    // (the warm-up) and only compare once the pipeline is full.\n"
            "    for (i = 0; i < 24; i = i + 1) begin\n"
            "      sin = $random; @(posedge clk); model = {model[2:0], sin}; #1;\n"
            "      if (i >= 4 && q !== model) errors = errors + 1;\n"
            "    end\n"
            + _VERDICT +
            "  end\n"
            "endmodule\n"
        ),
    },
]
