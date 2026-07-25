module dut(input wire en, input wire d, output reg q);
  always @(*) begin
    if (en) q = d;   // no else -> latch inferred on purpose
  end
endmodule
