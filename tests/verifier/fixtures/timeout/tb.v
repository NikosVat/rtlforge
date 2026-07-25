`timescale 1ns/1ps
module tb;
  reg a, b;
  wire y;
  dut u(.a(a), .b(b), .y(y));
  initial begin
    a=1; b=1;
  end
  // No $finish anywhere: advance time forever so vvp never terminates on its own.
  initial forever #1;
endmodule
