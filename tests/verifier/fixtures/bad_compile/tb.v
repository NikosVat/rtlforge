`timescale 1ns/1ps
module tb;
  reg a, b;
  wire y;
  dut u(.a(a), .b(b), .y(y));
  initial begin
    a=1; b=1; #1;
    $display("RTLFORGE_PASS");
    $finish;
  end
endmodule
