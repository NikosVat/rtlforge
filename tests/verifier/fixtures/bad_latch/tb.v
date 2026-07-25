`timescale 1ns/1ps
module tb;
  reg en, d;
  wire q;
  integer errors;
  dut u(.en(en), .d(d), .q(q));
  initial begin
    errors = 0;
    en=1; d=1; #1; if (q !== 1'b1) errors = errors + 1;  // transparent
    en=0; d=0; #1; if (q !== 1'b1) errors = errors + 1;  // holds last value
    if (errors == 0) $display("RTLFORGE_PASS");
    else $display("RTLFORGE_FAIL errors=%0d", errors);
    $finish;
  end
endmodule
