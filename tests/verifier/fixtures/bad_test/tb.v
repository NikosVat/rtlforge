`timescale 1ns/1ps
module tb;
  reg a, b;
  wire y;
  integer errors;
  dut u(.a(a), .b(b), .y(y));
  initial begin
    errors = 0;
    a=0; b=0; #1; if (y !== 1'b0) errors = errors + 1;
    a=0; b=1; #1; if (y !== 1'b0) errors = errors + 1;
    a=1; b=0; #1; if (y !== 1'b0) errors = errors + 1;
    a=1; b=1; #1; if (y !== 1'b1) errors = errors + 1;
    if (errors == 0) $display("RTLFORGE_PASS");
    else $display("RTLFORGE_FAIL errors=%0d", errors);
    $finish;
  end
endmodule
