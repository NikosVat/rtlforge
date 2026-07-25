module shiftreg4(input clk, input sin, output reg [3:0] q);
  always @(posedge clk) q <= {q[2:0], sin};
endmodule
