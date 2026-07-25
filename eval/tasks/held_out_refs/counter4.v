module counter4(input clk, input rst, output reg [3:0] cnt);
  always @(posedge clk)
    if (rst) cnt <= 4'd0;
    else     cnt <= cnt + 4'd1;
endmodule
