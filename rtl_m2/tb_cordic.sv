// Self-checking vector-driven CORDIC testbench (rtl_m2/tb_cordic.sv).
`timescale 1ns/1ps

`ifndef WIDTH
`define WIDTH 10
`endif

module tb_cordic;
  localparam int WIDTH = `WIDTH;

  reg  signed [WIDTH-1:0] i_in = {WIDTH{1'b0}};
  reg  signed [WIDTH-1:0] q_in = {WIDTH{1'b0}};
  wire        [WIDTH-1:0] env_w;
  wire signed [7:0]       phi_w;

  cordic_vec #(
    .WIDTH(WIDTH)
  ) dut (
    .i_in  (i_in),
    .q_in  (q_in),
    .env_w (env_w),
    .phi_w (phi_w)
  );

  integer fd, fo, n, ii, qq, vec_idx;
  reg [4095:0] vec_path, out_path;

  initial begin
    if (!$value$plusargs("vec=%s", vec_path) || !$value$plusargs("out=%s", out_path)) begin
      $display("FATAL: tb_cordic requires +vec=<path> +out=<path>");
      $finish(1);
    end
    fd = $fopen(vec_path, "r");
    fo = $fopen(out_path, "w");
    if (fd == 0 || fo == 0) begin
      $display("FATAL: tb_cordic failed to open vector or output file");
      $finish(1);
    end

    vec_idx = 0;
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%d %d\n", ii, qq);
      if (n == 2) begin
        i_in = ii;
        q_in = qq;
        #1;
        if ((^{env_w, phi_w}) === 1'bx) begin
          $display("FATAL: X/Z detected on cordic_vec output at vector %0d (i=%0d q=%0d)", vec_idx, ii, qq);
          $fclose(fd);
          $fclose(fo);
          $finish(1);
        end
        $fdisplay(fo, "%0d %0d %0d %0d", $signed(i_in), $signed(q_in), env_w, $signed(phi_w));
        vec_idx = vec_idx + 1;
      end
    end

    $fclose(fd);
    $fclose(fo);
    $finish(0);
  end
endmodule
