// Self-checking vector-driven streaming receiver testbench (rtl_m2/tb_receiver.sv).
// Drives inputs while clk=0, toggles posedge clk, waits #1 for NBA updates, verifies 0 X/Z
// on all 26 output pins, and emits post-edge rows matching sdr.dsp_ref.simulate_receiver_stream.
`timescale 1ns/1ps

`ifndef WIDTH
`define WIDTH 10
`endif
`ifndef DYNAMIC_TIMING
`define DYNAMIC_TIMING 0
`endif
`ifndef GLITCH_BLANKING
`define GLITCH_BLANKING 0
`endif

module tb_receiver;
  localparam int WIDTH           = `WIDTH;
  localparam bit DYNAMIC_TIMING  = (`DYNAMIC_TIMING != 0) ? 1'b1 : 1'b0;
  localparam bit GLITCH_BLANKING = (`GLITCH_BLANKING != 0) ? 1'b1 : 1'b0;

  reg                     clk   = 1'b0;
  reg                     rst   = 1'b0;
  reg                     valid = 1'b0;
  reg  signed [WIDTH-1:0] i_in  = {WIDTH{1'b0}};
  reg  signed [WIDTH-1:0] q_in  = {WIDTH{1'b0}};

  wire        [9:0]  env10;
  wire signed [7:0]  phi8;
  wire signed [7:0]  dphi1;
  wire signed [11:0] cfo_q4;
  wire signed [13:0] f0_env;
  wire signed [13:0] f1_env_rel;
  wire signed [13:0] f2_manch_delta;
  wire signed [13:0] f3_env_mad;
  wire signed [13:0] f4_dphi_rel;
  wire signed [13:0] f5_dphi_mad;
  wire signed [13:0] f6_psk_cos;
  wire signed [13:0] f7_psk_sin;
  wire signed [13:0] raw_dphi_sum16;
  wire signed [13:0] raw_psk_cos;
  wire signed [13:0] raw_psk_sin;
  wire        [2:0]  mod_vote;
  wire               bit_b1;
  wire               bit_b0;
  wire        [15:0] cmp_mask;
  wire               sym_strobe;
  wire        [2:0]  fsm_state;
  wire        [2:0]  locked_mod;
  wire        [7:0]  rx_device;
  wire        [7:0]  rx_button;
  wire        [7:0]  rx_crc;
  wire        [7:0]  crc_reg;
  wire               crc_ok;
  wire               frame_valid;
  wire               ood_alert;

  receiver_top #(
    .WIDTH           (WIDTH),
    .DYNAMIC_TIMING  (DYNAMIC_TIMING),
    .GLITCH_BLANKING (GLITCH_BLANKING)
  ) dut (
    .clk            (clk),
    .rst            (rst),
    .valid          (valid),
    .i_in           (i_in),
    .q_in           (q_in),
    .env10          (env10),
    .phi8           (phi8),
    .dphi1          (dphi1),
    .cfo_q4         (cfo_q4),
    .f0_env         (f0_env),
    .f1_env_rel     (f1_env_rel),
    .f2_manch_delta (f2_manch_delta),
    .f3_env_mad     (f3_env_mad),
    .f4_dphi_rel    (f4_dphi_rel),
    .f5_dphi_mad    (f5_dphi_mad),
    .f6_psk_cos     (f6_psk_cos),
    .f7_psk_sin     (f7_psk_sin),
    .raw_dphi_sum16 (raw_dphi_sum16),
    .raw_psk_cos    (raw_psk_cos),
    .raw_psk_sin    (raw_psk_sin),
    .mod_vote       (mod_vote),
    .bit_b1         (bit_b1),
    .bit_b0         (bit_b0),
    .cmp_mask       (cmp_mask),
    .sym_strobe     (sym_strobe),
    .fsm_state      (fsm_state),
    .locked_mod     (locked_mod),
    .rx_device      (rx_device),
    .rx_button      (rx_button),
    .rx_crc         (rx_crc),
    .crc_reg        (crc_reg),
    .crc_ok         (crc_ok),
    .frame_valid    (frame_valid),
    .ood_alert      (ood_alert)
  );

  wire all_pins_xor = ^{
    env10, phi8, dphi1, cfo_q4,
    f0_env, f1_env_rel, f2_manch_delta, f3_env_mad,
    f4_dphi_rel, f5_dphi_mad, f6_psk_cos, f7_psk_sin,
    raw_dphi_sum16, raw_psk_cos, raw_psk_sin,
    mod_vote, bit_b1, bit_b0, cmp_mask,
    sym_strobe, fsm_state, locked_mod,
    rx_device, rx_button, rx_crc, crc_reg,
    crc_ok, frame_valid, ood_alert
  };

  integer fd, fo, n, r_in, v_in, ii, qq, cycle;
  reg [4095:0] vec_path, out_path, vcd_path;

  initial begin
    if (!$value$plusargs("vec=%s", vec_path) || !$value$plusargs("out=%s", out_path)) begin
      $display("FATAL: tb_receiver requires +vec=<path> +out=<path>");
      $finish(1);
    end
    if ($value$plusargs("vcd=%s", vcd_path)) begin
      $dumpfile(vcd_path);
      $dumpvars(0, tb_receiver);
    end

    fd = $fopen(vec_path, "r");
    fo = $fopen(out_path, "w");
    if (fd == 0 || fo == 0) begin
      $display("FATAL: tb_receiver failed to open vector or output file");
      $finish(1);
    end

    cycle = 0;
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%d %d %d %d\n", r_in, v_in, ii, qq);
      if (n == 4) begin
        clk   = 1'b0;
        rst   = (r_in != 0);
        valid = (v_in != 0);
        i_in  = ii;
        q_in  = qq;
        #5;
        clk = 1'b1;
        #1;
        if (all_pins_xor === 1'bx) begin
          $display("FATAL: X/Z detected on receiver_top output pin at cycle %0d", cycle);
          $fclose(fd);
          $fclose(fo);
          $finish(1);
        end
        $fdisplay(
          fo,
          "%0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
          cycle,
          rst,
          valid,
          $signed(i_in),
          $signed(q_in),
          env10,
          $signed(phi8),
          $signed(dphi1),
          $signed(cfo_q4),
          $signed(f0_env),
          $signed(f1_env_rel),
          $signed(f2_manch_delta),
          $signed(f3_env_mad),
          $signed(f4_dphi_rel),
          $signed(f5_dphi_mad),
          $signed(f6_psk_cos),
          $signed(f7_psk_sin),
          $signed(raw_dphi_sum16),
          $signed(raw_psk_cos),
          $signed(raw_psk_sin),
          mod_vote,
          bit_b1,
          bit_b0,
          cmp_mask,
          sym_strobe,
          fsm_state,
          locked_mod,
          rx_device,
          rx_button,
          rx_crc,
          crc_reg,
          crc_ok,
          frame_valid,
          ood_alert
        );
        #4;
        cycle = cycle + 1;
      end
    end

    $fclose(fd);
    $fclose(fo);
    $finish(0);
  end
endmodule
