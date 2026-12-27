// Self-checking vector-driven streaming 38 kHz IR cloner testbench (rtl_m3/tb_ir_cloner.sv).
// Drives inputs while clk=0, toggles posedge clk, waits #1 for NBA updates, verifies 0 X/Z
// on all 38 output pins, and emits post-edge rows matching ir.dsp_ir_ref.simulate_ir_stream.
`timescale 1ns/1ps

`ifndef CLONE_SLOTS
`define CLONE_SLOTS 68
`endif

module tb_ir_cloner;
  localparam int CLONE_SLOTS = `CLONE_SLOTS;

  reg clk        = 1'b0;
  reg rst        = 1'b0;
  reg valid      = 1'b0;
  reg ir_rx_n    = 1'b1;
  reg clone_arm  = 1'b0;
  reg clone_fire = 1'b0;

  wire               maj_rx_n;
  wire               capturing;
  wire               pair_strobe;
  wire        [6:0]  pair_idx;
  wire        [10:0] mark_ticks;
  wire        [10:0] space_ticks;
  wire        [10:0] leader_mark;
  wire        [10:0] leader_space;
  wire signed [13:0] f0_mark;
  wire signed [13:0] f1_space;
  wire signed [13:0] f2_pair_sum;
  wire signed [13:0] f3_mark_minus_space;
  wire signed [13:0] f4_leader_mark;
  wire signed [13:0] f5_leader_space;
  wire signed [13:0] f6_norm_pd_margin;
  wire signed [13:0] f7_norm_pw_margin;
  wire        [2:0]  proto_vote;
  wire               bit_vote;
  wire               space_2t_vote;
  wire               is_leader_vote;
  wire               ood_vote;
  wire        [15:0] cmp_mask;
  wire        [2:0]  locked_proto;
  wire        [2:0]  rx_proto;
  wire        [7:0]  rx_addr;
  wire        [7:0]  rx_cmd;
  wire        [3:0]  rx_button;
  wire        [31:0] rx_bits;
  wire        [5:0]  rx_bit_count;
  wire               integrity_ok;
  wire               frame_valid;
  wire               ood_alert;
  wire        [6:0]  clone_len;
  wire               clone_ready;
  wire               clone_active;
  wire               clone_tx_env;
  wire               clone_tx_carrier;
  wire               clone_ir_led_n;
  wire               clone_done;

  ir_cloner_top #(
    .CLONE_SLOTS(CLONE_SLOTS)
  ) dut (
    .clk                 (clk),
    .rst                 (rst),
    .valid               (valid),
    .ir_rx_n             (ir_rx_n),
    .clone_arm           (clone_arm),
    .clone_fire          (clone_fire),
    .maj_rx_n            (maj_rx_n),
    .capturing           (capturing),
    .pair_strobe         (pair_strobe),
    .pair_idx            (pair_idx),
    .mark_ticks          (mark_ticks),
    .space_ticks         (space_ticks),
    .leader_mark         (leader_mark),
    .leader_space        (leader_space),
    .f0_mark             (f0_mark),
    .f1_space            (f1_space),
    .f2_pair_sum         (f2_pair_sum),
    .f3_mark_minus_space (f3_mark_minus_space),
    .f4_leader_mark      (f4_leader_mark),
    .f5_leader_space     (f5_leader_space),
    .f6_norm_pd_margin   (f6_norm_pd_margin),
    .f7_norm_pw_margin   (f7_norm_pw_margin),
    .proto_vote          (proto_vote),
    .bit_vote            (bit_vote),
    .space_2t_vote       (space_2t_vote),
    .is_leader_vote      (is_leader_vote),
    .ood_vote            (ood_vote),
    .cmp_mask            (cmp_mask),
    .locked_proto        (locked_proto),
    .rx_proto            (rx_proto),
    .rx_addr             (rx_addr),
    .rx_cmd              (rx_cmd),
    .rx_button           (rx_button),
    .rx_bits             (rx_bits),
    .rx_bit_count        (rx_bit_count),
    .integrity_ok        (integrity_ok),
    .frame_valid         (frame_valid),
    .ood_alert           (ood_alert),
    .clone_len           (clone_len),
    .clone_ready         (clone_ready),
    .clone_active        (clone_active),
    .clone_tx_env        (clone_tx_env),
    .clone_tx_carrier    (clone_tx_carrier),
    .clone_ir_led_n      (clone_ir_led_n),
    .clone_done          (clone_done)
  );

  wire all_pins_xor = ^{
    maj_rx_n, capturing, pair_strobe, pair_idx,
    mark_ticks, space_ticks, leader_mark, leader_space,
    f0_mark, f1_space, f2_pair_sum, f3_mark_minus_space,
    f4_leader_mark, f5_leader_space, f6_norm_pd_margin, f7_norm_pw_margin,
    proto_vote, bit_vote, space_2t_vote, is_leader_vote, ood_vote, cmp_mask,
    locked_proto, rx_proto, rx_addr, rx_cmd, rx_button, rx_bits, rx_bit_count,
    integrity_ok, frame_valid, ood_alert,
    clone_len, clone_ready, clone_active, clone_tx_env, clone_tx_carrier, clone_ir_led_n, clone_done
  };

  integer fd, fo, n, r_in, v_in, rx_in, arm_in, fire_in, cycle;
  reg [4095:0] vec_path, out_path, vcd_path;

  initial begin
    if (!$value$plusargs("vec=%s", vec_path) || !$value$plusargs("out=%s", out_path)) begin
      $display("FATAL: tb_ir_cloner requires +vec=<path> +out=<path>");
      $finish(1);
    end
    if ($value$plusargs("vcd=%s", vcd_path)) begin
      $dumpfile(vcd_path);
      $dumpvars(0, tb_ir_cloner);
    end

    fd = $fopen(vec_path, "r");
    fo = $fopen(out_path, "w");
    if (fd == 0 || fo == 0) begin
      $display("FATAL: tb_ir_cloner failed to open vector or output file");
      $finish(1);
    end

    cycle = 0;
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%d %d %d %d %d\n", r_in, v_in, rx_in, arm_in, fire_in);
      if (n == 5) begin
        clk        = 1'b0;
        rst        = (r_in != 0);
        valid      = (v_in != 0);
        ir_rx_n    = (rx_in != 0);
        clone_arm  = (arm_in != 0);
        clone_fire = (fire_in != 0);
        #5;
        clk = 1'b1;
        #1;
        if (all_pins_xor === 1'bx) begin
          $display("FATAL: X/Z detected on ir_cloner_top output pin at cycle %0d", cycle);
          $fclose(fd);
          $fclose(fo);
          $finish(1);
        end
        $fdisplay(
          fo,
          "%0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
          cycle,
          rst,
          valid,
          ir_rx_n,
          clone_arm,
          clone_fire,
          maj_rx_n,
          capturing,
          pair_strobe,
          pair_idx,
          mark_ticks,
          space_ticks,
          leader_mark,
          leader_space,
          $signed(f0_mark),
          $signed(f1_space),
          $signed(f2_pair_sum),
          $signed(f3_mark_minus_space),
          $signed(f4_leader_mark),
          $signed(f5_leader_space),
          $signed(f6_norm_pd_margin),
          $signed(f7_norm_pw_margin),
          proto_vote,
          bit_vote,
          space_2t_vote,
          is_leader_vote,
          ood_vote,
          cmp_mask,
          locked_proto,
          rx_proto,
          rx_addr,
          rx_cmd,
          rx_button,
          rx_bits,
          rx_bit_count,
          integrity_ok,
          frame_valid,
          ood_alert,
          clone_len,
          clone_ready,
          clone_active,
          clone_tx_env,
          clone_tx_carrier,
          clone_ir_led_n,
          clone_done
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
