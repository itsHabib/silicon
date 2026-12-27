`timescale 1ns/1ps
// Top-level Zero-Multiplier Streaming SDR Receiver (rtl_m2/receiver_top.sv).
// Connects dsp_frontend, pluggable decision_core, and packet_fsm.

module receiver_top #(
  parameter int WIDTH           = 10,
  parameter bit DYNAMIC_TIMING  = 1'b0,
  parameter bit GLITCH_BLANKING = 1'b0
) (
  input  wire                    clk,
  input  wire                    rst,
  input  wire                    valid,
  input  wire signed [WIDTH-1:0] i_in,
  input  wire signed [WIDTH-1:0] q_in,
  output wire        [9:0]       env10,
  output wire signed [7:0]       phi8,
  output wire signed [7:0]       dphi1,
  output wire signed [11:0]      cfo_q4,
  output wire signed [13:0]      f0_env,
  output wire signed [13:0]      f1_env_rel,
  output wire signed [13:0]      f2_manch_delta,
  output wire signed [13:0]      f3_env_mad,
  output wire signed [13:0]      f4_dphi_rel,
  output wire signed [13:0]      f5_dphi_mad,
  output wire signed [13:0]      f6_psk_cos,
  output wire signed [13:0]      f7_psk_sin,
  output wire signed [13:0]      raw_dphi_sum16,
  output wire signed [13:0]      raw_psk_cos,
  output wire signed [13:0]      raw_psk_sin,
  output wire        [2:0]       mod_vote,
  output wire                    bit_b1,
  output wire                    bit_b0,
  output wire        [15:0]      cmp_mask,
  output wire                    sym_strobe,
  output wire        [2:0]       fsm_state,
  output wire        [2:0]       locked_mod,
  output wire        [7:0]       rx_device,
  output wire        [7:0]       rx_button,
  output wire        [7:0]       rx_crc,
  output wire        [7:0]       crc_reg,
  output wire                    crc_ok,
  output wire                    frame_valid,
  output wire                    ood_alert
);
  wire        [9:0]  env_onset;
  wire               inst_spike;
  wire               edge_pulse;
  wire               ood_vote;
  wire               carrier_active;
  wire               freeze_trackers;

  dsp_frontend #(
    .WIDTH(WIDTH)
  ) u_dsp_frontend (
    .clk             (clk),
    .rst             (rst),
    .valid           (valid),
    .i_in            (i_in),
    .q_in            (q_in),
    .freeze_trackers (freeze_trackers),
    .carrier_active  (carrier_active),
    .env10           (env10),
    .env_onset       (env_onset),
    .phi8            (phi8),
    .dphi1           (dphi1),
    .cfo_q4          (cfo_q4),
    .f0_env          (f0_env),
    .f1_env_rel      (f1_env_rel),
    .f2_manch_delta  (f2_manch_delta),
    .f3_env_mad      (f3_env_mad),
    .f4_dphi_rel     (f4_dphi_rel),
    .f5_dphi_mad     (f5_dphi_mad),
    .f6_psk_cos      (f6_psk_cos),
    .f7_psk_sin      (f7_psk_sin),
    .raw_dphi_sum16  (raw_dphi_sum16),
    .raw_psk_cos     (raw_psk_cos),
    .raw_psk_sin     (raw_psk_sin),
    .inst_spike      (inst_spike),
    .edge_pulse      (edge_pulse)
  );

  decision_core u_decision_core (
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
    .locked_mod     (locked_mod),
    .mod_vote       (mod_vote),
    .bit_b1         (bit_b1),
    .bit_b0         (bit_b0),
    .ood_vote       (ood_vote),
    .cmp_mask       (cmp_mask)
  );

  packet_fsm #(
    .DYNAMIC_TIMING  (DYNAMIC_TIMING),
    .GLITCH_BLANKING (GLITCH_BLANKING)
  ) u_packet_fsm (
    .clk             (clk),
    .rst             (rst),
    .valid           (valid),
    .env_onset       (env_onset),
    .f0_env          (f0_env),
    .inst_spike      (inst_spike),
    .edge_pulse      (edge_pulse),
    .mod_vote        (mod_vote),
    .bit_b1          (bit_b1),
    .bit_b0          (bit_b0),
    .ood_vote        (ood_vote),
    .carrier_active  (carrier_active),
    .freeze_trackers (freeze_trackers),
    .sym_strobe      (sym_strobe),
    .fsm_state       (fsm_state),
    .locked_mod      (locked_mod),
    .rx_device       (rx_device),
    .rx_button       (rx_button),
    .rx_crc          (rx_crc),
    .crc_reg         (crc_reg),
    .crc_ok          (crc_ok),
    .frame_valid     (frame_valid),
    .ood_alert       (ood_alert)
  );
endmodule
