`timescale 1ns/1ps
// Fixed-threshold baseline decision core (rtl_m2/classical_core.sv).
// Implements the shared pluggable `decision_core` contract matching sdr.dsp_ref.classical_core_decide.

module decision_core (
  input  wire signed [13:0] f0_env,
  input  wire signed [13:0] f1_env_rel,
  input  wire signed [13:0] f2_manch_delta,
  input  wire signed [13:0] f3_env_mad,
  input  wire signed [13:0] f4_dphi_rel,
  input  wire signed [13:0] f5_dphi_mad,
  input  wire signed [13:0] f6_psk_cos,
  input  wire signed [13:0] f7_psk_sin,
  input  wire signed [13:0] raw_dphi_sum16,
  input  wire signed [13:0] raw_psk_cos,
  input  wire signed [13:0] raw_psk_sin,
  input  wire        [2:0]  locked_mod,
  output wire        [2:0]  mod_vote,
  output wire               bit_b1,
  output wire               bit_b0,
  output wire               ood_vote,
  output wire        [15:0] cmp_mask
);
  localparam [2:0] MOD_IDLE      = 3'd0;
  localparam [2:0] MOD_OOK_PWM   = 3'd1;
  localparam [2:0] MOD_OOK_MANCH = 3'd2;
  localparam [2:0] MOD_FSK2      = 3'd3;
  localparam [2:0] MOD_BPSK      = 3'd4;
  localparam [2:0] MOD_QPSK      = 3'd5;

  // Keep unused CFO-compensated wires referenced cleanly for lint-free synthesis
  wire unused_comp = &{1'b0, f4_dphi_rel, f6_psk_cos, f7_psk_sin};

  wire signed [16:0] f1_ext      = {{3{f1_env_rel[13]}}, f1_env_rel};
  wire signed [16:0] f1_abs      = f1_env_rel[13] ? (-f1_ext) : f1_ext;
  wire signed [16:0] f2_ext      = {{3{f2_manch_delta[13]}}, f2_manch_delta};
  wire signed [16:0] f2_abs      = f2_manch_delta[13] ? (-f2_ext) : f2_ext;
  wire signed [16:0] raw_sin_ext = {{3{raw_psk_sin[13]}}, raw_psk_sin};
  wire signed [16:0] raw_sin_abs = raw_psk_sin[13] ? (-raw_sin_ext) : raw_sin_ext;

  wire signed [16:0] c2_lhs = f2_abs - (f1_abs <<< 1);

  wire c0 = (f0_env <= 14'sd70);
  wire c1 = (f3_env_mad <= 14'sd78);
  wire c2 = (c2_lhs <= 17'sd80);
  wire c3 = (f5_dphi_mad <= 14'sd145);
  wire c4 = (raw_sin_abs <= 17'sd56);
`ifdef MUTANT_CLASSICAL_LT
  wire c5 = (f0_env < 14'sd185);
  wire c7 = (raw_dphi_sum16 < 14'sd0);
`else
  wire c5 = (f0_env <= 14'sd185);
  wire c7 = (raw_dphi_sum16 <= 14'sd0);
`endif
  wire c6 = (f2_manch_delta <= 14'sd0);
  wire c8 = (raw_psk_cos <= 14'sd0);
  wire c9 = (raw_psk_sin <= 14'sd0);

  assign cmp_mask = {5'b0, unused_comp & 1'b0, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0};
  assign ood_vote = (f5_dphi_mad > 14'sd430) && (f0_env > 14'sd150);

  assign mod_vote =
      c0  ? MOD_IDLE :
      ~c1 ? (c2 ? MOD_OOK_PWM : MOD_OOK_MANCH) :
      ~c3 ? MOD_FSK2 :
            (c4 ? MOD_BPSK : MOD_QPSK);

  wire [2:0] active_mod = (locked_mod != MOD_IDLE) ? locked_mod : mod_vote;

  reg b1_r;
  reg b0_r;
  always @* begin
    case (active_mod)
      MOD_OOK_PWM:   begin b1_r = ~c5; b0_r = 1'b0; end
      MOD_OOK_MANCH: begin b1_r = ~c6; b0_r = 1'b0; end
      MOD_FSK2:      begin b1_r = ~c7; b0_r = 1'b0; end
      MOD_BPSK:      begin b1_r =  c8; b0_r = 1'b0; end
      MOD_QPSK:      begin b1_r =  c9; b0_r =  c8;  end
      default:       begin b1_r = 1'b0; b0_r = 1'b0; end
    endcase
  end

  assign bit_b1 = b1_r;
  assign bit_b0 = b0_r;
endmodule
