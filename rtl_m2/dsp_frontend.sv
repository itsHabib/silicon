`timescale 1ns/1ps
// Zero-multiplier streaming DSP front-end (rtl_m2/dsp_frontend.sv).
// Bit-exact hardware implementation of sdr.dsp_ref.DspState across WIDTH in {10, 6, 4}.

module dsp_frontend #(
  parameter int WIDTH = 10
) (
  input  wire                    clk,
  input  wire                    rst,
  input  wire                    valid,
  input  wire signed [WIDTH-1:0] i_in,
  input  wire signed [WIDTH-1:0] q_in,
  input  wire                    freeze_trackers,
  input  wire                    carrier_active,
  output wire        [9:0]       env10,
  output wire        [9:0]       env_onset,
  output wire signed [7:0]       phi8,
  output wire signed [7:0]       dphi1,
  output reg  signed [11:0]      cfo_q4,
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
  output wire                    inst_spike,
  output wire                    edge_pulse
);
  localparam int SHIFT = 10 - WIDTH;

  wire [WIDTH-1:0] env_w;
  wire signed [7:0] phi_w;

  cordic_vec #(
    .WIDTH(WIDTH)
  ) u_cordic (
    .i_in(i_in),
    .q_in(q_in),
    .env_w(env_w),
    .phi_w(phi_w)
  );

  reg                    have_prev;
  reg        [3:0]       act_hist;
  reg        [WIDTH-1:0] env_hist  [0:15];
  reg signed [7:0]       phi_hist  [0:16];
  reg signed [7:0]       dphi_hist [0:15];
  reg signed [13:0]      env_avg_q3;
  reg signed [13:0]      env_mad_q3;
  reg signed [13:0]      dphi_mad_q3;

  integer init_idx;
  initial begin
    have_prev   = 1'b0;
    act_hist    = 4'b0000;
    env_avg_q3  = 14'sd0;
    env_mad_q3  = 14'sd0;
    cfo_q4      = 12'sd0;
    dphi_mad_q3 = 14'sd0;
    for (init_idx = 0; init_idx < 16; init_idx = init_idx + 1) begin
      env_hist[init_idx]  = {WIDTH{1'b0}};
      dphi_hist[init_idx] = 8'sd0;
    end
    for (init_idx = 0; init_idx < 17; init_idx = init_idx + 1) begin
      phi_hist[init_idx] = 8'sd0;
    end
  end

  // Combinational outputs derived from registered state (matches DspState.outputs)
  wire [9+WIDTH:0] env10_0_wide = ({10'd0, env_hist[0]} << SHIFT);
  wire [9+WIDTH:0] env10_1_wide = ({10'd0, env_hist[1]} << SHIFT);
  wire [9+WIDTH:0] env10_2_wide = ({10'd0, env_hist[2]} << SHIFT);
  wire [9+WIDTH:0] env10_3_wide = ({10'd0, env_hist[3]} << SHIFT);
  wire [9:0] env10_0 = env10_0_wide[9:0];
  wire [9:0] env10_1 = env10_1_wide[9:0];
  wire [9:0] env10_2 = env10_2_wide[9:0];
  wire [9:0] env10_3 = env10_3_wide[9:0];

  wire [2:0] act_cnt4 =
      {2'b0, act_hist[0]} + {2'b0, act_hist[1]} +
      {2'b0, act_hist[2]} + {2'b0, act_hist[3]};
  wire [11:0] env_onset_sum =
      {2'b0, env10_0} + {2'b0, env10_1} + {2'b0, env10_2} + {2'b0, env10_3};
  assign env10     = env10_0;
  assign env_onset = (act_cnt4 >= 3'd3) ? env_onset_sum[11:2] : 10'd0;
  assign phi8      = phi_hist[0];
  assign dphi1     = dphi_hist[0];

  // Narrow WIDTH-bit boxcar sums shifted to 10-bit scale
  wire [WIDTH+2:0] raw_sum8_late =
      {3'b0, env_hist[0]} + {3'b0, env_hist[1]} + {3'b0, env_hist[2]} + {3'b0, env_hist[3]} +
      {3'b0, env_hist[4]} + {3'b0, env_hist[5]} + {3'b0, env_hist[6]} + {3'b0, env_hist[7]};
  wire [WIDTH+2:0] raw_sum8_early =
      {3'b0, env_hist[8]}  + {3'b0, env_hist[9]}  + {3'b0, env_hist[10]} + {3'b0, env_hist[11]} +
      {3'b0, env_hist[12]} + {3'b0, env_hist[13]} + {3'b0, env_hist[14]} + {3'b0, env_hist[15]};

  wire [18+WIDTH:0] sum8_late_wide  = ({16'd0, raw_sum8_late} << SHIFT);
  wire [18+WIDTH:0] sum8_early_wide = ({16'd0, raw_sum8_early} << SHIFT);
  wire signed [15:0] sum8_late  = $signed(sum8_late_wide[15:0]);
  wire signed [15:0] sum8_early = $signed(sum8_early_wide[15:0]);
  wire signed [15:0] sum16      = sum8_early + sum8_late;
  wire signed [15:0] sum16_shr4 = sum16 >>> 4;
  wire signed [15:0] manch_shr3 = (sum8_early - sum8_late) >>> 3;

  assign f0_env         = sum16_shr4[13:0];
  wire signed [13:0] env_avg = env_avg_q3 >>> 3;
  assign f1_env_rel     = f0_env - env_avg;
  assign f2_manch_delta = manch_shr3[13:0];
  assign f3_env_mad     = env_mad_q3 >>> 3;

  assign raw_dphi_sum16 =
      {{6{dphi_hist[0][7]}},  dphi_hist[0]}  + {{6{dphi_hist[1][7]}},  dphi_hist[1]}  +
      {{6{dphi_hist[2][7]}},  dphi_hist[2]}  + {{6{dphi_hist[3][7]}},  dphi_hist[3]}  +
      {{6{dphi_hist[4][7]}},  dphi_hist[4]}  + {{6{dphi_hist[5][7]}},  dphi_hist[5]}  +
      {{6{dphi_hist[6][7]}},  dphi_hist[6]}  + {{6{dphi_hist[7][7]}},  dphi_hist[7]}  +
      {{6{dphi_hist[8][7]}},  dphi_hist[8]}  + {{6{dphi_hist[9][7]}},  dphi_hist[9]}  +
      {{6{dphi_hist[10][7]}}, dphi_hist[10]} + {{6{dphi_hist[11][7]}}, dphi_hist[11]} +
      {{6{dphi_hist[12][7]}}, dphi_hist[12]} + {{6{dphi_hist[13][7]}}, dphi_hist[13]} +
      {{6{dphi_hist[14][7]}}, dphi_hist[14]} + {{6{dphi_hist[15][7]}}, dphi_hist[15]};

  wire signed [13:0] cfo_q4_s14 = {{2{cfo_q4[11]}}, cfo_q4};
  assign f4_dphi_rel = raw_dphi_sum16 - cfo_q4_s14;
  assign f5_dphi_mad = dphi_mad_q3;

  // Symbol-spaced differential phase and piecewise L1 cos/sin projections
  wire signed [7:0] raw_dphi_16      = phi_hist[0] - phi_hist[16];
  wire signed [7:0] cfo_sym8         = cfo_q4[7:0];
  wire signed [7:0] dphi_sym_rel     = raw_dphi_16 - cfo_sym8;
  wire signed [7:0] dphi_sym_rel_m64 = dphi_sym_rel - 8'sd64;
  wire signed [7:0] raw_dphi_16_m64  = raw_dphi_16 - 8'sd64;

  wire signed [13:0] dphi_sym_rel_ext     = {{6{dphi_sym_rel[7]}}, dphi_sym_rel};
  wire signed [13:0] dphi_sym_rel_abs     = dphi_sym_rel[7] ? (-dphi_sym_rel_ext) : dphi_sym_rel_ext;
  wire signed [13:0] dphi_sym_rel_m64_ext = {{6{dphi_sym_rel_m64[7]}}, dphi_sym_rel_m64};
  wire signed [13:0] dphi_sym_rel_m64_abs = dphi_sym_rel_m64[7] ? (-dphi_sym_rel_m64_ext) : dphi_sym_rel_m64_ext;

  wire signed [13:0] raw_dphi_16_ext      = {{6{raw_dphi_16[7]}}, raw_dphi_16};
  wire signed [13:0] raw_dphi_16_abs      = raw_dphi_16[7] ? (-raw_dphi_16_ext) : raw_dphi_16_ext;
  wire signed [13:0] raw_dphi_16_m64_ext  = {{6{raw_dphi_16_m64[7]}}, raw_dphi_16_m64};
  wire signed [13:0] raw_dphi_16_m64_abs  = raw_dphi_16_m64[7] ? (-raw_dphi_16_m64_ext) : raw_dphi_16_m64_ext;

  assign f6_psk_cos  = (14'sd64 - dphi_sym_rel_abs) <<< 2;
  assign f7_psk_sin  = (14'sd64 - dphi_sym_rel_m64_abs) <<< 2;
  assign raw_psk_cos = (14'sd64 - raw_dphi_16_abs) <<< 2;
  assign raw_psk_sin = (14'sd64 - raw_dphi_16_m64_abs) <<< 2;

  wire signed [13:0] dphi_0_ext = {{6{dphi_hist[0][7]}}, dphi_hist[0]};
  wire signed [13:0] dphi_0_abs = dphi_hist[0][7] ? (-dphi_0_ext) : dphi_0_ext;
  assign inst_spike = ((env10_0 >= 10'd490) && (dphi_0_abs > 14'sd80)) ||
                      ((f5_dphi_mad > 14'sd430) && (f0_env > 14'sd140));

  wire env_rise_140 = (env10_0 >= env10_1) && ((env10_0 - env10_1) >= 10'd140);
  wire env_fall_140 = (env10_1 >= env10_0) && ((env10_1 - env10_0) >= 10'd140) && (f2_manch_delta < -14'sd80);
  wire signed [7:0]  dphi_01_diff8 = dphi_hist[0] - dphi_hist[1];
  wire signed [13:0] dphi_01_ext   = {{6{dphi_01_diff8[7]}}, dphi_01_diff8};
  wire signed [13:0] dphi_01_abs   = dphi_01_diff8[7] ? (-dphi_01_ext) : dphi_01_ext;
  assign edge_pulse = env_rise_140 || env_fall_140 ||
                      ((env10_0 >= 10'd180) && (env10_1 >= 10'd180) &&
                       (dphi_hist[0][7] ^ dphi_hist[1][7]) && (dphi_01_abs >= 14'sd28));

  // Next-state combinational paths for DspState.step
`ifdef MUTANT_PHASE_NOWRAP
  wire signed [8:0] dphi_unwrap9 =
      {{1{phi_w[7]}}, phi_w} - {{1{phi_hist[0][7]}}, phi_hist[0]};
  wire signed [7:0] dphi_raw =
      (dphi_unwrap9 > 9'sd127)  ?  8'sd127 :
      (dphi_unwrap9 < -9'sd128) ? -8'sd128 : dphi_unwrap9[7:0];
`else
  wire signed [7:0] dphi_raw = phi_w - phi_hist[0];
`endif
  wire signed [7:0] dphi_1_new = have_prev ? dphi_raw : 8'sd0;

  wire signed [WIDTH:0] i_ext   = {i_in[WIDTH-1], i_in};
  wire signed [WIDTH:0] q_ext   = {q_in[WIDTH-1], q_in};
  wire        [WIDTH:0] i_abs_u = i_in[WIDTH-1] ? (-i_ext) : i_ext;
  wire        [WIDTH:0] q_abs_u = q_in[WIDTH-1] ? (-q_ext) : q_ext;
  wire      [WIDTH+1:0] l1_raw  = {1'b0, i_abs_u} + {1'b0, q_abs_u};
  wire   [11+WIDTH:0]   l1_wide = ({10'd0, l1_raw} << SHIFT);
  wire                  act_new = (l1_wide[11:0] >= 12'd192);

  wire [9+WIDTH:0] env10_new_wide = ({10'd0, env_w} << SHIFT);
  wire [9:0]       env10_new      = env10_new_wide[9:0];
  wire [2:0]       act_new_cnt4   =
      {2'b0, act_new} + {2'b0, act_hist[0]} + {2'b0, act_hist[1]} + {2'b0, act_hist[2]};
  wire [11:0]      onset_new_sum  =
      {2'b0, env10_new} + {2'b0, env10_0} + {2'b0, env10_1} + {2'b0, env10_2};
  wire             onset_now = (act_new_cnt4 >= 3'd3) && (onset_new_sum[11:2] > 10'd135);

  wire signed [17:0] dphi_clamped_s18 =
      (dphi_1_new < -8'sd64) ? -18'sd64 :
      (dphi_1_new >  8'sd63) ?  18'sd63 : {{10{dphi_1_new[7]}}, dphi_1_new};

  wire signed [17:0] env10_new_s18 = $signed({8'b0, env10_new});
  wire signed [17:0] env_avg_s18   = {{4{env_avg_q3[13]}}, env_avg_q3};
  wire signed [17:0] env_avg_upd_s18 =
      env_avg_s18 + (((env10_new_s18 <<< 3) - env_avg_s18) >>> 4);
  wire signed [13:0] env_avg_upd_q3 = env_avg_upd_s18[13:0];

  wire signed [17:0] cfo_s18 = {{6{cfo_q4[11]}}, cfo_q4};
  wire signed [17:0] cfo_upd_s18 =
      cfo_s18 + (((dphi_clamped_s18 <<< 4) - cfo_s18) >>> 4);
  wire signed [11:0] cfo_upd_q4 =
      (cfo_upd_s18 >  18'sd2047) ?  12'sd2047 :
      (cfo_upd_s18 < -18'sd2048) ? -12'sd2048 : cfo_upd_s18[11:0];

  wire active_or_onset = carrier_active || onset_now;
  wire track_means     = active_or_onset && (!freeze_trackers);

  // In DspState.step, env_mad_q3 and dphi_mad_q3 read the post-update env_avg_q3 and cfo_q4.
  wire signed [13:0] eff_env_avg_q3 = track_means ? env_avg_upd_q3 : env_avg_q3;
  wire signed [11:0] eff_cfo_q4     = track_means ? cfo_upd_q4     : cfo_q4;

  wire signed [17:0] eff_env_avg_s18 = {{4{eff_env_avg_q3[13]}}, eff_env_avg_q3};
  wire signed [17:0] env_err_s18     = env10_new_s18 - (eff_env_avg_s18 >>> 3);
  wire signed [17:0] env_diff_s18    = (env_err_s18 < 18'sd0) ? (-env_err_s18) : env_err_s18;
  wire signed [17:0] env_mad_s18     = {{4{env_mad_q3[13]}}, env_mad_q3};
  wire signed [17:0] env_mad_upd_s18 =
      env_mad_s18 + (((env_diff_s18 <<< 3) - env_mad_s18) >>> 4);

  wire signed [17:0] eff_cfo_s18     = {{6{eff_cfo_q4[11]}}, eff_cfo_q4};
  wire signed [17:0] cfo_est_s18     = eff_cfo_s18 >>> 4;
  wire signed [17:0] dphi_1_s18      = {{10{dphi_1_new[7]}}, dphi_1_new};
  wire signed [17:0] dphi_err_s18    = dphi_1_s18 - cfo_est_s18;
  wire signed [17:0] dphi_abs_s18    = (dphi_err_s18 < 18'sd0) ? (-dphi_err_s18) : dphi_err_s18;
  wire signed [17:0] dphi_diff_s18   = (dphi_abs_s18 > 18'sd127) ? 18'sd127 : dphi_abs_s18;
  wire signed [17:0] dphi_mad_s18    = {{4{dphi_mad_q3[13]}}, dphi_mad_q3};
  wire signed [17:0] dphi_mad_upd_s18 =
      dphi_mad_s18 + (((dphi_diff_s18 <<< 3) - dphi_mad_s18) >>> 4);

  wire signed [17:0] cfo_decay_s18 = cfo_s18 - (cfo_s18 >>> 3);
  wire signed [11:0] cfo_decay_q4 =
      (cfo_decay_s18 >  18'sd2047) ?  12'sd2047 :
      (cfo_decay_s18 < -18'sd2048) ? -12'sd2048 : cfo_decay_s18[11:0];

  integer k;
  always @(posedge clk) begin
    if (rst) begin
      have_prev   <= 1'b0;
      act_hist    <= 4'b0000;
      env_avg_q3  <= 14'sd0;
      env_mad_q3  <= 14'sd0;
      cfo_q4      <= 12'sd0;
      dphi_mad_q3 <= 14'sd0;
      for (k = 0; k < 16; k = k + 1) begin
        env_hist[k]  <= {WIDTH{1'b0}};
        dphi_hist[k] <= 8'sd0;
      end
      for (k = 0; k < 17; k = k + 1) begin
        phi_hist[k] <= 8'sd0;
      end
    end else if (valid) begin
      have_prev <= 1'b1;
      act_hist  <= {act_hist[2:0], act_new};
      env_hist[0] <= env_w;
      for (k = 1; k < 16; k = k + 1) begin
        env_hist[k] <= env_hist[k - 1];
      end

      phi_hist[0] <= phi_w;
      for (k = 1; k < 17; k = k + 1) begin
        phi_hist[k] <= phi_hist[k - 1];
      end

      dphi_hist[0] <= dphi_1_new;
      for (k = 1; k < 16; k = k + 1) begin
        dphi_hist[k] <= dphi_hist[k - 1];
      end

      if (active_or_onset) begin
        if (!freeze_trackers) begin
          env_avg_q3 <= env_avg_upd_q3;
          cfo_q4     <= cfo_upd_q4;
        end
        env_mad_q3  <= env_mad_upd_s18[13:0];
        dphi_mad_q3 <= dphi_mad_upd_s18[13:0];
      end else begin
        env_avg_q3  <= env_avg_q3 - (env_avg_q3 >>> 3);
        env_mad_q3  <= env_mad_q3 - (env_mad_q3 >>> 3);
        cfo_q4      <= cfo_decay_q4;
        dphi_mad_q3 <= dphi_mad_q3 - (dphi_mad_q3 >>> 3);
      end
    end
  end
endmodule
