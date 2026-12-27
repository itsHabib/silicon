`timescale 1ns/1ps
// Universal Remote 32-Bit Packet Decoder & Timing/Hysteresis FSM (rtl_m2/packet_fsm.sv).
// Bit-exact hardware implementation of sdr.dsp_ref.PacketFsmState.

module packet_fsm #(
  parameter bit DYNAMIC_TIMING  = 1'b0,
  parameter bit GLITCH_BLANKING = 1'b0
) (
  input  wire               clk,
  input  wire               rst,
  input  wire               valid,
  input  wire        [9:0]  env_onset,
  input  wire signed [13:0] f0_env,
  input  wire               inst_spike,
  input  wire               edge_pulse,
  input  wire        [2:0]  mod_vote,
  input  wire               bit_b1,
  input  wire               bit_b0,
  input  wire               ood_vote,
  output wire               carrier_active,
  output wire               freeze_trackers,
  output wire               sym_strobe,
  output reg         [2:0]  fsm_state,
  output reg         [2:0]  locked_mod,
  output reg         [7:0]  rx_device,
  output reg         [7:0]  rx_button,
  output reg         [7:0]  rx_crc,
  output reg         [7:0]  crc_reg,
  output reg                crc_ok,
  output reg                frame_valid,
  output reg                ood_alert
);
  localparam [2:0] FSM_IDLE     = 3'd0;
  localparam [2:0] FSM_PREAMBLE = 3'd1;
  localparam [2:0] FSM_SYNC     = 3'd2;
  localparam [2:0] FSM_PAYLOAD  = 3'd3;
  localparam [2:0] FSM_CRC      = 3'd4;
  localparam [2:0] FSM_VERIFY   = 3'd5;
  localparam [2:0] FSM_DONE     = 3'd6;

  localparam [2:0] MOD_IDLE    = 3'd0;
  localparam [2:0] MOD_OOK_PWM = 3'd1;
  localparam [2:0] MOD_BPSK    = 3'd4;
  localparam [2:0] MOD_QPSK    = 3'd5;

  localparam [7:0] SYNC_BYTE = 8'hD3;
`ifdef MUTANT_CRC_POLY
  localparam [7:0] CRC8_POLY = 8'h05;
`else
  localparam [7:0] CRC8_POLY = 8'h07;
`endif

  reg [3:0] phase_cnt;
  reg [3:0] preamble_syms;
  reg [7:0] sync_timeout;
  reg [4:0] bit_cnt;
  reg [3:0] mod_votes_1;
  reg [3:0] mod_votes_2;
  reg [3:0] mod_votes_3;
  reg [3:0] mod_votes_4;
  reg [3:0] mod_votes_5;
  reg [7:0] shift_reg;
  reg [3:0] ood_streak;
  reg [3:0] drop_hold;
  reg       prev_b1;
  reg       prev_b0;
  reg [3:0] nudge_cooldown;
  reg signed [2:0] pll_err;

  initial begin
    fsm_state      = FSM_IDLE;
    phase_cnt      = 4'd0;
    preamble_syms  = 4'd0;
    sync_timeout   = 8'd0;
    bit_cnt        = 5'd0;
    locked_mod     = MOD_IDLE;
    mod_votes_1    = 4'd0;
    mod_votes_2    = 4'd0;
    mod_votes_3    = 4'd0;
    mod_votes_4    = 4'd0;
    mod_votes_5    = 4'd0;
    shift_reg      = 8'd0;
    crc_reg        = 8'd0;
    rx_device      = 8'd0;
    rx_button      = 8'd0;
    rx_crc         = 8'd0;
    crc_ok         = 1'b0;
    frame_valid    = 1'b0;
    ood_streak     = 4'd0;
    ood_alert      = 1'b0;
    drop_hold      = 4'd0;
    prev_b1        = 1'b0;
    prev_b0        = 1'b0;
    nudge_cooldown = 4'd0;
    pll_err        = 3'sd0;
  end

  assign carrier_active  = (fsm_state != FSM_IDLE);
  assign freeze_trackers = (fsm_state == FSM_SYNC)    ||
                           (fsm_state == FSM_PAYLOAD) ||
                           (fsm_state == FSM_CRC)     ||
                           (fsm_state == FSM_VERIFY)  ||
                           (fsm_state == FSM_DONE)    ||
                           ((fsm_state == FSM_PREAMBLE) && (preamble_syms == 4'd7) && (phase_cnt == 4'd15));
  assign sym_strobe      = valid &&
                           ((fsm_state == FSM_PREAMBLE) ||
                            (fsm_state == FSM_SYNC)     ||
                            (fsm_state == FSM_PAYLOAD)  ||
                            (fsm_state == FSM_CRC)) &&
                           (phase_cnt == 4'd15);

  // Combinational next-state mirroring PacketFsmState.step() sequential semantics
  reg [2:0] next_state;
  reg [3:0] next_phase_cnt;
  reg [3:0] next_preamble_syms;
  reg [7:0] next_sync_timeout;
  reg [4:0] next_bit_cnt;
  reg [2:0] next_locked_mod;
  reg [3:0] next_mod_votes_1;
  reg [3:0] next_mod_votes_2;
  reg [3:0] next_mod_votes_3;
  reg [3:0] next_mod_votes_4;
  reg [3:0] next_mod_votes_5;
  reg [7:0] next_shift_reg;
  reg [7:0] next_crc_reg;
  reg [7:0] next_rx_device;
  reg [7:0] next_rx_button;
  reg [7:0] next_rx_crc;
  reg       next_crc_ok;
  reg       next_frame_valid;
  reg [3:0] next_ood_streak;
  reg       next_ood_alert;
  reg [3:0] next_drop_hold;
  reg       next_prev_b1;
  reg       next_prev_b0;
  reg [3:0] next_nudge_cooldown;
  reg signed [2:0] next_pll_err;
  reg       ood_warmup_done;

  reg       use_b1;
  reg       use_b0;
  reg       onset_now;
  reg       carrier_now;
  reg       is_sample_edge;
  reg [3:0] best_cnt;
  reg [2:0] best_mod;
  reg       fb1;
  reg       fb0;

  always @* begin
    next_state          = fsm_state;
    next_phase_cnt      = phase_cnt;
    next_preamble_syms  = preamble_syms;
    next_sync_timeout   = sync_timeout;
    next_bit_cnt        = bit_cnt;
    next_locked_mod     = locked_mod;
    next_mod_votes_1    = mod_votes_1;
    next_mod_votes_2    = mod_votes_2;
    next_mod_votes_3    = mod_votes_3;
    next_mod_votes_4    = mod_votes_4;
    next_mod_votes_5    = mod_votes_5;
    next_shift_reg      = shift_reg;
    next_crc_reg        = crc_reg;
    next_rx_device      = rx_device;
    next_rx_button      = rx_button;
    next_rx_crc         = rx_crc;
    next_crc_ok         = crc_ok;
    next_frame_valid    = 1'b0;
    next_ood_streak     = ood_streak;
    next_ood_alert      = ood_alert;
    next_drop_hold      = drop_hold;
    next_prev_b1        = prev_b1;
    next_prev_b0        = prev_b0;
    next_nudge_cooldown = nudge_cooldown;
    next_pll_err        = pll_err;

    use_b1         = 1'b0;
    use_b0         = 1'b0;
    onset_now      = 1'b0;
    carrier_now    = 1'b0;
    is_sample_edge = 1'b0;
    best_cnt       = 4'd0;
    best_mod       = MOD_OOK_PWM;
    fb1            = 1'b0;
    fb0            = 1'b0;
    ood_warmup_done = (fsm_state != FSM_IDLE) &&
                      (fsm_state != FSM_DONE) &&
                      !((fsm_state == FSM_PREAMBLE) && (preamble_syms < 4'd3)) &&
                      (f0_env > 14'sd140);

    // OOD streak & sticky alert
    if ((ood_vote || inst_spike) && ood_warmup_done) begin
      next_ood_streak = (ood_streak == 4'd15) ? 4'd15 : (ood_streak + 4'd1);
    end else if (ood_streak > 4'd0) begin
      next_ood_streak = ood_streak - 4'd1;
    end
    if (next_ood_streak >= (GLITCH_BLANKING ? 4'd6 : 4'd3)) begin
      next_ood_alert = 1'b1;
    end

    // Glitch blanking
    if (GLITCH_BLANKING && inst_spike) begin
      use_b1 = prev_b1;
      use_b0 = prev_b0;
    end else begin
      use_b1       = bit_b1;
      use_b0       = bit_b0;
      next_prev_b1 = bit_b1;
      next_prev_b0 = bit_b0;
    end

    onset_now   = (env_onset > 10'd135);
    carrier_now = (f0_env > 14'sd64) || onset_now;

    if (fsm_state == FSM_IDLE) begin
      if (onset_now) begin
        next_state          = FSM_PREAMBLE;
        next_phase_cnt      = 4'd3;
        next_preamble_syms  = 4'd0;
        next_mod_votes_1    = 4'd0;
        next_mod_votes_2    = 4'd0;
        next_mod_votes_3    = 4'd0;
        next_mod_votes_4    = 4'd0;
        next_mod_votes_5    = 4'd0;
        next_locked_mod     = MOD_IDLE;
        next_ood_streak     = 4'd0;
        next_ood_alert      = 1'b0;
        next_drop_hold      = 4'd0;
        next_nudge_cooldown = 4'd0;
        next_pll_err        = 3'sd0;
      end
    end else if (fsm_state == FSM_DONE) begin
      if (!carrier_now) begin
        next_drop_hold = drop_hold + 4'd1;
        if (next_drop_hold >= 4'd8) begin
          next_state      = FSM_IDLE;
          next_locked_mod = MOD_IDLE;
          next_drop_hold  = 4'd0;
        end
      end else begin
        next_drop_hold = 4'd0;
      end
    end else begin
      if ((fsm_state == FSM_PREAMBLE) || (fsm_state == FSM_SYNC)) begin
        if ((f0_env <= 14'sd48) && (!onset_now)) begin
          next_drop_hold = drop_hold + 4'd1;
        end else begin
          next_drop_hold = 4'd0;
        end
      end

      if (((fsm_state == FSM_PREAMBLE) || (fsm_state == FSM_SYNC)) && (next_drop_hold >= 4'd8)) begin
        next_state      = FSM_IDLE;
        next_locked_mod = MOD_IDLE;
        next_drop_hold  = 4'd0;
      end else begin
        // Active packet timing recovery (PREAMBLE, SYNC, PAYLOAD, CRC, VERIFY)
        if (next_nudge_cooldown > 4'd0) begin
          next_nudge_cooldown = next_nudge_cooldown - 4'd1;
        end

        next_phase_cnt = phase_cnt + 4'd1;
        if (DYNAMIC_TIMING && (locked_mod != MOD_OOK_PWM) && (locked_mod != MOD_BPSK) && (locked_mod != MOD_QPSK) && edge_pulse && (next_nudge_cooldown == 4'd0)) begin
          if ((phase_cnt == 4'd2) || (phase_cnt == 4'd3)) begin
            if (pll_err <= -3'sd1) begin
              next_phase_cnt      = phase_cnt;
              next_pll_err        = 3'sd0;
              next_nudge_cooldown = 4'd12;
            end else begin
              next_pll_err = (pll_err == -3'sd4) ? -3'sd4 : (pll_err - 3'sd1);
            end
          end else if ((phase_cnt == 4'd12) || (phase_cnt == 4'd13)) begin
            if (pll_err >= 3'sd1) begin
              next_phase_cnt      = phase_cnt + 4'd2;
              next_pll_err        = 3'sd0;
              next_nudge_cooldown = 4'd12;
            end else begin
              next_pll_err = (pll_err == 3'sd3) ? 3'sd3 : (pll_err + 3'sd1);
            end
          end
        end

        is_sample_edge = (phase_cnt == 4'd15);

        case (fsm_state)
          FSM_PREAMBLE: begin
            if (is_sample_edge) begin
              next_preamble_syms = preamble_syms + 4'd1;
              if (next_preamble_syms >= 4'd3) begin
                case (mod_vote)
                  3'd1: next_mod_votes_1 = (mod_votes_1 == 4'd15) ? 4'd15 : (mod_votes_1 + 4'd1);
                  3'd2: next_mod_votes_2 = (mod_votes_2 == 4'd15) ? 4'd15 : (mod_votes_2 + 4'd1);
                  3'd3: next_mod_votes_3 = (mod_votes_3 == 4'd15) ? 4'd15 : (mod_votes_3 + 4'd1);
                  3'd4: next_mod_votes_4 = (mod_votes_4 == 4'd15) ? 4'd15 : (mod_votes_4 + 4'd1);
                  3'd5: next_mod_votes_5 = (mod_votes_5 == 4'd15) ? 4'd15 : (mod_votes_5 + 4'd1);
                  default: ;
                endcase
              end
              if (next_preamble_syms == 4'd8) begin
                best_mod = 3'd1;
                best_cnt = next_mod_votes_1;
                if (next_mod_votes_2 > best_cnt) begin best_cnt = next_mod_votes_2; best_mod = 3'd2; end
                if (next_mod_votes_3 > best_cnt) begin best_cnt = next_mod_votes_3; best_mod = 3'd3; end
                if (next_mod_votes_4 > best_cnt) begin best_cnt = next_mod_votes_4; best_mod = 3'd4; end
                if (next_mod_votes_5 > best_cnt) begin best_cnt = next_mod_votes_5; best_mod = 3'd5; end
                next_locked_mod   = best_mod;
                next_state        = FSM_SYNC;
                next_shift_reg    = 8'd0;
                next_sync_timeout = 8'd0;
              end
            end
          end

          FSM_SYNC: begin
            next_sync_timeout = sync_timeout + 8'd1;
            if (next_sync_timeout > 8'd192) begin
              next_state     = FSM_DONE;
              next_drop_hold = 4'd0;
            end else if (is_sample_edge) begin
              if (locked_mod == MOD_QPSK) begin
                next_shift_reg = {shift_reg[5:0], use_b1, use_b0};
              end else begin
                next_shift_reg = {shift_reg[6:0], use_b1};
              end
              if (next_shift_reg == SYNC_BYTE) begin
                next_state     = FSM_PAYLOAD;
                next_bit_cnt   = 5'd0;
                next_crc_reg   = 8'd0;
                next_shift_reg = 8'd0;
                next_drop_hold = 4'd0;
              end
            end
          end

          FSM_PAYLOAD: begin
            if (is_sample_edge) begin
              // First bit (all modulations)
              next_shift_reg = {next_shift_reg[6:0], use_b1};
              fb1            = next_crc_reg[7] ^ use_b1;
              next_crc_reg   = {next_crc_reg[6:0], 1'b0} ^ (fb1 ? CRC8_POLY : 8'h00);
              next_bit_cnt   = next_bit_cnt + 5'd1;
              if (next_bit_cnt == 5'd8) begin
                next_rx_device = next_shift_reg;
              end else if (next_bit_cnt == 5'd16) begin
                next_rx_button = next_shift_reg;
                next_state     = FSM_CRC;
                next_bit_cnt   = 5'd0;
                next_shift_reg = 8'd0;
              end

              // Second bit (QPSK dibit LSB)
              if ((locked_mod == MOD_QPSK) && (next_state == FSM_PAYLOAD)) begin
                next_shift_reg = {next_shift_reg[6:0], use_b0};
                fb0            = next_crc_reg[7] ^ use_b0;
                next_crc_reg   = {next_crc_reg[6:0], 1'b0} ^ (fb0 ? CRC8_POLY : 8'h00);
                next_bit_cnt   = next_bit_cnt + 5'd1;
                if (next_bit_cnt == 5'd8) begin
                  next_rx_device = next_shift_reg;
                end else if (next_bit_cnt == 5'd16) begin
                  next_rx_button = next_shift_reg;
                  next_state     = FSM_CRC;
                  next_bit_cnt   = 5'd0;
                  next_shift_reg = 8'd0;
                end
              end
            end
          end

          FSM_CRC: begin
            if (is_sample_edge) begin
              next_shift_reg = {next_shift_reg[6:0], use_b1};
              next_bit_cnt   = next_bit_cnt + 5'd1;
              if (next_bit_cnt == 5'd8) begin
                next_rx_crc = next_shift_reg;
                next_state  = FSM_VERIFY;
              end

              if ((locked_mod == MOD_QPSK) && (next_state == FSM_CRC)) begin
                next_shift_reg = {next_shift_reg[6:0], use_b0};
                next_bit_cnt   = next_bit_cnt + 5'd1;
                if (next_bit_cnt == 5'd8) begin
                  next_rx_crc = next_shift_reg;
                  next_state  = FSM_VERIFY;
                end
              end
            end
          end

          FSM_VERIFY: begin
            next_crc_ok      = (rx_crc == crc_reg);
            next_frame_valid = 1'b1;
            next_state       = FSM_DONE;
            next_drop_hold   = 4'd0;
          end

          default: ;
        endcase
      end
    end
  end

  always @(posedge clk) begin
`ifdef MUTANT_RESET_LOSES
    if (valid) begin
      fsm_state      <= next_state;
      phase_cnt      <= next_phase_cnt;
      preamble_syms  <= next_preamble_syms;
      sync_timeout   <= next_sync_timeout;
      bit_cnt        <= next_bit_cnt;
      locked_mod     <= next_locked_mod;
      mod_votes_1    <= next_mod_votes_1;
      mod_votes_2    <= next_mod_votes_2;
      mod_votes_3    <= next_mod_votes_3;
      mod_votes_4    <= next_mod_votes_4;
      mod_votes_5    <= next_mod_votes_5;
      shift_reg      <= next_shift_reg;
      crc_reg        <= next_crc_reg;
      rx_device      <= next_rx_device;
      rx_button      <= next_rx_button;
      rx_crc         <= next_rx_crc;
      crc_ok         <= next_crc_ok;
      frame_valid    <= next_frame_valid;
      ood_streak     <= next_ood_streak;
      ood_alert      <= next_ood_alert;
      drop_hold      <= next_drop_hold;
      prev_b1        <= next_prev_b1;
      prev_b0        <= next_prev_b0;
      nudge_cooldown <= next_nudge_cooldown;
      pll_err        <= next_pll_err;
    end else if (rst) begin
      fsm_state      <= FSM_IDLE;
      phase_cnt      <= 4'd0;
      preamble_syms  <= 4'd0;
      sync_timeout   <= 8'd0;
      bit_cnt        <= 5'd0;
      locked_mod     <= MOD_IDLE;
      mod_votes_1    <= 4'd0;
      mod_votes_2    <= 4'd0;
      mod_votes_3    <= 4'd0;
      mod_votes_4    <= 4'd0;
      mod_votes_5    <= 4'd0;
      shift_reg      <= 8'd0;
      crc_reg        <= 8'd0;
      rx_device      <= 8'd0;
      rx_button      <= 8'd0;
      rx_crc         <= 8'd0;
      crc_ok         <= 1'b0;
      frame_valid    <= 1'b0;
      ood_streak     <= 4'd0;
      ood_alert      <= 1'b0;
      drop_hold      <= 4'd0;
      prev_b1        <= 1'b0;
      prev_b0        <= 1'b0;
      nudge_cooldown <= 4'd0;
      pll_err        <= 3'sd0;
    end else begin
      frame_valid <= 1'b0;
    end
`else
    if (rst) begin
      fsm_state      <= FSM_IDLE;
      phase_cnt      <= 4'd0;
      preamble_syms  <= 4'd0;
      sync_timeout   <= 8'd0;
      bit_cnt        <= 5'd0;
      locked_mod     <= MOD_IDLE;
      mod_votes_1    <= 4'd0;
      mod_votes_2    <= 4'd0;
      mod_votes_3    <= 4'd0;
      mod_votes_4    <= 4'd0;
      mod_votes_5    <= 4'd0;
      shift_reg      <= 8'd0;
      crc_reg        <= 8'd0;
      rx_device      <= 8'd0;
      rx_button      <= 8'd0;
      rx_crc         <= 8'd0;
      crc_ok         <= 1'b0;
      frame_valid    <= 1'b0;
      ood_streak     <= 4'd0;
      ood_alert      <= 1'b0;
      drop_hold      <= 4'd0;
      prev_b1        <= 1'b0;
      prev_b0        <= 1'b0;
      nudge_cooldown <= 4'd0;
      pll_err        <= 3'sd0;
    end else if (valid) begin
      fsm_state      <= next_state;
      phase_cnt      <= next_phase_cnt;
      preamble_syms  <= next_preamble_syms;
      sync_timeout   <= next_sync_timeout;
      bit_cnt        <= next_bit_cnt;
      locked_mod     <= next_locked_mod;
      mod_votes_1    <= next_mod_votes_1;
      mod_votes_2    <= next_mod_votes_2;
      mod_votes_3    <= next_mod_votes_3;
      mod_votes_4    <= next_mod_votes_4;
      mod_votes_5    <= next_mod_votes_5;
      shift_reg      <= next_shift_reg;
      crc_reg        <= next_crc_reg;
      rx_device      <= next_rx_device;
      rx_button      <= next_rx_button;
      rx_crc         <= next_rx_crc;
      crc_ok         <= next_crc_ok;
      frame_valid    <= next_frame_valid;
      ood_streak     <= next_ood_streak;
      ood_alert      <= next_ood_alert;
      drop_hold      <= next_drop_hold;
      prev_b1        <= next_prev_b1;
      prev_b0        <= next_prev_b0;
      nudge_cooldown <= next_nudge_cooldown;
      pll_err        <= next_pll_err;
    end else begin
      frame_valid <= 1'b0;
    end
`endif
  end
endmodule
