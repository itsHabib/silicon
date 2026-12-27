`timescale 1ns/1ps
// Zero-Multiplier 62.5 kHz IR Capture, Shift-Add Drift Normalizer, Multi-Protocol Frame FSM
// & 68-Slot Instant Hardware Cloner (rtl_m3/ir_tick_capture.sv).
// Bit-exact hardware implementation of ir.dsp_ir_ref.IrClonerState (`0` `*`, `0` `/`, `0` latches).

module ir_tick_capture #(
  parameter int CLONE_SLOTS = 68
) (
  input  wire               clk,
  input  wire               rst,
  input  wire               valid,
  input  wire               ir_rx_n,
  input  wire               clone_arm,
  input  wire               clone_fire,
  input  wire        [2:0]  proto_vote,
  input  wire               bit_vote,
  input  wire               space_2t_vote,
  input  wire               is_leader_vote,
  input  wire               ood_vote,
  output wire               maj_rx_n,
  output wire               capturing,
  output reg                pair_strobe,
  output reg         [6:0]  pair_idx,
  output wire               is_first_pair,
  output reg         [10:0] mark_ticks,
  output reg         [10:0] space_ticks,
  output reg         [10:0] leader_mark,
  output reg         [10:0] leader_space,
  output wire signed [13:0] f0_mark,
  output wire signed [13:0] f1_space,
  output wire signed [13:0] f2_pair_sum,
  output wire signed [13:0] f3_mark_minus_space,
  output wire signed [13:0] f4_leader_mark,
  output wire signed [13:0] f5_leader_space,
  output wire signed [13:0] f6_norm_pd_margin,
  output wire signed [13:0] f7_norm_pw_margin,
  output reg         [2:0]  locked_proto,
  output reg         [2:0]  rx_proto,
  output reg         [7:0]  rx_addr,
  output reg         [7:0]  rx_cmd,
  output reg         [3:0]  rx_button,
  output reg         [31:0] rx_bits,
  output reg         [5:0]  rx_bit_count,
  output reg                integrity_ok,
  output reg                frame_valid,
  output reg                ood_alert,
  output reg         [6:0]  clone_len,
  output reg                clone_ready,
  output reg                clone_active,
  output wire               clone_tx_env,
  output wire               clone_tx_carrier,
  output wire               clone_ir_led_n,
  output reg                clone_done
);
  localparam [1:0] CAP_IDLE     = 2'd0;
  localparam [1:0] CAP_MARK     = 2'd1;
  localparam [1:0] CAP_SPACE    = 2'd2;
  localparam [1:0] CAP_OVERFLOW = 2'd3;

  localparam [2:0] IR_PROTO_NONE        = 3'd0;
  localparam [2:0] IR_PROTO_NEC         = 3'd1;
  localparam [2:0] IR_PROTO_SAMSUNG32   = 3'd2;
  localparam [2:0] IR_PROTO_SONY_SIRC12 = 3'd3;
  localparam [2:0] IR_PROTO_RC5         = 3'd4;
  localparam [2:0] IR_PROTO_RAW_CLONE   = 3'd5;

  localparam [10:0] SAT_TICKS     = 11'd1200;
  localparam [10:0] TIMEOUT_TICKS = 11'd450;
  localparam [6:0]  MAX_SLOT_IDX  = CLONE_SLOTS - 1;

  // 3-Tap Majority Glitch Filter registers (active-low idle = 1'b1)
  reg rx_tap0;
  reg rx_tap1;
  reg rx_tap2;

`ifdef MUTANT_IR_NO_GLITCH_FILTER
  assign maj_rx_n = rx_tap0;
`else
  assign maj_rx_n = (rx_tap0 & rx_tap1) | (rx_tap1 & rx_tap2) | (rx_tap0 & rx_tap2);
`endif

  // Mark/space run-length capture state
  reg [1:0]  cap_state;
  reg [10:0] cur_mark;
  reg [10:0] cur_space;
  reg [6:0]  pair_count;
  reg        pair_last;

  // Multi-protocol frame decoder registers
  reg [31:0] shift_bits;
  reg [5:0]  bit_cnt;
  reg        rc5_half_phase;
  reg        rc5_prev_half;
  reg        rc5_manch_err;
  reg        ood_seen;

  // Hardware Instant-Clone 68-slot ring buffer & carrier replay state
  reg        clone_recording;
  reg [10:0] clone_mark_mem  [0:CLONE_SLOTS-1];
  reg [10:0] clone_space_mem [0:CLONE_SLOTS-1];
  reg        rep_phase;
  reg [6:0]  rep_idx;
  reg [10:0] rep_rem;
  reg        carrier_tog;

  integer k_init;
  initial begin
    rx_tap0         = 1'b1;
    rx_tap1         = 1'b1;
    rx_tap2         = 1'b1;
    cap_state       = CAP_IDLE;
    cur_mark        = 11'd0;
    cur_space       = 11'd0;
    pair_count      = 7'd0;
    pair_strobe     = 1'b0;
    pair_last       = 1'b0;
    pair_idx        = 7'd0;
    mark_ticks      = 11'd0;
    space_ticks     = 11'd0;
    leader_mark     = 11'd0;
    leader_space    = 11'd0;
    locked_proto    = IR_PROTO_NONE;
    shift_bits      = 32'd0;
    bit_cnt         = 6'd0;
    rc5_half_phase  = 1'b0;
    rc5_prev_half   = 1'b0;
    rc5_manch_err   = 1'b0;
    ood_seen        = 1'b0;
    rx_proto        = IR_PROTO_NONE;
    rx_addr         = 8'd0;
    rx_cmd          = 8'd0;
    rx_button       = 4'd0;
    rx_bits         = 32'd0;
    rx_bit_count    = 6'd0;
    integrity_ok    = 1'b0;
    frame_valid     = 1'b0;
    ood_alert       = 1'b0;
    clone_recording = 1'b0;
    clone_len       = 7'd0;
    clone_ready     = 1'b0;
    clone_active    = 1'b0;
    rep_phase       = 1'b0;
    rep_idx         = 7'd0;
    rep_rem         = 11'd0;
    carrier_tog     = 1'b0;
    clone_done      = 1'b0;
    for (k_init = 0; k_init < CLONE_SLOTS; k_init = k_init + 1) begin
      clone_mark_mem[k_init]  = 11'd0;
      clone_space_mem[k_init] = 11'd0;
    end
  end

  assign capturing     = (cap_state != CAP_IDLE);
  assign is_first_pair = (pair_idx == 7'd0);

  // --- Multiplierless Shift-Add Drift- & Sunlight-Normalized Features (0 `*`, 0 `/`) ---
  wire [11:0] leader_sum    = {1'b0, leader_mark} + {1'b0, leader_space};
  wire [11:0] pair_sum      = {1'b0, mark_ticks}  + {1'b0, space_ticks};
  wire [11:0] mark_plus_ls  = {1'b0, mark_ticks}  + {1'b0, leader_space};
  wire [11:0] space_plus_lm = {1'b0, space_ticks} + {1'b0, leader_mark};

  wire [2:0] regime =
      (locked_proto != IR_PROTO_NONE) ? locked_proto :
      (leader_sum >= 12'd677)         ? IR_PROTO_NEC :
      (leader_sum >= 12'd446)         ? IR_PROTO_SAMSUNG32 :
      (leader_sum >= 12'd144)         ? IR_PROTO_SONY_SIRC12 :
                                        IR_PROTO_RC5;

  wire [12:0] nec_pd_ref  = {4'b0, leader_sum[11:3]};
  wire [12:0] sam_pd_ref  = {4'b0, leader_sum[11:3]} + {5'b0, leader_sum[11:4]};
  wire [12:0] sirc_pd_ref = {2'b0, leader_sum[11:1]};
  wire [12:0] rc5_sp_ref  = {1'b0, leader_sum} + {3'b0, leader_sum[11:2]};

  wire [12:0] nec_pw_ref  = {2'b0, leader_sum[11:1]} - {4'b0, leader_sum[11:3]};
  wire [12:0] sam_pw_ref  = {2'b0, leader_sum[11:1]} + {5'b0, leader_sum[11:4]};
  wire [12:0] sirc_pw_ref = {2'b0, leader_sum[11:1]};
  wire [12:0] rc5_pw_ref  = {1'b0, leader_sum} + {3'b0, leader_sum[11:2]};

  assign f0_mark             = $signed({3'b0, mark_ticks});
  assign f1_space            = $signed({3'b0, space_ticks});
  assign f2_pair_sum         = $signed({2'b0, pair_sum});
  assign f3_mark_minus_space = $signed({3'b0, mark_ticks}) - $signed({3'b0, space_ticks});
  assign f4_leader_mark      = $signed({3'b0, leader_mark});
  assign f5_leader_space     = $signed({3'b0, leader_space});

  assign f6_norm_pd_margin =
      (regime == IR_PROTO_NEC)       ? ($signed({2'b0, pair_sum})      - $signed({1'b0, nec_pd_ref})) :
      (regime == IR_PROTO_SAMSUNG32) ? ($signed({2'b0, pair_sum})      - $signed({1'b0, sam_pd_ref})) :
      (regime == IR_PROTO_RC5)       ? ($signed({2'b0, space_plus_lm}) - $signed({1'b0, rc5_sp_ref})) :
                                       ($signed({2'b0, pair_sum})      - $signed({1'b0, sirc_pd_ref}));

  assign f7_norm_pw_margin =
      (regime == IR_PROTO_NEC)         ? ($signed({2'b0, mark_plus_ls}) - $signed({1'b0, nec_pw_ref})) :
      (regime == IR_PROTO_SAMSUNG32)   ? ($signed({2'b0, mark_plus_ls}) - $signed({1'b0, sam_pw_ref})) :
      (regime == IR_PROTO_SONY_SIRC12) ? ($signed({2'b0, mark_plus_ls}) - $signed({1'b0, sirc_pw_ref})) :
                                         ($signed({2'b0, mark_plus_ls}) - $signed({1'b0, rc5_pw_ref}));

  // Single shared read port into clone_mark_mem eliminates duplicate 68:1 muxes
  wire [6:0]  clone_mark_raddr = (!clone_active) ? 7'd0 : (rep_idx + 7'd1);
  wire [10:0] clone_mark_rdata = (clone_mark_raddr < CLONE_SLOTS[6:0])
      ? clone_mark_mem[clone_mark_raddr]
      : 11'd0;
  wire [10:0] clone_space_rdata = (rep_idx < CLONE_SLOTS[6:0])
      ? clone_space_mem[rep_idx]
      : 11'd0;

  // --- Hardware Replay Carrier Outputs ---
  assign clone_tx_env     = clone_active & (~rep_phase);
  assign clone_tx_carrier = clone_tx_env & carrier_tog;
  assign clone_ir_led_n   = ~clone_tx_carrier;

  // --- Canonical 8-Button Living-Room Hardware Lookup Table ---
  function automatic [3:0] decode_universal_button(
    input [2:0] p,
    input [7:0] a,
    input [7:0] c
  );
    begin
      case ({p, a, c})
        // Samsung Smart TV (IR_PROTO_SAMSUNG32 = 2, addr = 0x07)
        {3'd2, 8'h07, 8'h07}: decode_universal_button = 4'd1; // VOL_UP
        {3'd2, 8'h07, 8'h0B}: decode_universal_button = 4'd2; // VOL_DOWN
        {3'd2, 8'h07, 8'h0F}: decode_universal_button = 4'd3; // MUTE
        {3'd2, 8'h07, 8'h02}: decode_universal_button = 4'd4; // POWER
        {3'd2, 8'h07, 8'h01}: decode_universal_button = 4'd5; // INPUT
        {3'd2, 8'h07, 8'h12}: decode_universal_button = 4'd6; // CH_UP
        {3'd2, 8'h07, 8'h10}: decode_universal_button = 4'd7; // CH_DOWN
        {3'd2, 8'h07, 8'h47}: decode_universal_button = 4'd8; // PLAY_PAUSE

        // Sony Bravia TV (IR_PROTO_SONY_SIRC12 = 3, addr = 0x01)
        {3'd3, 8'h01, 8'h12}: decode_universal_button = 4'd1; // VOL_UP
        {3'd3, 8'h01, 8'h13}: decode_universal_button = 4'd2; // VOL_DOWN
        {3'd3, 8'h01, 8'h14}: decode_universal_button = 4'd3; // MUTE
        {3'd3, 8'h01, 8'h15}: decode_universal_button = 4'd4; // POWER
        {3'd3, 8'h01, 8'h25}: decode_universal_button = 4'd5; // INPUT
        {3'd3, 8'h01, 8'h10}: decode_universal_button = 4'd6; // CH_UP
        {3'd3, 8'h01, 8'h11}: decode_universal_button = 4'd7; // CH_DOWN
        {3'd3, 8'h01, 8'h32}: decode_universal_button = 4'd8; // PLAY_PAUSE

        // Philips / Marantz Hi-Fi Preamp (IR_PROTO_RC5 = 4, addr = 0x10)
        {3'd4, 8'h10, 8'h10}: decode_universal_button = 4'd1; // VOL_UP
        {3'd4, 8'h10, 8'h11}: decode_universal_button = 4'd2; // VOL_DOWN
        {3'd4, 8'h10, 8'h0D}: decode_universal_button = 4'd3; // MUTE
        {3'd4, 8'h10, 8'h0C}: decode_universal_button = 4'd4; // POWER
        {3'd4, 8'h10, 8'h38}: decode_universal_button = 4'd5; // INPUT
        {3'd4, 8'h10, 8'h20}: decode_universal_button = 4'd6; // CH_UP
        {3'd4, 8'h10, 8'h21}: decode_universal_button = 4'd7; // CH_DOWN
        {3'd4, 8'h10, 8'h35}: decode_universal_button = 4'd8; // PLAY_PAUSE

        // 17-Key NEC IR Remote (IR_PROTO_NEC = 1, addr = 0x00)
        {3'd1, 8'h00, 8'h46}: decode_universal_button = 4'd1; // VOL_UP
        {3'd1, 8'h00, 8'h15}: decode_universal_button = 4'd2; // VOL_DOWN
        {3'd1, 8'h00, 8'h47}: decode_universal_button = 4'd3; // MUTE
        {3'd1, 8'h00, 8'h45}: decode_universal_button = 4'd4; // POWER
        {3'd1, 8'h00, 8'h44}: decode_universal_button = 4'd5; // INPUT
        {3'd1, 8'h00, 8'h43}: decode_universal_button = 4'd6; // CH_UP
        {3'd1, 8'h00, 8'h07}: decode_universal_button = 4'd7; // CH_DOWN
        {3'd1, 8'h00, 8'h40}: decode_universal_button = 4'd8; // PLAY_PAUSE

        default:              decode_universal_button = 4'd0;
      endcase
    end
  endfunction

  // --- Loop-Free 4-Step Combinational RC-5 Half-Bit Feeder `{ph, prev_h, merr, bcnt[5:0], bits[31:0]}` ---
  function automatic [40:0] rc5_step_half(
    input [40:0] st,
    input        h_val,
    input        en
  );
    reg        ph_in, prev_in, merr_in;
    reg [5:0]  cnt_in;
    reg [31:0] bits_in;
    begin
      ph_in   = st[40];
      prev_in = st[39];
      merr_in = st[38];
      cnt_in  = st[37:32];
      bits_in = st[31:0];
      if (!en) begin
        rc5_step_half = st;
      end else if (!ph_in) begin
        rc5_step_half = {1'b1, h_val, merr_in, cnt_in, bits_in};
      end else if (prev_in == h_val) begin
        rc5_step_half = {1'b0, prev_in, 1'b1, cnt_in, bits_in};
      end else if (cnt_in < 6'd32) begin
        rc5_step_half = {1'b0, prev_in, merr_in, cnt_in + 6'd1, {bits_in[30:0], h_val}};
      end else begin
        rc5_step_half = {1'b0, prev_in, merr_in, cnt_in, bits_in};
      end
    end
  endfunction

  wire [40:0] rc5_seed = (pair_idx == 7'd0)
      ? {1'b1, 1'b0, 1'b0, 6'd0, 32'd0}
      : {rc5_half_phase, rc5_prev_half, rc5_manch_err, bit_cnt, shift_bits};
  wire [40:0] rc5_s1   = rc5_step_half(rc5_seed, 1'b1, 1'b1);
  wire [40:0] rc5_s2   = rc5_step_half(rc5_s1,   1'b1, bit_vote);
  wire        rc5_en3  = (~pair_last) | rc5_s2[40];
  wire        rc5_en4  = (~pair_last) & space_2t_vote;
  wire [40:0] rc5_s3   = rc5_step_half(rc5_s2,   1'b0, rc5_en3);
  wire [40:0] rc5_s4   = rc5_step_half(rc5_s3,   1'b0, rc5_en4);

  // --- Combinational Next-State Block Mirroring IrClonerState.step() ---
  reg [1:0]  next_cap_state;
  reg [10:0] next_cur_mark;
  reg [10:0] next_cur_space;
  reg [6:0]  next_pair_count;

  reg        next_pair_strobe;
  reg        next_pair_last;
  reg [6:0]  next_pair_idx;
  reg [10:0] next_mark_ticks;
  reg [10:0] next_space_ticks;
  reg [10:0] next_leader_mark;
  reg [10:0] next_leader_space;

  reg [2:0]  next_locked_proto;
  reg [31:0] next_shift_bits;
  reg [5:0]  next_bit_cnt;
  reg        next_rc5_ph;
  reg        next_rc5_prev;
  reg        next_rc5_merr;
  reg        next_ood_seen;

  reg [2:0]  next_rx_proto;
  reg [7:0]  next_rx_addr;
  reg [7:0]  next_rx_cmd;
  reg [3:0]  next_rx_button;
  reg [31:0] next_rx_bits;
  reg [5:0]  next_rx_bit_count;
  reg        next_integrity_ok;
  reg        next_frame_valid;
  reg        next_ood_alert;

  reg        next_clone_recording;
  reg [6:0]  next_clone_len;
  reg        next_clone_ready;
  reg        clone_we;
  reg [6:0]  clone_waddr;
  reg [10:0] clone_wmark;
  reg [10:0] clone_wspace;

  reg        next_clone_active;
  reg        next_rep_phase;
  reg [6:0]  next_rep_idx;
  reg [10:0] next_rep_rem;
  reg        next_carrier_tog;
  reg        next_clone_done;

  reg [2:0]  fin_proto;
  reg [31:0] fin_bits;
  reg [5:0]  fin_cnt;
  reg        fin_ood;
  reg        nec_chk_ok;
  reg        sam_chk_ok;
  reg        fin_ok;
  reg [7:0]  fin_addr;
  reg [7:0]  fin_cmd;
  reg [6:0]  last_rep_idx;

  always @* begin
    next_cap_state       = cap_state;
    next_cur_mark        = cur_mark;
    next_cur_space       = cur_space;
    next_pair_count      = pair_count;

    next_pair_strobe     = 1'b0;
    next_pair_last       = pair_last;
    next_pair_idx        = pair_idx;
    next_mark_ticks      = mark_ticks;
    next_space_ticks     = space_ticks;
    next_leader_mark     = leader_mark;
    next_leader_space    = leader_space;

    next_locked_proto    = locked_proto;
    next_shift_bits      = shift_bits;
    next_bit_cnt         = bit_cnt;
    next_rc5_ph          = rc5_half_phase;
    next_rc5_prev        = rc5_prev_half;
    next_rc5_merr        = rc5_manch_err;
    next_ood_seen        = ood_seen;

    next_rx_proto        = rx_proto;
    next_rx_addr         = rx_addr;
    next_rx_cmd          = rx_cmd;
    next_rx_button       = rx_button;
    next_rx_bits         = rx_bits;
    next_rx_bit_count    = rx_bit_count;
    next_integrity_ok    = integrity_ok;
    next_frame_valid     = 1'b0;
    next_ood_alert       = ood_alert;

    next_clone_recording = clone_recording;
    next_clone_len       = clone_len;
    next_clone_ready     = clone_ready;
    clone_we             = 1'b0;
    clone_waddr          = 7'd0;
    clone_wmark          = 11'd0;
    clone_wspace         = 11'd0;

    next_clone_active    = clone_active;
    next_rep_phase       = rep_phase;
    next_rep_idx         = rep_idx;
    next_rep_rem         = rep_rem;
    next_carrier_tog     = carrier_tog;
    next_clone_done      = 1'b0;

    fin_proto            = IR_PROTO_NONE;
    fin_bits             = 32'd0;
    fin_cnt              = 6'd0;
    fin_ood              = 1'b0;
    nec_chk_ok           = 1'b0;
    sam_chk_ok           = 1'b0;
    fin_ok               = 1'b0;
    fin_addr             = 8'd0;
    fin_cmd              = 8'd0;
    last_rep_idx         = 7'd0;

    // --- Stage 1: Frame Decoder FSM consumes registered `pair_strobe` ---
    if (pair_strobe) begin
      if (pair_idx == 7'd0) begin
        next_locked_proto = proto_vote;
        next_shift_bits   = 32'd0;
        next_bit_cnt      = 6'd0;
        next_ood_seen     = (~is_leader_vote) | ood_vote;
        next_ood_alert    = ood_vote;
        if (proto_vote == IR_PROTO_RC5) begin
          next_rc5_ph     = rc5_s4[40];
          next_rc5_prev   = rc5_s4[39];
          next_rc5_merr   = rc5_s4[38];
          next_bit_cnt    = rc5_s4[37:32];
          next_shift_bits = rc5_s4[31:0];
        end else begin
          next_rc5_ph     = 1'b0;
          next_rc5_prev   = 1'b0;
          next_rc5_merr   = 1'b0;
        end
      end else begin
        if ((~pair_last) && ood_vote) begin
          next_ood_seen  = 1'b1;
          next_ood_alert = 1'b1;
        end else if (pair_last && (locked_proto != IR_PROTO_RAW_CLONE) && ood_vote) begin
          next_ood_seen  = 1'b1;
          next_ood_alert = 1'b1;
        end

        if ((locked_proto == IR_PROTO_NEC) || (locked_proto == IR_PROTO_SAMSUNG32)) begin
          if ((~pair_last) && (bit_cnt < 6'd32)) begin
            next_shift_bits = {bit_vote, shift_bits[31:1]};
            next_bit_cnt    = bit_cnt + 6'd1;
          end
        end else if (locked_proto == IR_PROTO_SONY_SIRC12) begin
          if (bit_cnt < 6'd12) begin
            next_shift_bits = {20'd0, bit_vote, shift_bits[11:1]};
            next_bit_cnt    = bit_cnt + 6'd1;
          end
        end else if (locked_proto == IR_PROTO_RC5) begin
          next_rc5_ph     = rc5_s4[40];
          next_rc5_prev   = rc5_s4[39];
          next_rc5_merr   = rc5_s4[38];
          next_bit_cnt    = rc5_s4[37:32];
          next_shift_bits = rc5_s4[31:0];
        end
      end

      if (pair_last) begin
        fin_proto = next_locked_proto;
        fin_bits  = next_shift_bits;
        fin_cnt   = next_bit_cnt;
        fin_ood   = next_ood_seen;

`ifdef MUTANT_IR_BAD_CHECKSUM
        nec_chk_ok = 1'b1;
        sam_chk_ok = 1'b1;
`else
        nec_chk_ok = ((fin_bits[7:0] ^ fin_bits[15:8]) == 8'hFF) &&
                     ((fin_bits[23:16] ^ fin_bits[31:24]) == 8'hFF);
        sam_chk_ok = (fin_bits[7:0] == fin_bits[15:8]) &&
                     ((fin_bits[23:16] ^ fin_bits[31:24]) == 8'hFF);
`endif

        if (fin_proto == IR_PROTO_NEC) begin
          fin_ok   = (fin_cnt == 6'd32) && (~fin_ood) && nec_chk_ok;
          fin_addr = fin_bits[7:0];
          fin_cmd  = fin_bits[23:16];
        end else if (fin_proto == IR_PROTO_SAMSUNG32) begin
          fin_ok   = (fin_cnt == 6'd32) && (~fin_ood) && sam_chk_ok;
          fin_addr = fin_bits[7:0];
          fin_cmd  = fin_bits[23:16];
        end else if (fin_proto == IR_PROTO_SONY_SIRC12) begin
          fin_ok   = (fin_cnt == 6'd12) && (~fin_ood);
          fin_cmd  = {1'b0, fin_bits[6:0]};
          fin_addr = {3'b0, fin_bits[11:7]};
        end else if (fin_proto == IR_PROTO_RC5) begin
          fin_ok   = (fin_cnt == 6'd14) && (~fin_ood) && (~next_rc5_merr) &&
                     (~next_rc5_ph) && (fin_bits[13:12] == 2'b11);
          fin_addr = {3'b0, fin_bits[10:6]};
          fin_cmd  = {2'b0, fin_bits[5:0]};
        end else begin
          fin_ok   = 1'b0;
          fin_addr = 8'd0;
          fin_cmd  = 8'd0;
        end

        next_rx_proto     = fin_proto;
        next_rx_addr      = fin_addr;
        next_rx_cmd       = fin_cmd;
        next_rx_bits      = fin_bits;
        next_rx_bit_count = fin_cnt;
        next_integrity_ok = fin_ok;
        next_rx_button    = fin_ok ? decode_universal_button(fin_proto, fin_addr, fin_cmd) : 4'd0;
        next_frame_valid  = fin_ok;
        if (fin_proto == IR_PROTO_RAW_CLONE) begin
          next_ood_alert = 1'b1;
        end
      end
    end

    // --- Stage 2: Mark/Space Pair Run-Length Capture ---
    case (cap_state)
      CAP_IDLE: begin
        if (maj_rx_n == 1'b0) begin
          next_cap_state    = CAP_MARK;
          next_cur_mark     = 11'd1;
          next_cur_space    = 11'd0;
          next_pair_count   = 7'd0;
          next_locked_proto = IR_PROTO_NONE;
          next_ood_alert    = 1'b0;
          if (clone_arm && (~clone_active) && ~(clone_fire && clone_ready && (clone_len > 7'd0))) begin
            next_clone_recording = 1'b1;
            next_clone_ready     = 1'b0;
            next_clone_len       = 7'd0;
          end else begin
            next_clone_recording = 1'b0;
          end
        end
      end

      CAP_MARK: begin
        if (maj_rx_n == 1'b0) begin
          next_cur_mark = (cur_mark < SAT_TICKS) ? (cur_mark + 11'd1) : SAT_TICKS;
        end else begin
          next_cap_state = CAP_SPACE;
          next_cur_space = 11'd1;
        end
      end

      CAP_SPACE: begin
        if (maj_rx_n == 1'b1) begin
          if ((cur_space + 11'd1) >= TIMEOUT_TICKS) begin
            next_pair_strobe = 1'b1;
            next_pair_last   = 1'b1;
            next_pair_idx    = pair_count;
            next_mark_ticks  = cur_mark;
            next_space_ticks = TIMEOUT_TICKS;
            if (pair_count == 7'd0) begin
              next_leader_mark  = cur_mark;
              next_leader_space = TIMEOUT_TICKS;
            end
            if (clone_recording && (pair_count < CLONE_SLOTS[6:0])) begin
              clone_we        = 1'b1;
              clone_waddr     = pair_count;
              clone_wmark     = cur_mark;
              clone_wspace    = TIMEOUT_TICKS;
              next_clone_len  = pair_count + 7'd1;
            end
            if (clone_recording) begin
              next_clone_ready     = 1'b1;
              next_clone_recording = 1'b0;
            end
            next_cap_state = CAP_IDLE;
            next_cur_mark  = 11'd0;
            next_cur_space = 11'd0;
          end else begin
            next_cur_space = cur_space + 11'd1;
          end
        end else begin
          next_pair_strobe = 1'b1;
          next_pair_last   = (pair_count >= MAX_SLOT_IDX);
          next_pair_idx    = pair_count;
          next_mark_ticks  = cur_mark;
          next_space_ticks = cur_space;
          if (pair_count == 7'd0) begin
            next_leader_mark  = cur_mark;
            next_leader_space = cur_space;
          end
          if (clone_recording && (pair_count < CLONE_SLOTS[6:0])) begin
            clone_we       = 1'b1;
            clone_waddr    = pair_count;
            clone_wmark    = cur_mark;
            clone_wspace   = cur_space;
            next_clone_len = pair_count + 7'd1;
          end
          if (pair_count >= MAX_SLOT_IDX) begin
            if (clone_recording) begin
              next_clone_ready     = 1'b1;
              next_clone_recording = 1'b0;
            end
            // Drain remaining trailing marks/spaces until framing timeout without overwriting 68 captured slots
            next_cap_state = CAP_OVERFLOW;
            next_cur_mark  = 11'd0;
            next_cur_space = 11'd0;
          end else begin
            next_cap_state  = CAP_MARK;
            next_cur_mark   = 11'd1;
            next_cur_space  = 11'd0;
            next_pair_count = pair_count + 7'd1;
          end
        end
      end

      CAP_OVERFLOW: begin
        if (maj_rx_n == 1'b1) begin
          if ((cur_space + 11'd1) >= TIMEOUT_TICKS) begin
            next_cap_state = CAP_IDLE;
            next_cur_mark  = 11'd0;
            next_cur_space = 11'd0;
          end else begin
            next_cur_space = cur_space + 11'd1;
          end
        end else begin
          next_cur_space = 11'd0;
        end
      end

      default: begin
        next_cap_state = CAP_IDLE;
        next_cur_mark  = 11'd0;
        next_cur_space = 11'd0;
      end
    endcase

    // --- Stage 3: Hardware Instant-Clone Replay State Machine ---
    if (!clone_active) begin
      if (clone_fire && clone_ready && (clone_len > 7'd0)) begin
        next_clone_active = 1'b1;
        next_rep_phase    = 1'b0;
        next_rep_idx      = 7'd0;
        next_rep_rem      = clone_mark_rdata;
        next_carrier_tog  = 1'b1;
      end
    end else begin
      if (!rep_phase) begin
        if (rep_rem > 11'd1) begin
          next_rep_rem     = rep_rem - 11'd1;
          next_carrier_tog = ~carrier_tog;
        end else begin
          next_rep_phase   = 1'b1;
          next_rep_rem     = clone_space_rdata;
          next_carrier_tog = 1'b0;
        end
      end else begin
        if (rep_rem > 11'd1) begin
          next_rep_rem = rep_rem - 11'd1;
        end else begin
`ifdef MUTANT_IR_CLONE_DROP_LAST
          if (({1'b0, rep_idx} + ((clone_len > 7'd1) ? 8'd2 : 8'd1)) < {1'b0, clone_len}) begin
`else
          if (({1'b0, rep_idx} + 8'd1) < {1'b0, clone_len}) begin
`endif
            next_rep_idx     = rep_idx + 7'd1;
            next_rep_phase   = 1'b0;
            next_rep_rem     = clone_mark_rdata;
            next_carrier_tog = 1'b1;
          end else begin
            next_clone_active = 1'b0;
            next_rep_phase    = 1'b0;
            next_rep_idx      = 7'd0;
            next_rep_rem      = 11'd0;
            next_carrier_tog  = 1'b0;
            next_clone_done   = 1'b1;
          end
        end
      end
    end
  end

  always @(posedge clk) begin
    if (rst) begin
      rx_tap0         <= 1'b1;
      rx_tap1         <= 1'b1;
      rx_tap2         <= 1'b1;
      cap_state       <= CAP_IDLE;
      cur_mark        <= 11'd0;
      cur_space       <= 11'd0;
      pair_count      <= 7'd0;
      pair_strobe     <= 1'b0;
      pair_last       <= 1'b0;
      pair_idx        <= 7'd0;
      mark_ticks      <= 11'd0;
      space_ticks     <= 11'd0;
      leader_mark     <= 11'd0;
      leader_space    <= 11'd0;
      locked_proto    <= IR_PROTO_NONE;
      shift_bits      <= 32'd0;
      bit_cnt         <= 6'd0;
      rc5_half_phase  <= 1'b0;
      rc5_prev_half   <= 1'b0;
      rc5_manch_err   <= 1'b0;
      ood_seen        <= 1'b0;
      rx_proto        <= IR_PROTO_NONE;
      rx_addr         <= 8'd0;
      rx_cmd          <= 8'd0;
      rx_button       <= 4'd0;
      rx_bits         <= 32'd0;
      rx_bit_count    <= 6'd0;
      integrity_ok    <= 1'b0;
      frame_valid     <= 1'b0;
      ood_alert       <= 1'b0;
      clone_recording <= 1'b0;
      clone_len       <= 7'd0;
      clone_ready     <= 1'b0;
      clone_active    <= 1'b0;
      rep_phase       <= 1'b0;
      rep_idx         <= 7'd0;
      rep_rem         <= 11'd0;
      carrier_tog     <= 1'b0;
      clone_done      <= 1'b0;
    end else if (valid) begin
      rx_tap0         <= ir_rx_n;
      rx_tap1         <= rx_tap0;
      rx_tap2         <= rx_tap1;

      cap_state       <= next_cap_state;
      cur_mark        <= next_cur_mark;
      cur_space       <= next_cur_space;
      pair_count      <= next_pair_count;

      pair_strobe     <= next_pair_strobe;
      pair_last       <= next_pair_last;
      pair_idx        <= next_pair_idx;
      mark_ticks      <= next_mark_ticks;
      space_ticks     <= next_space_ticks;
      leader_mark     <= next_leader_mark;
      leader_space    <= next_leader_space;

      locked_proto    <= next_locked_proto;
      shift_bits      <= next_shift_bits;
      bit_cnt         <= next_bit_cnt;
      rc5_half_phase  <= next_rc5_ph;
      rc5_prev_half   <= next_rc5_prev;
      rc5_manch_err   <= next_rc5_merr;
      ood_seen        <= next_ood_seen;

      rx_proto        <= next_rx_proto;
      rx_addr         <= next_rx_addr;
      rx_cmd          <= next_rx_cmd;
      rx_button       <= next_rx_button;
      rx_bits         <= next_rx_bits;
      rx_bit_count    <= next_rx_bit_count;
      integrity_ok    <= next_integrity_ok;
      frame_valid     <= next_frame_valid;
      ood_alert       <= next_ood_alert;

      clone_recording <= next_clone_recording;
      clone_len       <= next_clone_len;
      clone_ready     <= next_clone_ready;

      clone_active    <= next_clone_active;
      rep_phase       <= next_rep_phase;
      rep_idx         <= next_rep_idx;
      rep_rem         <= next_rep_rem;
      carrier_tog     <= next_carrier_tog;
      clone_done      <= next_clone_done;
    end
  end

  // Per-slot synchronous reset & write-enable avoids multi-write-port shadow DFF duplication
  genvar g_slot;
  generate
    for (g_slot = 0; g_slot < CLONE_SLOTS; g_slot = g_slot + 1) begin : gen_clone_mem
      always @(posedge clk) begin
        if (rst) begin
          clone_mark_mem[g_slot]  <= 11'd0;
          clone_space_mem[g_slot] <= 11'd0;
        end else if (valid && clone_we && (clone_waddr == g_slot[6:0])) begin
          clone_mark_mem[g_slot]  <= clone_wmark;
          clone_space_mem[g_slot] <= clone_wspace;
        end
      end
    end
  endgenerate
endmodule
