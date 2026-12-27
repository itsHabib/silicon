`timescale 1ns/1ps
// ir_logicnet_core.sv — Compiled K=6 LUT-LogicNet 38 kHz Pulse-AI Core (0 adders, 0 multipliers)
// model_sha256: 917f6ae53f60d2a5df6ee7c22641bfb120e2241816a68323fa04ca23d7a667f1
// sensors=16, hidden_luts=10, output_luts=7

module ir_logicnet_lut_fabric (
  input  wire [15:0] s,
  input  wire [2:0]  locked_proto,
  input  wire        is_first_pair,
  output wire [2:0]  proto_vote,
  output wire        bit_vote,
  output wire        space_2t_vote,
  output wire        is_leader_vote,
  output wire        ood_vote
);
  wire s0 = s[0];
  wire s1 = s[1];
  wire s2 = s[2];
  wire s3 = s[3];
  wire s4 = s[4];
  wire s5 = s[5];
  wire s6 = s[6];
  wire s7 = s[7];
  wire s8 = s[8];
  wire s9 = s[9];
  wire s10 = s[10];
  wire s11 = s[11];
  wire s12 = s[12];
  wire s13 = s[13];
  wire s14 = s[14];
  wire s15 = s[15];

  // Hidden K=6 Truth-Table LUT Layer
  // hidden neuron 0 (h0_active_pulse) fanin=['s1', 's0', 's2', 's3', 's4', 's5'] | lut_hex=64'h5FFF5FFF555F555F (48/64 ones)
  wire [5:0] h0_addr = {s5, s4, s3, s2, s0, s1};
  reg h0;
  always_comb begin
    case (h0_addr)
      6'd0: h0 = 1'b1;
      6'd1: h0 = 1'b1;
      6'd2: h0 = 1'b1;
      6'd3: h0 = 1'b1;
      6'd4: h0 = 1'b1;
      6'd6: h0 = 1'b1;
      6'd8: h0 = 1'b1;
      6'd10: h0 = 1'b1;
      6'd12: h0 = 1'b1;
      6'd14: h0 = 1'b1;
      6'd16: h0 = 1'b1;
      6'd17: h0 = 1'b1;
      6'd18: h0 = 1'b1;
      6'd19: h0 = 1'b1;
      6'd20: h0 = 1'b1;
      6'd22: h0 = 1'b1;
      6'd24: h0 = 1'b1;
      6'd26: h0 = 1'b1;
      6'd28: h0 = 1'b1;
      6'd30: h0 = 1'b1;
      6'd32: h0 = 1'b1;
      6'd33: h0 = 1'b1;
      6'd34: h0 = 1'b1;
      6'd35: h0 = 1'b1;
      6'd36: h0 = 1'b1;
      6'd37: h0 = 1'b1;
      6'd38: h0 = 1'b1;
      6'd39: h0 = 1'b1;
      6'd40: h0 = 1'b1;
      6'd41: h0 = 1'b1;
      6'd42: h0 = 1'b1;
      6'd43: h0 = 1'b1;
      6'd44: h0 = 1'b1;
      6'd46: h0 = 1'b1;
      6'd48: h0 = 1'b1;
      6'd49: h0 = 1'b1;
      6'd50: h0 = 1'b1;
      6'd51: h0 = 1'b1;
      6'd52: h0 = 1'b1;
      6'd53: h0 = 1'b1;
      6'd54: h0 = 1'b1;
      6'd55: h0 = 1'b1;
      6'd56: h0 = 1'b1;
      6'd57: h0 = 1'b1;
      6'd58: h0 = 1'b1;
      6'd59: h0 = 1'b1;
      6'd60: h0 = 1'b1;
      6'd62: h0 = 1'b1;
      default: h0 = 1'b0;
    endcase
  end
  // hidden neuron 1 (h1_long_leader) fanin=['s4', 's6', 's0', 's1', 's2', 's3'] | lut_hex=64'h0000000044445555 (12/64 ones)
  wire [5:0] h1_addr = {s3, s2, s1, s0, s6, s4};
  reg h1;
  always_comb begin
    case (h1_addr)
      6'd0: h1 = 1'b1;
      6'd2: h1 = 1'b1;
      6'd4: h1 = 1'b1;
      6'd6: h1 = 1'b1;
      6'd8: h1 = 1'b1;
      6'd10: h1 = 1'b1;
      6'd12: h1 = 1'b1;
      6'd14: h1 = 1'b1;
      6'd18: h1 = 1'b1;
      6'd22: h1 = 1'b1;
      6'd26: h1 = 1'b1;
      6'd30: h1 = 1'b1;
      default: h1 = 1'b0;
    endcase
  end
  // hidden neuron 2 (h2_nec_leader) fanin=['s8', 's6', 's3', 's0', 's1', 's2'] | lut_hex=64'h0505050545454505 (19/64 ones)
  wire [5:0] h2_addr = {s2, s1, s0, s3, s6, s8};
  reg h2;
  always_comb begin
    case (h2_addr)
      6'd0: h2 = 1'b1;
      6'd2: h2 = 1'b1;
      6'd8: h2 = 1'b1;
      6'd10: h2 = 1'b1;
      6'd14: h2 = 1'b1;
      6'd16: h2 = 1'b1;
      6'd18: h2 = 1'b1;
      6'd22: h2 = 1'b1;
      6'd24: h2 = 1'b1;
      6'd26: h2 = 1'b1;
      6'd30: h2 = 1'b1;
      6'd32: h2 = 1'b1;
      6'd34: h2 = 1'b1;
      6'd40: h2 = 1'b1;
      6'd42: h2 = 1'b1;
      6'd48: h2 = 1'b1;
      6'd50: h2 = 1'b1;
      6'd56: h2 = 1'b1;
      6'd58: h2 = 1'b1;
      default: h2 = 1'b0;
    endcase
  end
  // hidden neuron 3 (h3_sam_leader) fanin=['s4', 's7', 's0', 's1', 's2', 's3'] | lut_hex=64'h00004444444444C4 (13/64 ones)
  wire [5:0] h3_addr = {s3, s2, s1, s0, s7, s4};
  reg h3;
  always_comb begin
    case (h3_addr)
      6'd2: h3 = 1'b1;
      6'd6: h3 = 1'b1;
      6'd7: h3 = 1'b1;
      6'd10: h3 = 1'b1;
      6'd14: h3 = 1'b1;
      6'd18: h3 = 1'b1;
      6'd22: h3 = 1'b1;
      6'd26: h3 = 1'b1;
      6'd30: h3 = 1'b1;
      6'd34: h3 = 1'b1;
      6'd38: h3 = 1'b1;
      6'd42: h3 = 1'b1;
      6'd46: h3 = 1'b1;
      default: h3 = 1'b0;
    endcase
  end
  // hidden neuron 4 (h4_sirc_leader) fanin=['s3', 's2', 's0', 's1', 's4', 's5'] | lut_hex=64'h2222002222222222 (14/64 ones)
  wire [5:0] h4_addr = {s5, s4, s1, s0, s2, s3};
  reg h4;
  always_comb begin
    case (h4_addr)
      6'd1: h4 = 1'b1;
      6'd5: h4 = 1'b1;
      6'd9: h4 = 1'b1;
      6'd13: h4 = 1'b1;
      6'd17: h4 = 1'b1;
      6'd21: h4 = 1'b1;
      6'd25: h4 = 1'b1;
      6'd29: h4 = 1'b1;
      6'd33: h4 = 1'b1;
      6'd37: h4 = 1'b1;
      6'd49: h4 = 1'b1;
      6'd53: h4 = 1'b1;
      6'd57: h4 = 1'b1;
      6'd61: h4 = 1'b1;
      default: h4 = 1'b0;
    endcase
  end
  // hidden neuron 5 (h5_std_vs_raw) fanin=['s1', 's6', 's4', 's3', 's0', 's2'] | lut_hex=64'h4D454D455D4D5D0C (30/64 ones)
  wire [5:0] h5_addr = {s2, s0, s3, s4, s6, s1};
  reg h5;
  always_comb begin
    case (h5_addr)
      6'd2: h5 = 1'b1;
      6'd3: h5 = 1'b1;
      6'd8: h5 = 1'b1;
      6'd10: h5 = 1'b1;
      6'd11: h5 = 1'b1;
      6'd12: h5 = 1'b1;
      6'd14: h5 = 1'b1;
      6'd16: h5 = 1'b1;
      6'd18: h5 = 1'b1;
      6'd19: h5 = 1'b1;
      6'd22: h5 = 1'b1;
      6'd24: h5 = 1'b1;
      6'd26: h5 = 1'b1;
      6'd27: h5 = 1'b1;
      6'd28: h5 = 1'b1;
      6'd30: h5 = 1'b1;
      6'd32: h5 = 1'b1;
      6'd34: h5 = 1'b1;
      6'd38: h5 = 1'b1;
      6'd40: h5 = 1'b1;
      6'd42: h5 = 1'b1;
      6'd43: h5 = 1'b1;
      6'd46: h5 = 1'b1;
      6'd48: h5 = 1'b1;
      6'd50: h5 = 1'b1;
      6'd54: h5 = 1'b1;
      6'd56: h5 = 1'b1;
      6'd58: h5 = 1'b1;
      6'd59: h5 = 1'b1;
      6'd62: h5 = 1'b1;
      default: h5 = 1'b0;
    endcase
  end
  // hidden neuron 6 (h6_bit_pd) fanin=['s10', 's1', 's2', 's3', 's4', 's5'] | lut_hex=64'h1515151115111101 (19/64 ones)
  wire [5:0] h6_addr = {s5, s4, s3, s2, s1, s10};
  reg h6;
  always_comb begin
    case (h6_addr)
      6'd0: h6 = 1'b1;
      6'd8: h6 = 1'b1;
      6'd12: h6 = 1'b1;
      6'd16: h6 = 1'b1;
      6'd20: h6 = 1'b1;
      6'd24: h6 = 1'b1;
      6'd26: h6 = 1'b1;
      6'd28: h6 = 1'b1;
      6'd32: h6 = 1'b1;
      6'd36: h6 = 1'b1;
      6'd40: h6 = 1'b1;
      6'd42: h6 = 1'b1;
      6'd44: h6 = 1'b1;
      6'd48: h6 = 1'b1;
      6'd50: h6 = 1'b1;
      6'd52: h6 = 1'b1;
      6'd56: h6 = 1'b1;
      6'd58: h6 = 1'b1;
      6'd60: h6 = 1'b1;
      default: h6 = 1'b0;
    endcase
  end
  // hidden neuron 7 (h7_bit_pw) fanin=['s14', 's0', 's1', 's2', 's3', 's4'] | lut_hex=64'h5555555555550505 (28/64 ones)
  wire [5:0] h7_addr = {s4, s3, s2, s1, s0, s14};
  reg h7;
  always_comb begin
    case (h7_addr)
      6'd0: h7 = 1'b1;
      6'd2: h7 = 1'b1;
      6'd8: h7 = 1'b1;
      6'd10: h7 = 1'b1;
      6'd16: h7 = 1'b1;
      6'd18: h7 = 1'b1;
      6'd20: h7 = 1'b1;
      6'd22: h7 = 1'b1;
      6'd24: h7 = 1'b1;
      6'd26: h7 = 1'b1;
      6'd28: h7 = 1'b1;
      6'd30: h7 = 1'b1;
      6'd32: h7 = 1'b1;
      6'd34: h7 = 1'b1;
      6'd36: h7 = 1'b1;
      6'd38: h7 = 1'b1;
      6'd40: h7 = 1'b1;
      6'd42: h7 = 1'b1;
      6'd44: h7 = 1'b1;
      6'd46: h7 = 1'b1;
      6'd48: h7 = 1'b1;
      6'd50: h7 = 1'b1;
      6'd52: h7 = 1'b1;
      6'd54: h7 = 1'b1;
      6'd56: h7 = 1'b1;
      6'd58: h7 = 1'b1;
      6'd60: h7 = 1'b1;
      6'd62: h7 = 1'b1;
      default: h7 = 1'b0;
    endcase
  end
  // hidden neuron 8 (h8_space_2t) fanin=['s10', 's1', 's2', 's3', 's4', 's5'] | lut_hex=64'h5555550555050505 (24/64 ones)
  wire [5:0] h8_addr = {s5, s4, s3, s2, s1, s10};
  reg h8;
  always_comb begin
    case (h8_addr)
      6'd0: h8 = 1'b1;
      6'd2: h8 = 1'b1;
      6'd8: h8 = 1'b1;
      6'd10: h8 = 1'b1;
      6'd16: h8 = 1'b1;
      6'd18: h8 = 1'b1;
      6'd24: h8 = 1'b1;
      6'd26: h8 = 1'b1;
      6'd28: h8 = 1'b1;
      6'd30: h8 = 1'b1;
      6'd32: h8 = 1'b1;
      6'd34: h8 = 1'b1;
      6'd40: h8 = 1'b1;
      6'd42: h8 = 1'b1;
      6'd44: h8 = 1'b1;
      6'd46: h8 = 1'b1;
      6'd48: h8 = 1'b1;
      6'd50: h8 = 1'b1;
      6'd52: h8 = 1'b1;
      6'd54: h8 = 1'b1;
      6'd56: h8 = 1'b1;
      6'd58: h8 = 1'b1;
      6'd60: h8 = 1'b1;
      6'd62: h8 = 1'b1;
      default: h8 = 1'b0;
    endcase
  end
  // hidden neuron 9 (h9_data_ood) fanin=['s0', 's15', 's1', 's2', 's3', 's4'] | lut_hex=64'hAAAABBBB22A2BABB (36/64 ones)
  wire [5:0] h9_addr = {s4, s3, s2, s1, s15, s0};
  reg h9;
  always_comb begin
    case (h9_addr)
      6'd0: h9 = 1'b1;
      6'd1: h9 = 1'b1;
      6'd3: h9 = 1'b1;
      6'd4: h9 = 1'b1;
      6'd5: h9 = 1'b1;
      6'd7: h9 = 1'b1;
      6'd9: h9 = 1'b1;
      6'd11: h9 = 1'b1;
      6'd12: h9 = 1'b1;
      6'd13: h9 = 1'b1;
      6'd15: h9 = 1'b1;
      6'd17: h9 = 1'b1;
      6'd21: h9 = 1'b1;
      6'd23: h9 = 1'b1;
      6'd25: h9 = 1'b1;
      6'd29: h9 = 1'b1;
      6'd32: h9 = 1'b1;
      6'd33: h9 = 1'b1;
      6'd35: h9 = 1'b1;
      6'd36: h9 = 1'b1;
      6'd37: h9 = 1'b1;
      6'd39: h9 = 1'b1;
      6'd40: h9 = 1'b1;
      6'd41: h9 = 1'b1;
      6'd43: h9 = 1'b1;
      6'd44: h9 = 1'b1;
      6'd45: h9 = 1'b1;
      6'd47: h9 = 1'b1;
      6'd49: h9 = 1'b1;
      6'd51: h9 = 1'b1;
      6'd53: h9 = 1'b1;
      6'd55: h9 = 1'b1;
      6'd57: h9 = 1'b1;
      6'd59: h9 = 1'b1;
      6'd61: h9 = 1'b1;
      6'd63: h9 = 1'b1;
      default: h9 = 1'b0;
    endcase
  end

  // Output K=6 Truth-Table LUT Layer
  // output neuron 10 (proto_vote_2) fanin=['h0', 'h1', 'h2', 'h3', 'h4', 'h5'] | lut_hex=64'h0008222AAAAAAAAA (22/64 ones)
  wire [5:0] lut_proto_vote_2_addr = {h5, h4, h3, h2, h1, h0};
  reg lut_proto_vote_2;
  always_comb begin
    case (lut_proto_vote_2_addr)
      6'd1: lut_proto_vote_2 = 1'b1;
      6'd3: lut_proto_vote_2 = 1'b1;
      6'd5: lut_proto_vote_2 = 1'b1;
      6'd7: lut_proto_vote_2 = 1'b1;
      6'd9: lut_proto_vote_2 = 1'b1;
      6'd11: lut_proto_vote_2 = 1'b1;
      6'd13: lut_proto_vote_2 = 1'b1;
      6'd15: lut_proto_vote_2 = 1'b1;
      6'd17: lut_proto_vote_2 = 1'b1;
      6'd19: lut_proto_vote_2 = 1'b1;
      6'd21: lut_proto_vote_2 = 1'b1;
      6'd23: lut_proto_vote_2 = 1'b1;
      6'd25: lut_proto_vote_2 = 1'b1;
      6'd27: lut_proto_vote_2 = 1'b1;
      6'd29: lut_proto_vote_2 = 1'b1;
      6'd31: lut_proto_vote_2 = 1'b1;
      6'd33: lut_proto_vote_2 = 1'b1;
      6'd35: lut_proto_vote_2 = 1'b1;
      6'd37: lut_proto_vote_2 = 1'b1;
      6'd41: lut_proto_vote_2 = 1'b1;
      6'd45: lut_proto_vote_2 = 1'b1;
      6'd51: lut_proto_vote_2 = 1'b1;
      default: lut_proto_vote_2 = 1'b0;
    endcase
  end
  // output neuron 11 (proto_vote_1) fanin=['h0', 'h1', 'h2', 'h3', 'h4', 'h5'] | lut_hex=64'h2A22080000000000 (6/64 ones)
  wire [5:0] lut_proto_vote_1_addr = {h5, h4, h3, h2, h1, h0};
  reg lut_proto_vote_1;
  always_comb begin
    case (lut_proto_vote_1_addr)
      6'd43: lut_proto_vote_1 = 1'b1;
      6'd49: lut_proto_vote_1 = 1'b1;
      6'd53: lut_proto_vote_1 = 1'b1;
      6'd57: lut_proto_vote_1 = 1'b1;
      6'd59: lut_proto_vote_1 = 1'b1;
      6'd61: lut_proto_vote_1 = 1'b1;
      default: lut_proto_vote_1 = 1'b0;
    endcase
  end
  // output neuron 12 (proto_vote_0) fanin=['h0', 'h1', 'h2', 'h3', 'h4', 'h5'] | lut_hex=64'hA2AA8088AAAAAAAA (26/64 ones)
  wire [5:0] lut_proto_vote_0_addr = {h5, h4, h3, h2, h1, h0};
  reg lut_proto_vote_0;
  always_comb begin
    case (lut_proto_vote_0_addr)
      6'd1: lut_proto_vote_0 = 1'b1;
      6'd3: lut_proto_vote_0 = 1'b1;
      6'd5: lut_proto_vote_0 = 1'b1;
      6'd7: lut_proto_vote_0 = 1'b1;
      6'd9: lut_proto_vote_0 = 1'b1;
      6'd11: lut_proto_vote_0 = 1'b1;
      6'd13: lut_proto_vote_0 = 1'b1;
      6'd15: lut_proto_vote_0 = 1'b1;
      6'd17: lut_proto_vote_0 = 1'b1;
      6'd19: lut_proto_vote_0 = 1'b1;
      6'd21: lut_proto_vote_0 = 1'b1;
      6'd23: lut_proto_vote_0 = 1'b1;
      6'd25: lut_proto_vote_0 = 1'b1;
      6'd27: lut_proto_vote_0 = 1'b1;
      6'd29: lut_proto_vote_0 = 1'b1;
      6'd31: lut_proto_vote_0 = 1'b1;
      6'd35: lut_proto_vote_0 = 1'b1;
      6'd39: lut_proto_vote_0 = 1'b1;
      6'd47: lut_proto_vote_0 = 1'b1;
      6'd49: lut_proto_vote_0 = 1'b1;
      6'd51: lut_proto_vote_0 = 1'b1;
      6'd53: lut_proto_vote_0 = 1'b1;
      6'd55: lut_proto_vote_0 = 1'b1;
      6'd57: lut_proto_vote_0 = 1'b1;
      6'd61: lut_proto_vote_0 = 1'b1;
      6'd63: lut_proto_vote_0 = 1'b1;
      default: lut_proto_vote_0 = 1'b0;
    endcase
  end
  // output neuron 13 (bit_pd) fanin=['h6', 's0', 's1', 's2', 's3', 's4'] | lut_hex=64'h0AAA0AAA0AAA0AAA (24/64 ones)
  wire [5:0] lut_bit_pd_addr = {s4, s3, s2, s1, s0, h6};
  reg lut_bit_pd;
  always_comb begin
    case (lut_bit_pd_addr)
      6'd1: lut_bit_pd = 1'b1;
      6'd3: lut_bit_pd = 1'b1;
      6'd5: lut_bit_pd = 1'b1;
      6'd7: lut_bit_pd = 1'b1;
      6'd9: lut_bit_pd = 1'b1;
      6'd11: lut_bit_pd = 1'b1;
      6'd17: lut_bit_pd = 1'b1;
      6'd19: lut_bit_pd = 1'b1;
      6'd21: lut_bit_pd = 1'b1;
      6'd23: lut_bit_pd = 1'b1;
      6'd25: lut_bit_pd = 1'b1;
      6'd27: lut_bit_pd = 1'b1;
      6'd33: lut_bit_pd = 1'b1;
      6'd35: lut_bit_pd = 1'b1;
      6'd37: lut_bit_pd = 1'b1;
      6'd39: lut_bit_pd = 1'b1;
      6'd41: lut_bit_pd = 1'b1;
      6'd43: lut_bit_pd = 1'b1;
      6'd49: lut_bit_pd = 1'b1;
      6'd51: lut_bit_pd = 1'b1;
      6'd53: lut_bit_pd = 1'b1;
      6'd55: lut_bit_pd = 1'b1;
      6'd57: lut_bit_pd = 1'b1;
      6'd59: lut_bit_pd = 1'b1;
      default: lut_bit_pd = 1'b0;
    endcase
  end
  // output neuron 14 (bit_pw) fanin=['h7', 's0', 's1', 's2', 's3', 's4'] | lut_hex=64'hAAAAAAAAAAAAAAAA (32/64 ones)
  wire [5:0] lut_bit_pw_addr = {s4, s3, s2, s1, s0, h7};
  reg lut_bit_pw;
  always_comb begin
    case (lut_bit_pw_addr)
      6'd1: lut_bit_pw = 1'b1;
      6'd3: lut_bit_pw = 1'b1;
      6'd5: lut_bit_pw = 1'b1;
      6'd7: lut_bit_pw = 1'b1;
      6'd9: lut_bit_pw = 1'b1;
      6'd11: lut_bit_pw = 1'b1;
      6'd13: lut_bit_pw = 1'b1;
      6'd15: lut_bit_pw = 1'b1;
      6'd17: lut_bit_pw = 1'b1;
      6'd19: lut_bit_pw = 1'b1;
      6'd21: lut_bit_pw = 1'b1;
      6'd23: lut_bit_pw = 1'b1;
      6'd25: lut_bit_pw = 1'b1;
      6'd27: lut_bit_pw = 1'b1;
      6'd29: lut_bit_pw = 1'b1;
      6'd31: lut_bit_pw = 1'b1;
      6'd33: lut_bit_pw = 1'b1;
      6'd35: lut_bit_pw = 1'b1;
      6'd37: lut_bit_pw = 1'b1;
      6'd39: lut_bit_pw = 1'b1;
      6'd41: lut_bit_pw = 1'b1;
      6'd43: lut_bit_pw = 1'b1;
      6'd45: lut_bit_pw = 1'b1;
      6'd47: lut_bit_pw = 1'b1;
      6'd49: lut_bit_pw = 1'b1;
      6'd51: lut_bit_pw = 1'b1;
      6'd53: lut_bit_pw = 1'b1;
      6'd55: lut_bit_pw = 1'b1;
      6'd57: lut_bit_pw = 1'b1;
      6'd59: lut_bit_pw = 1'b1;
      6'd61: lut_bit_pw = 1'b1;
      6'd63: lut_bit_pw = 1'b1;
      default: lut_bit_pw = 1'b0;
    endcase
  end
  // output neuron 15 (space_2t) fanin=['h8', 's0', 's1', 's2', 's3', 's4'] | lut_hex=64'hAAAAAAAAAAAAAAAA (32/64 ones)
  wire [5:0] lut_space_2t_addr = {s4, s3, s2, s1, s0, h8};
  reg lut_space_2t;
  always_comb begin
    case (lut_space_2t_addr)
      6'd1: lut_space_2t = 1'b1;
      6'd3: lut_space_2t = 1'b1;
      6'd5: lut_space_2t = 1'b1;
      6'd7: lut_space_2t = 1'b1;
      6'd9: lut_space_2t = 1'b1;
      6'd11: lut_space_2t = 1'b1;
      6'd13: lut_space_2t = 1'b1;
      6'd15: lut_space_2t = 1'b1;
      6'd17: lut_space_2t = 1'b1;
      6'd19: lut_space_2t = 1'b1;
      6'd21: lut_space_2t = 1'b1;
      6'd23: lut_space_2t = 1'b1;
      6'd25: lut_space_2t = 1'b1;
      6'd27: lut_space_2t = 1'b1;
      6'd29: lut_space_2t = 1'b1;
      6'd31: lut_space_2t = 1'b1;
      6'd33: lut_space_2t = 1'b1;
      6'd35: lut_space_2t = 1'b1;
      6'd37: lut_space_2t = 1'b1;
      6'd39: lut_space_2t = 1'b1;
      6'd41: lut_space_2t = 1'b1;
      6'd43: lut_space_2t = 1'b1;
      6'd45: lut_space_2t = 1'b1;
      6'd47: lut_space_2t = 1'b1;
      6'd49: lut_space_2t = 1'b1;
      6'd51: lut_space_2t = 1'b1;
      6'd53: lut_space_2t = 1'b1;
      6'd55: lut_space_2t = 1'b1;
      6'd57: lut_space_2t = 1'b1;
      6'd59: lut_space_2t = 1'b1;
      6'd61: lut_space_2t = 1'b1;
      6'd63: lut_space_2t = 1'b1;
      default: lut_space_2t = 1'b0;
    endcase
  end
  // output neuron 16 (ood_data) fanin=['h9', 's0', 's1', 's2', 's3', 's4'] | lut_hex=64'h88AAAAEEAAAAEEEE (36/64 ones)
  wire [5:0] lut_ood_data_addr = {s4, s3, s2, s1, s0, h9};
  reg lut_ood_data;
  always_comb begin
    case (lut_ood_data_addr)
      6'd1: lut_ood_data = 1'b1;
      6'd2: lut_ood_data = 1'b1;
      6'd3: lut_ood_data = 1'b1;
      6'd5: lut_ood_data = 1'b1;
      6'd6: lut_ood_data = 1'b1;
      6'd7: lut_ood_data = 1'b1;
      6'd9: lut_ood_data = 1'b1;
      6'd10: lut_ood_data = 1'b1;
      6'd11: lut_ood_data = 1'b1;
      6'd13: lut_ood_data = 1'b1;
      6'd14: lut_ood_data = 1'b1;
      6'd15: lut_ood_data = 1'b1;
      6'd17: lut_ood_data = 1'b1;
      6'd19: lut_ood_data = 1'b1;
      6'd21: lut_ood_data = 1'b1;
      6'd23: lut_ood_data = 1'b1;
      6'd25: lut_ood_data = 1'b1;
      6'd27: lut_ood_data = 1'b1;
      6'd29: lut_ood_data = 1'b1;
      6'd31: lut_ood_data = 1'b1;
      6'd33: lut_ood_data = 1'b1;
      6'd34: lut_ood_data = 1'b1;
      6'd35: lut_ood_data = 1'b1;
      6'd37: lut_ood_data = 1'b1;
      6'd38: lut_ood_data = 1'b1;
      6'd39: lut_ood_data = 1'b1;
      6'd41: lut_ood_data = 1'b1;
      6'd43: lut_ood_data = 1'b1;
      6'd45: lut_ood_data = 1'b1;
      6'd47: lut_ood_data = 1'b1;
      6'd49: lut_ood_data = 1'b1;
      6'd51: lut_ood_data = 1'b1;
      6'd53: lut_ood_data = 1'b1;
      6'd55: lut_ood_data = 1'b1;
      6'd59: lut_ood_data = 1'b1;
      6'd63: lut_ood_data = 1'b1;
      default: lut_ood_data = 1'b0;
    endcase
  end

  assign proto_vote = {lut_proto_vote_2, lut_proto_vote_1, lut_proto_vote_0};
  assign is_leader_vote = (proto_vote == 3'd1) | (proto_vote == 3'd2) |
                          (proto_vote == 3'd3) | (proto_vote == 3'd4);
  wire [2:0] active_proto = (locked_proto != 3'd0) ? locked_proto : proto_vote;
  assign bit_vote = ((active_proto == 3'd1) | (active_proto == 3'd2)) ? lut_bit_pd :
                    ((active_proto == 3'd3) | (active_proto == 3'd4)) ? lut_bit_pw : 1'b0;
  assign space_2t_vote = (active_proto == 3'd4) ? lut_space_2t : 1'b0;
  assign ood_vote = is_first_pair ? (proto_vote == 3'd5) : lut_ood_data;
endmodule

module ir_decision_core (
  input  wire signed [13:0] f0_mark,
  input  wire signed [13:0] f1_space,
  input  wire signed [13:0] f2_pair_sum,
  input  wire signed [13:0] f3_mark_minus_space,
  input  wire signed [13:0] f4_leader_mark,
  input  wire signed [13:0] f5_leader_space,
  input  wire signed [13:0] f6_norm_pd_margin,
  input  wire signed [13:0] f7_norm_pw_margin,
  input  wire        [2:0]  locked_proto,
  input  wire               is_first_pair,
  output wire        [2:0]  proto_vote,
  output wire               bit_vote,
  output wire               space_2t_vote,
  output wire               is_leader_vote,
  output wire               ood_vote,
  output wire        [15:0] cmp_mask
);

  wire unused_feats_ok = &{1'b0, f1_space, f5_leader_space};

  // --- 16-Sensor Binary Threshold Comparator Layer ---
  // s0: f0_mark <= 11
  wire s0 = (f0_mark <= 14'sd11);
  // s1: f2_pair_sum <= 80
  wire s1 = (f2_pair_sum <= 14'sd80);
  // s2: f2_pair_sum <= 143
  wire s2 = (f2_pair_sum <= 14'sd143);
  // s3: f2_pair_sum <= 258
  wire s3 = (f2_pair_sum <= 14'sd258);
  // s4: f2_pair_sum <= 368
  wire s4 = (f2_pair_sum <= 14'sd368);
  // s5: f2_pair_sum <= 709
  wire s5 = (f2_pair_sum <= 14'sd709);
  // s6: f2_pair_sum <= 980
  wire s6 = (f2_pair_sum <= 14'sd980);
  // s7: f3_mark_minus_space <= 79
  wire s7 = (f3_mark_minus_space <= 14'sd79);
  // s8: f3_mark_minus_space <= 130
  wire s8 = (f3_mark_minus_space <= 14'sd130);
  // s9: f4_leader_mark <= 119
  wire s9 = (f4_leader_mark <= 14'sd119);
  // s10: f6_norm_pd_margin <= -15
  wire s10 = (f6_norm_pd_margin <= -14'sd15);
  // s11: f6_norm_pd_margin <= 0
  wire s11 = (f6_norm_pd_margin <= 14'sd0);
  // s12: f6_norm_pd_margin <= 42
  wire s12 = (f6_norm_pd_margin <= 14'sd42);
  // s13: f7_norm_pw_margin <= -32
  wire s13 = (f7_norm_pw_margin <= -14'sd32);
  // s14: f7_norm_pw_margin <= 0
  wire s14 = (f7_norm_pw_margin <= 14'sd0);
  // s15: f7_norm_pw_margin <= 81
  wire s15 = (f7_norm_pw_margin <= 14'sd81);
  wire s0_clean = s0 | (unused_feats_ok & 1'b0);
  assign cmp_mask = {s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0_clean};

  ir_logicnet_lut_fabric u_ir_lut_fabric (
    .s              (cmp_mask),
    .locked_proto   (locked_proto),
    .is_first_pair  (is_first_pair),
    .proto_vote     (proto_vote),
    .bit_vote       (bit_vote),
    .space_2t_vote  (space_2t_vote),
    .is_leader_vote (is_leader_vote),
    .ood_vote       (ood_vote)
  );
endmodule
