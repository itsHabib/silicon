`timescale 1ns/1ps
// Combinational 6-stage multiplierless vectoring CORDIC (rtl_m2/cordic_vec.sv).
// Bit-exact hardware implementation of sdr.dsp_ref.cordic_vectoring(i_in, q_in, WIDTH).

module cordic_vec #(
  parameter int WIDTH = 10
) (
  input  wire signed [WIDTH-1:0] i_in,
  input  wire signed [WIDTH-1:0] q_in,
  output reg         [WIDTH-1:0] env_w,
  output reg  signed [7:0]       phi_w
);
  localparam int CW = WIDTH + 3;

  wire is_zero = (i_in == {WIDTH{1'b0}}) && (q_in == {WIDTH{1'b0}});

  // Sign-extend before negation so -(-2^(WIDTH-1)) = +2^(WIDTH-1) never overflows.
  wire signed [CW-1:0] xi = {{3{i_in[WIDTH-1]}}, i_in};
  wire signed [CW-1:0] yi = {{3{q_in[WIDTH-1]}}, q_in};

  wire xi_nonneg = ~xi[CW-1];
  wire yi_nonneg = ~yi[CW-1];

  wire signed [CW-1:0] x0 = xi_nonneg ? xi    : (yi_nonneg ?  yi : -yi);
  wire signed [CW-1:0] y0 = xi_nonneg ? yi    : (yi_nonneg ? -xi :  xi);
  wire signed [7:0]    z0 = xi_nonneg ? 8'sd0 : (yi_nonneg ? 8'sd64 : -8'sd64);

  // Stage 0: atan(2^0) = 32 brads
`ifdef MUTANT_CORDIC_SIGN
  wire s0_neg = ~y0[CW-1];
`else
  wire s0_neg = y0[CW-1];
`endif
  wire signed [CW-1:0] x1 = s0_neg ? (x0 - y0) : (x0 + y0);
  wire signed [CW-1:0] y1 = s0_neg ? (y0 + x0) : (y0 - x0);
  wire signed [7:0]    z1 = s0_neg ? (z0 - 8'sd32) : (z0 + 8'sd32);

  // Stage 1: atan(2^-1) = 19 brads
  wire s1_neg = y1[CW-1];
  wire signed [CW-1:0] x2 = s1_neg ? (x1 - (y1 >>> 1)) : (x1 + (y1 >>> 1));
  wire signed [CW-1:0] y2 = s1_neg ? (y1 + (x1 >>> 1)) : (y1 - (x1 >>> 1));
  wire signed [7:0]    z2 = s1_neg ? (z1 - 8'sd19) : (z1 + 8'sd19);

  // Stage 2: atan(2^-2) = 10 brads
  wire s2_neg = y2[CW-1];
  wire signed [CW-1:0] x3 = s2_neg ? (x2 - (y2 >>> 2)) : (x2 + (y2 >>> 2));
  wire signed [CW-1:0] y3 = s2_neg ? (y2 + (x2 >>> 2)) : (y2 - (x2 >>> 2));
  wire signed [7:0]    z3 = s2_neg ? (z2 - 8'sd10) : (z2 + 8'sd10);

  // Stage 3: atan(2^-3) = 5 brads
  wire s3_neg = y3[CW-1];
  wire signed [CW-1:0] x4 = s3_neg ? (x3 - (y3 >>> 3)) : (x3 + (y3 >>> 3));
  wire signed [CW-1:0] y4 = s3_neg ? (y3 + (x3 >>> 3)) : (y3 - (x3 >>> 3));
  wire signed [7:0]    z4 = s3_neg ? (z3 - 8'sd5) : (z3 + 8'sd5);

  // Stage 4: atan(2^-4) = 3 brads
  wire s4_neg = y4[CW-1];
  wire signed [CW-1:0] x5 = s4_neg ? (x4 - (y4 >>> 4)) : (x4 + (y4 >>> 4));
  wire signed [CW-1:0] y5 = s4_neg ? (y4 + (x4 >>> 4)) : (y4 - (x4 >>> 4));
  wire signed [7:0]    z5 = s4_neg ? (z4 - 8'sd3) : (z4 + 8'sd3);

  // Stage 5: atan(2^-5) = 1 brad
  wire s5_neg = y5[CW-1];
  wire signed [CW-1:0] x6 = s5_neg ? (x5 - (y5 >>> 5)) : (x5 + (y5 >>> 5));
  wire signed [7:0]    z6 = s5_neg ? (z5 - 8'sd1) : (z5 + 8'sd1);

  // CORDIC 1/K (~0.6073) shift-add gain compensation: 0.5 + 0.125 = 0.625
  wire [CW-1:0] x_pos = (x6 > $signed({CW{1'b0}})) ? x6[CW-1:0] : {CW{1'b0}};
  wire [CW-1:0] env_scaled = (x_pos >> 1) + (x_pos >> 3);
  wire [WIDTH-1:0] env_sat = (|env_scaled[CW-1:WIDTH]) ? {WIDTH{1'b1}} : env_scaled[WIDTH-1:0];

  wire [7:0] z_bits = z6;
  wire [7:0] z_masked = (WIDTH <= 4) ? (z_bits & 8'hFC) :
                        (WIDTH <= 6) ? (z_bits & 8'hFE) : z_bits;

  always @* begin
    if (is_zero) begin
      env_w = {WIDTH{1'b0}};
      phi_w = 8'sd0;
    end else begin
      env_w = env_sat;
      phi_w = $signed(z_masked);
    end
  end
endmodule
