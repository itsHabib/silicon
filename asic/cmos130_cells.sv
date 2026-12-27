`timescale 1ns/1ps
// Open-CMOS 130 nm Standard-Cell Behavioral Simulation Library (asic/cmos130_cells.sv).
// Exact gate-level functional models for Icarus Verilog (`iverilog -g2012` + `vvp`).

module BUF_X1 (
  input  wire A,
  output wire Y
);
  assign Y = A;
endmodule

module INV_X1 (
  input  wire A,
  output wire Y
);
  assign Y = ~A;
endmodule

module NAND2_X1 (
  input  wire A,
  input  wire B,
  output wire Y
);
  assign Y = ~(A & B);
endmodule

module NOR2_X1 (
  input  wire A,
  input  wire B,
  output wire Y
);
  assign Y = ~(A | B);
endmodule

module NAND3_X1 (
  input  wire A,
  input  wire B,
  input  wire C,
  output wire Y
);
  assign Y = ~(A & B & C);
endmodule

module NOR3_X1 (
  input  wire A,
  input  wire B,
  input  wire C,
  output wire Y
);
  assign Y = ~(A | B | C);
endmodule

module AOI21_X1 (
  input  wire A1,
  input  wire A2,
  input  wire B,
  output wire Y
);
  assign Y = ~((A1 & A2) | B);
endmodule

module OAI21_X1 (
  input  wire A1,
  input  wire A2,
  input  wire B,
  output wire Y
);
  assign Y = ~((A1 | A2) & B);
endmodule

module AOI22_X1 (
  input  wire A1,
  input  wire A2,
  input  wire B1,
  input  wire B2,
  output wire Y
);
  assign Y = ~((A1 & A2) | (B1 & B2));
endmodule

module OAI22_X1 (
  input  wire A1,
  input  wire A2,
  input  wire B1,
  input  wire B2,
  output wire Y
);
  assign Y = ~((A1 | A2) & (B1 | B2));
endmodule

module XOR2_X1 (
  input  wire A,
  input  wire B,
  output wire Y
);
  assign Y = A ^ B;
endmodule

module MUX2_X1 (
  input  wire A,
  input  wire B,
  input  wire S,
  output wire Y
);
  assign Y = S ? B : A;
endmodule

module DFF_P (
  input  wire CLK,
  input  wire D,
  output reg  Q
);
  initial Q = 1'b0;
  always @(posedge CLK) begin
    Q <= D;
  end
endmodule

module TIEHI_X1 (
  output wire Y
);
  assign Y = 1'b1;
endmodule

module TIELO_X1 (
  output wire Y
);
  assign Y = 1'b0;
endmodule

module FILL_X1 ();
endmodule
