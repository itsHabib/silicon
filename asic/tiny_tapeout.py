"""Tiny Tapeout 1x1 Tile (`160 um x 100 um`) ASIC Wrapper & Shuttle Packager (`asic/tiny_tapeout.py`).

Packages the compiled `K=6` LUT-LogicNet `decision_core` (`logicnet_core.sv`) together with a
compact 37-DFF clocked feature staging shift-register bank and single-cycle byte-parallel
hardware `CRC-8 (0x07)` packet verifier inside the official Tiny Tapeout top-level pinout:

  `module tt_um_silicon_ai (ui_in, uo_out, uio_in, uio_out, uio_oe, ena, clk, rst_n)`
"""

from __future__ import annotations

from pathlib import Path
import random
import shutil
from typing import Any

TT_TOP_MODULE = "tt_um_silicon_ai"
TT_TILE_WIDTH_NM = 160_000   # 160.0 um (1x1 Tiny Tapeout shuttle tile width)
TT_TILE_HEIGHT_NM = 100_000  # 100.0 um (1x1 Tiny Tapeout shuttle tile height)


def crc8_0x07(data: bytes | list[int]) -> int:
    """Compute MSB-first CRC-8 (polynomial 0x07, init 0x00) matching hardware `crc_reg`."""
    crc = 0
    for byte_val in data:
        crc ^= int(byte_val) & 0xFF
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def render_tt_um_silicon_ai_verilog() -> str:
    """Return synthesizable Verilog-2005 / SystemVerilog source for `tt_um_silicon_ai.v`."""
    return """`timescale 1ns/1ps
// Tiny Tapeout 1x1 Tile Wrapper: Compiled LUT-LogicNet Decision Core + Hardware CRC-8 (0x07).
// Total sequential state: 37 DFF_P flip-flops (28-bit feature staging + 8-bit CRC-8 + 1-bit pkt_valid),
// fitting comfortably under < 30% of a 160 um x 100 um 130 nm Open-CMOS Tiny Tapeout tile.

module tt_um_silicon_ai (
  input  wire [7:0] ui_in,    // Dedicated 8-bit feature / packet byte stream input
  output wire [7:0] uo_out,   // {pkt_valid, crc_ok, ood_vote, bit_b1, bit_b0, mod_vote[2:0]}
  input  wire [7:0] uio_in,   // [2:0]=locked_mod, [3]=stage_shift, [4]=crc_clr, [5]=crc_step, [6]=pkt_latch
  output wire [7:0] uio_out,  // Live 8-bit hardware CRC-8 residue diagnostic bus
  output wire [7:0] uio_oe,   // 8'h00 (all bidirectional pins configured as inputs)
  input  wire       ena,      // Tiny Tapeout design enable
  input  wire       clk,      // System clock
  input  wire       rst_n     // Active-low synchronous reset
);

  reg [27:0] feat_stage;
  reg [7:0]  crc_reg;
  reg        pkt_valid;

  initial begin
    feat_stage = 28'd0;
    crc_reg    = 8'h00;
    pkt_valid  = 1'b0;
  end

  // Single-cycle byte-parallel MSB-first CRC-8 (polynomial x^8 + x^2 + x + 1 = 0x07)
  reg [7:0] crc_next;
  integer   crc_bit;
  always @(*) begin
    crc_next = crc_reg ^ ui_in;
    for (crc_bit = 0; crc_bit < 8; crc_bit = crc_bit + 1) begin
      if (crc_next[7])
        crc_next = {crc_next[6:0], 1'b0} ^ 8'h07;
      else
        crc_next = {crc_next[6:0], 1'b0};
    end
  end

  always @(posedge clk) begin
    if (!rst_n) begin
      feat_stage <= 28'd0;
      crc_reg    <= 8'h00;
      pkt_valid  <= 1'b0;
    end else if (ena) begin
      if (uio_in[3]) begin
        feat_stage <= {feat_stage[20:0], ui_in[6:0]};
      end
      if (uio_in[4]) begin
        crc_reg   <= 8'h00;
        pkt_valid <= 1'b0;
      end else begin
        if (uio_in[5]) begin
          crc_reg <= crc_next;
        end
        if (uio_in[6]) begin
          pkt_valid <= 1'b1;
        end
      end
    end
  end

  // Expand 28-bit staged feature vector across all 8 signed 14-bit DSP comparator domains
  wire signed [13:0] f0_env         = $signed({6'd0, feat_stage[2:0], 5'b00100});
  wire signed [13:0] f1_env_rel     = $signed({{7{feat_stage[6]}}, feat_stage[6:3], 3'b101});
  wire signed [13:0] f2_manch_delta = $signed({{5{feat_stage[10]}}, feat_stage[10:7], 5'b10100});
  wire signed [13:0] f3_env_mad     = $signed({6'd0, feat_stage[12:11], 6'b010000});
  wire signed [13:0] f4_dphi_rel    = $signed({5'd0, feat_stage[14:13], 7'b0100000});
  wire signed [13:0] f5_dphi_mad    = $signed({4'd0, feat_stage[18:15], 6'b010000});
  wire signed [13:0] f6_psk_cos     = $signed({{9{feat_stage[20]}}, feat_stage[20:19], 3'b010});
  wire signed [13:0] f7_psk_sin     = $signed({{5{feat_stage[24]}}, feat_stage[24:21], 5'b01100});
  wire        [2:0]  locked_mod_eff = (uio_in[2:0] != 3'd0) ? uio_in[2:0] : feat_stage[27:25];

  wire [2:0]  mod_vote;
  wire        bit_b1;
  wire        bit_b0;
  wire        ood_vote;
  wire [15:0] cmp_mask_unused;

  decision_core u_decision_core (
    .f0_env         (f0_env),
    .f1_env_rel     (f1_env_rel),
    .f2_manch_delta (f2_manch_delta),
    .f3_env_mad     (f3_env_mad),
    .f4_dphi_rel    (f4_dphi_rel),
    .f5_dphi_mad    (f5_dphi_mad),
    .f6_psk_cos     (f6_psk_cos),
    .f7_psk_sin     (f7_psk_sin),
    .raw_dphi_sum16 (14'sd0),
    .raw_psk_cos    (14'sd0),
    .raw_psk_sin    (14'sd0),
    .locked_mod     (locked_mod_eff),
    .mod_vote       (mod_vote),
    .bit_b1         (bit_b1),
    .bit_b0         (bit_b0),
    .ood_vote       (ood_vote),
    .cmp_mask       (cmp_mask_unused)
  );

  wire crc_ok = pkt_valid & (crc_reg == 8'h00);

  assign uo_out  = ena ? {pkt_valid, crc_ok, ood_vote, bit_b1, bit_b0, mod_vote[2:0]} : 8'h00;
  assign uio_out = ena ? crc_reg : 8'h00;
  assign uio_oe  = 8'h00;

endmodule
"""


def render_tiny_tapeout_info_yaml() -> str:
    """Return official Tiny Tapeout shuttle metadata (`info.yaml`, schema v6)."""
    return """# Tiny Tapeout project information (130 nm Open-CMOS 1x1 Tile)
yaml_version: 6

project:
  title: "Silicon Lab Compiled LUT-LogicNet + CRC-8 Decision ASIC"
  author: "Silicon Lab"
  description: "Multiplierless K=6 LUT-LogicNet RF/IR waveform classifier & demodulator with hardware CRC-8 packet verifier"
  language: "Verilog"
  clock_hz: 50000000
  tiles: "1x1"
  top_module: "tt_um_silicon_ai"
  source_files:
    - "tt_um_silicon_ai.v"
    - "logicnet_core.sv"

pinout:
  ui[0]: "feat_or_pkt_b0"
  ui[1]: "feat_or_pkt_b1"
  ui[2]: "feat_or_pkt_b2"
  ui[3]: "feat_or_pkt_b3"
  ui[4]: "feat_or_pkt_b4"
  ui[5]: "feat_or_pkt_b5"
  ui[6]: "feat_or_pkt_b6"
  ui[7]: "pkt_msb_b7"

  uo[0]: "mod_vote_0"
  uo[1]: "mod_vote_1"
  uo[2]: "mod_vote_2"
  uo[3]: "bit_b0"
  uo[4]: "bit_b1"
  uo[5]: "ood_vote"
  uo[6]: "crc_ok"
  uo[7]: "pkt_valid"

  uio[0]: "locked_mod_0"
  uio[1]: "locked_mod_1"
  uio[2]: "locked_mod_2"
  uio[3]: "stage_shift_en"
  uio[4]: "crc_clear"
  uio[5]: "crc_byte_step"
  uio[6]: "pkt_latch"
  uio[7]: "reserved_ctrl"
"""


def build_tiny_tapeout_stimulus_vectors(
    n_packets: int = 80,
    seed: int = 20261225,
) -> list[dict[str, int]]:
    """Build >= 560 clocked stimulus cycles exercising feature staging, CRC-8 pass/fail, and reset."""
    rng = random.Random(seed)
    vectors: list[dict[str, int]] = []

    for pkt_idx in range(n_packets):
        # 1. Clear CRC-8 accumulator at start of frame while shifting first 7-bit feature slice
        b0 = rng.randrange(0, 256)
        vectors.append(
            {
                "ena": 1,
                "rst_n": 1,
                "ui_in": b0,
                "uio_in": (1 << 4) | (1 << 3),  # crc_clear + stage_shift
            }
        )

        # 2. Shift 3 more feature bytes while stepping 3 packet payload bytes into CRC-8
        payload = [rng.randrange(0, 256) for _ in range(3)]
        for k, pbyte in enumerate(payload):
            locked_override = (pkt_idx % 6) if k == 2 else 0
            vectors.append(
                {
                    "ena": 1,
                    "rst_n": 1,
                    "ui_in": pbyte,
                    "uio_in": (1 << 5) | (1 << 3) | (locked_override & 0x7),  # crc_step + stage_shift
                }
            )

        # 3. Feed trailing CRC-8 byte (alternating valid vs corrupted CRC) + latch packet valid
        good_crc = crc8_0x07(payload)
        rx_crc = good_crc if (pkt_idx % 3 != 2) else (good_crc ^ 0x5A)
        vectors.append(
            {
                "ena": 1,
                "rst_n": 1,
                "ui_in": rx_crc,
                "uio_in": (1 << 6) | (1 << 5),  # pkt_latch + crc_step
            }
        )

        # 4. Hold & observe outputs across locked_mod sweep (and occasional ena=0 or rst_n=0 check)
        vectors.append(
            {
                "ena": 0 if (pkt_idx % 19 == 18) else 1,
                "rst_n": 0 if (pkt_idx % 23 == 22) else 1,
                "ui_in": rng.randrange(0, 256),
                "uio_in": rng.randrange(0, 6),
            }
        )
        vectors.append(
            {
                "ena": 1,
                "rst_n": 1,
                "ui_in": rng.randrange(0, 256),
                "uio_in": (pkt_idx + 1) % 6,
            }
        )

    return vectors


def emit_tiny_tapeout_tile(
    logicnet_sv_path: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Emit `tt_um_silicon_ai.v` + `info.yaml` and run full 130 nm CMOS synthesis, `vvp`, P&R & DRC."""
    from . import build_full_asic_flow

    src_logicnet = Path(logicnet_sv_path).resolve()
    if not src_logicnet.is_file():
        raise FileNotFoundError(f"logicnet_core.sv not found: {src_logicnet}")

    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    tt_v_path = target_dir / "tt_um_silicon_ai.v"
    local_logicnet_path = target_dir / "logicnet_core.sv"
    info_yaml_path = target_dir / "info.yaml"

    tt_v_path.write_text(render_tt_um_silicon_ai_verilog(), encoding="utf-8")
    if src_logicnet != local_logicnet_path:
        shutil.copyfile(src_logicnet, local_logicnet_path)
    info_yaml_path.write_text(render_tiny_tapeout_info_yaml(), encoding="utf-8")

    vectors = build_tiny_tapeout_stimulus_vectors(n_packets=80, seed=20261225)
    flow = build_full_asic_flow(
        sv_paths=[tt_v_path, local_logicnet_path],
        top_module=TT_TOP_MODULE,
        die_id=TT_TOP_MODULE,
        title="Tiny Tapeout 1x1 Tile (160x100 um) — LUT-LogicNet + CRC-8",
        out_dir=target_dir,
        vectors=vectors,
        clock_port="clk",
        reset_port="rst_n",
        reset_active_low=True,
        die_width_nm=TT_TILE_WIDTH_NM,
        die_height_nm=TT_TILE_HEIGHT_NM,
    )

    stats = flow["stats"]
    if int(stats["dff_count"]) > 40:
        raise RuntimeError(
            f"tt_um_silicon_ai DFF count ({stats['dff_count']}) exceeded <= 40 DFF budget"
        )
    if float(stats["die_utilization_pct"]) >= 55.0:
        raise RuntimeError(
            f"tt_um_silicon_ai die utilization ({stats['die_utilization_pct']}%) exceeded < 55% budget"
        )

    return {
        **flow,
        "tt_verilog_path": str(tt_v_path),
        "logicnet_sv_path": str(local_logicnet_path),
        "info_yaml_path": str(info_yaml_path),
        "tile_dimensions_um": [160.0, 100.0],
    }
