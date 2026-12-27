"""Yosys 130 nm Open-CMOS Standard-Cell Synthesis & Gate-Level `vvp` Equivalence Verifier.

Synthesizes SystemVerilog RTL directly to the physical `asic/cmos130.lib` cell library
(`0` unmapped internal `$` cells) and proves bit-exact post-synthesis gate-level equivalence
against the golden RTL in Icarus Verilog (`iverilog -g2012` + `vvp`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Sequence

from .cell_geometries import CELL_LIBRARY, SYNTH_CELL_NAMES

ASIC_DIR = Path(__file__).resolve().parent
CMOS130_LIB_PATH = ASIC_DIR / "cmos130.lib"
CMOS130_CELLS_SV_PATH = ASIC_DIR / "cmos130_cells.sv"

_VALID_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
_PORT_DECL_RE = re.compile(
    r"^\s*(input|output)\s+(?:wire\s+|reg\s+|logic\s+|signed\s+)*(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s+)?(\\?\S+?)\s*;\s*$"
)


@dataclass(frozen=True)
class PortInfo:
    name: str
    direction: str  # "input" or "output"
    msb: int
    lsb: int
    width: int


def _eda_env() -> dict[str, str]:
    return {**os.environ, "TMPDIR": "/tmp"}


def _resolve_tool(name: str) -> str:
    hb = Path("/opt/homebrew/bin") / name
    if hb.is_file() and os.access(hb, os.X_OK):
        return str(hb)
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(f"Required EDA tool {name!r} not found at /opt/homebrew/bin/{name} or on PATH")


def _normalize_sv_paths(sv_paths: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(sv_paths, (str, Path)):
        raw_list = [sv_paths]
    else:
        raw_list = list(sv_paths)
    if not raw_list:
        raise ValueError("sv_paths must contain at least one Verilog/SystemVerilog source file")
    resolved: list[Path] = []
    for item in raw_list:
        p = Path(item).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"HDL source file not found: {p}")
        resolved.append(p)
    return resolved


def _validate_ident(name: str, label: str = "identifier") -> str:
    clean = str(name).strip()
    if not _VALID_IDENT_RE.match(clean):
        raise ValueError(f"Invalid Verilog {label}: {name!r}")
    return clean


def synthesize_to_cmos130(
    sv_paths: str | Path | Sequence[str | Path],
    top_module: str,
    out_dir: str | Path,
    *,
    parameters: dict[str, int | str] | None = None,
    file_prefix: str | None = None,
) -> dict[str, Any]:
    """Synthesize `sv_paths` (`top_module`) to `cmos130.lib` using Yosys + ABC.

    Verifies that zero unmapped `$` internal cells remain in the post-synthesis JSON netlist.
    """
    sources = _normalize_sv_paths(sv_paths)
    top = _validate_ident(top_module, "top_module")
    prefix = _validate_ident(file_prefix, "file_prefix") if file_prefix is not None else top

    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / f"{prefix}.cmos.json"
    gate_v_path = target_dir / f"{prefix}.cmos_gates.v"
    log_path = target_dir / f"{prefix}.yosys.log"

    yosys = _resolve_tool("yosys")
    read_cmd = "read_verilog -sv " + " ".join(f'"{p}"' for p in sources)

    cmds: list[str] = [read_cmd]
    if parameters:
        param_parts: list[str] = []
        for k, v in parameters.items():
            pk = _validate_ident(k, "parameter")
            param_parts.append(f"-set {pk} {v}")
        cmds.append(f"chparam {' '.join(param_parts)} {top}")

    cmds.extend(
        [
            f"hierarchy -check -top {top}",
            "proc",
            "opt -full",
            "async2sync",
            "flatten -noscopeinfo",
            "opt -full",
            "memory",
            "opt -full",
            "techmap",
            "opt -fast",
            f'dfflibmap -liberty "{CMOS130_LIB_PATH}"',
            f'abc -liberty "{CMOS130_LIB_PATH}"',
            "hilomap -hicell TIEHI_X1 Y -locell TIELO_X1 Y",
            "opt_clean",
            f'write_json "{json_path}"',
            "opt_clean -purge",
            f'write_verilog -noattr "{gate_v_path}"',
        ]
    )
    script = "; ".join(cmds)
    res = subprocess.run([yosys, "-Q", "-T", "-p", script], capture_output=True, text=True, env=_eda_env())
    full_log = res.stdout + res.stderr
    log_path.write_text(full_log, encoding="utf-8")
    if res.returncode != 0 or not json_path.is_file() or not gate_v_path.is_file():
        raise RuntimeError(
            f"Yosys cmos130 synthesis failed (exit {res.returncode}) for {top}:\n{full_log[-2500:]}"
        )

    netlist_data = json.loads(json_path.read_text(encoding="utf-8"))
    modules = netlist_data.get("modules", {})
    if top not in modules:
        raise RuntimeError(f"Synthesized JSON netlist missing top module {top!r}")

    cells_dict: dict[str, dict[str, Any]] = modules[top].get("cells", {})
    unmapped: list[str] = []
    cell_counts: dict[str, int] = {}
    total_pmos = 0
    total_nmos = 0
    total_mosfets = 0
    total_sites = 0
    active_area_nm2 = 0
    dff_count = 0

    for cname, cinfo in cells_dict.items():
        ctype = str(cinfo.get("type", ""))
        if ctype.startswith("$") or ctype not in SYNTH_CELL_NAMES:
            unmapped.append(f"{cname}:{ctype}")
            continue
        cell_counts[ctype] = cell_counts.get(ctype, 0) + 1
        macro = CELL_LIBRARY[ctype]
        total_pmos += macro.pmos_count
        total_nmos += macro.nmos_count
        total_mosfets += macro.mosfet_count
        total_sites += macro.sites
        active_area_nm2 += macro.area_nm2
        if macro.is_sequential:
            dff_count += 1

    if unmapped:
        raise RuntimeError(
            f"Unmapped or non-cmos130 cells remained after synthesis of {top} "
            f"({len(unmapped)}): {unmapped[:10]}"
        )

    total_cells = sum(cell_counts.values())
    return {
        "top_module": top,
        "file_prefix": prefix,
        "sv_paths": [str(p) for p in sources],
        "netlist_json_path": str(json_path),
        "gate_verilog_path": str(gate_v_path),
        "yosys_log_path": str(log_path),
        "unmapped_cell_count": 0,
        "unmapped_cells": [],
        "cell_counts": dict(sorted(cell_counts.items())),
        "total_cells": total_cells,
        "dff_count": dff_count,
        "comb_cell_count": total_cells - dff_count,
        "total_sites": total_sites,
        "pmos_count": total_pmos,
        "nmos_count": total_nmos,
        "transistor_count": total_mosfets,
        "active_area_nm2": active_area_nm2,
        "active_area_um2": round(active_area_nm2 / 1_000_000.0, 4),
    }


def _extract_ports_from_gate_verilog(gate_src: str, top_module: str) -> list[PortInfo]:
    mod_pattern = re.compile(
        rf"\bmodule\s+{re.escape(top_module)}\s*\([^;]*?\)\s*;(.*?)\bendmodule\b",
        re.DOTALL,
    )
    m = mod_pattern.search(gate_src)
    if not m:
        raise RuntimeError(f"Could not locate module {top_module!r} inside gate-level Verilog")
    body = m.group(1)
    ports: list[PortInfo] = []
    for line in body.splitlines():
        pm = _PORT_DECL_RE.match(line)
        if not pm:
            continue
        direction = pm.group(1)
        msb_s, lsb_s, raw_name = pm.group(2), pm.group(3), pm.group(4)
        pname = raw_name.lstrip("\\")
        if msb_s is not None and lsb_s is not None:
            msb = int(msb_s)
            lsb = int(lsb_s)
            width = abs(msb - lsb) + 1
        else:
            msb = 0
            lsb = 0
            width = 1
        ports.append(PortInfo(name=pname, direction=direction, msb=msb, lsb=lsb, width=width))
    if not ports:
        raise RuntimeError(f"No input/output ports parsed from gate-level module {top_module!r}")
    return ports


def _rename_gate_top_module(gate_src: str, top_module: str, renamed_top: str) -> str:
    pattern = re.compile(rf"(\bmodule\s+){re.escape(top_module)}(\s*\()")
    renamed, count = pattern.subn(rf"\1{renamed_top}\2", gate_src, count=1)
    if count != 1:
        raise RuntimeError(f"Failed to rename gate-level module {top_module!r} -> {renamed_top!r}")
    return renamed


def inject_gate_fault_verilog(
    gate_v_path: str | Path,
    out_path: str | Path,
    *,
    top_module: str | None = None,
) -> dict[str, Any]:
    """Plant a deterministic 1-gate output-cone inversion mutant in a synthesized CMOS gate netlist.

    Locates a standard-cell gate driving an active output wire (preferring non-tie combinational
    gates driving a primary output bit) and inserts a 1-gate `INV_X1` fault on its `.Y(...)` pin.
    """
    src_path = Path(gate_v_path).resolve()
    gate_src = src_path.read_text(encoding="utf-8")

    # Collect output port names to prioritize flipping an observable output-driving gate
    out_names: set[str] = set()
    if top_module is not None:
        for p in _extract_ports_from_gate_verilog(gate_src, top_module):
            if p.direction == "output":
                out_names.add(p.name)

    cell_re = re.compile(
        r"(^\s*(INV_X1|BUF_X1|NAND2_X1|NOR2_X1|NAND3_X1|NOR3_X1|AOI21_X1|OAI21_X1|"
        r"AOI22_X1|OAI22_X1|XOR2_X1|MUX2_X1|DFF_P)\s+(\S+)\s*\(.*?\.(Y|Q)\(\s*([^)]+?)\s*\).*?\)\s*;)",
        re.MULTILINE | re.DOTALL,
    )
    matches = list(cell_re.finditer(gate_src))
    if not matches:
        raise RuntimeError(f"No CMOS cell output `.Y(...)`/`.Q(...)` found in {src_path}")

    chosen = None
    for m in matches:
        y_expr = m.group(5).strip()
        base_sig = y_expr.split("[", 1)[0].strip().lstrip("\\")
        if base_sig in out_names:
            chosen = m
            break
    if chosen is None:
        chosen = matches[-1]

    orig_stmt = chosen.group(1)
    cell_type = chosen.group(2)
    inst_name = chosen.group(3)
    out_pin_name = chosen.group(4)
    orig_y = chosen.group(5).strip()
    orig_y_verilog = f"{orig_y} " if orig_y.startswith("\\") else orig_y
    fault_wire = "__planted_cmos_fault_y"

    # Replace `.Y(orig_y)` / `.Q(orig_y)` inside the chosen cell with `.Y(__planted_cmos_fault_y)` and invert
    y_pin_re = re.compile(r"\." + re.escape(out_pin_name) + r"\(\s*" + re.escape(orig_y) + r"\s*\)")
    mutated_cell_stmt, n_rep = y_pin_re.subn(f".{out_pin_name}({fault_wire})", orig_stmt, count=1)
    if n_rep != 1:
        raise RuntimeError(f"Failed to rewrite `.{out_pin_name}(...)` pin during gate-level fault injection")

    injection = (
        f"  wire {fault_wire};\n"
        f"{mutated_cell_stmt}\n"
        f"  INV_X1 __u_planted_fault_inv (.A({fault_wire}), .Y({orig_y_verilog}));"
    )
    mutated_src = gate_src[: chosen.start(1)] + injection + gate_src[chosen.end(1) :]

    dst = Path(out_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(mutated_src, encoding="utf-8")
    return {
        "mutated_gate_verilog_path": str(dst),
        "target_cell_type": cell_type,
        "target_instance": inst_name,
        "flipped_net": orig_y,
    }


def verify_gate_level_vvp(
    rtl_sv_paths: str | Path | Sequence[str | Path],
    gate_v_path: str | Path,
    top_module: str,
    vectors: Sequence[dict[str, int]],
    *,
    clock_port: str | None = None,
    reset_port: str | None = None,
    reset_active_low: bool = False,
    parameters: dict[str, int | str] | None = None,
    inject_fault: bool = False,
) -> dict[str, Any]:
    """Verify cycle-by-cycle / vector-by-vector equivalence of RTL vs synthesized CMOS gate netlist.

    Renames the gate-level top module to `gate_dut_<top_module>` in an isolated temporary copy so
    both RTL `<top_module>` and `gate_dut_<top_module>` (+ `cmos130_cells.sv`) co-simulate cleanly
    in `iverilog -g2012` / `vvp`.
    """
    rtl_sources = _normalize_sv_paths(rtl_sv_paths)
    gate_path = Path(gate_v_path).resolve()
    if not gate_path.is_file():
        raise FileNotFoundError(f"Gate-level Verilog file not found: {gate_path}")
    top = _validate_ident(top_module, "top_module")
    if not vectors:
        raise ValueError("vectors must contain at least 1 stimulus vector")

    raw_gate_src = gate_path.read_text(encoding="utf-8")
    ports = _extract_ports_from_gate_verilog(raw_gate_src, top)
    in_ports = [p for p in ports if p.direction == "input"]
    out_ports = [p for p in ports if p.direction == "output"]
    if not out_ports:
        raise RuntimeError(f"Module {top!r} has no output ports to compare")

    port_names = {p.name for p in in_ports}
    if clock_port is not None and clock_port not in port_names:
        raise ValueError(f"clock_port {clock_port!r} not found among inputs {sorted(port_names)}")
    if reset_port is not None and reset_port not in port_names:
        raise ValueError(f"reset_port {reset_port!r} not found among inputs {sorted(port_names)}")

    stim_inputs = [p for p in in_ports if p.name != clock_port]
    iverilog = _resolve_tool("iverilog")
    vvp_bin = _resolve_tool("vvp")

    with tempfile.TemporaryDirectory(prefix=f"cmos130_eq_{top}_", dir="/tmp") as tmpdir:
        tmp = Path(tmpdir)
        working_gate_path = gate_path
        fault_detail: dict[str, Any] | None = None
        if inject_fault:
            faulted_raw = tmp / f"{top}.fault_raw.v"
            fault_detail = inject_gate_fault_verilog(gate_path, faulted_raw, top_module=top)
            working_gate_path = faulted_raw

        renamed_top = f"gate_dut_{top}"
        renamed_gate_src = _rename_gate_top_module(
            working_gate_path.read_text(encoding="utf-8"),
            top,
            renamed_top,
        )
        renamed_gate_file = tmp / f"{renamed_top}.v"
        renamed_gate_file.write_text(renamed_gate_src, encoding="utf-8")

        # Write hex stimulus vector table (one row per vector across stim_inputs)
        vec_file = tmp / "stimulus.hex"
        rst_deassert = 1 if reset_active_low else 0
        vec_lines: list[str] = []
        for vec in vectors:
            row_hex: list[str] = []
            for p in stim_inputs:
                if p.name == reset_port and p.name not in vec:
                    raw_val = rst_deassert
                else:
                    raw_val = int(vec.get(p.name, 0))
                mask = (1 << p.width) - 1
                hex_digits = max(1, (p.width + 3) // 4)
                row_hex.append(f"{raw_val & mask:0{hex_digits}x}")
            vec_lines.append(" ".join(row_hex) + "\n")
        vec_file.write_text("".join(vec_lines), encoding="utf-8")

        # Emit dual-DUT equivalence testbench
        tb_lines: list[str] = [
            "`timescale 1ns/1ps",
            "module tb_cmos130_equiv;",
        ]
        if clock_port is not None:
            tb_lines.append(f"  reg in_{clock_port} = 1'b0;")
        for p in stim_inputs:
            rng = f"[{p.width - 1}:0] " if p.width > 1 else ""
            tb_lines.append(f"  reg {rng}in_{p.name} = {p.width}'d0;")
        for p in out_ports:
            rng = f"[{p.width - 1}:0] " if p.width > 1 else ""
            tb_lines.append(f"  wire {rng}rtl_{p.name};")
            tb_lines.append(f"  wire {rng}gate_{p.name};")

        # Parameter overrides on RTL DUT if requested
        if parameters:
            p_assigns = ", ".join(f".{_validate_ident(k, 'param')}({v})" for k, v in parameters.items())
            rtl_hdr = f"  {top} #({p_assigns}) u_rtl ("
        else:
            rtl_hdr = f"  {top} u_rtl ("

        rtl_conns: list[str] = []
        gate_conns: list[str] = []
        for p in in_ports:
            rtl_conns.append(f"    .{p.name}(in_{p.name})")
            gate_conns.append(f"    .{p.name}(in_{p.name})")
        for p in out_ports:
            rtl_conns.append(f"    .{p.name}(rtl_{p.name})")
            gate_conns.append(f"    .{p.name}(gate_{p.name})")

        tb_lines.append(rtl_hdr)
        tb_lines.append(",\n".join(rtl_conns))
        tb_lines.append("  );")

        tb_lines.append(f"  {renamed_top} u_gate (")
        tb_lines.append(",\n".join(gate_conns))
        tb_lines.append("  );")

        tb_lines.extend(
            [
                "  integer fd, status, vec_idx, bit_idx, mismatches, known_checks, first_vec;",
                "  reg [255:0] first_port;",
                "  reg [127:0] first_rtl_val;",
                "  reg [127:0] first_gate_val;",
                "  initial begin",
                "    mismatches = 0;",
                "    known_checks = 0;",
                "    first_vec = -1;",
                '    first_port = "none";',
                "    first_rtl_val = 128'd0;",
                "    first_gate_val = 128'd0;",
            ]
        )

        # If clocked + reset_port is specified, synchronize both RTL and DFF_P netlist with 2 reset edges
        if clock_port is not None and reset_port is not None:
            rst_assert = "1'b0" if reset_active_low else "1'b1"
            rst_idle = "1'b1" if reset_active_low else "1'b0"
            tb_lines.extend(
                [
                    f"    in_{reset_port} = {rst_assert};",
                    f"    in_{clock_port} = 1'b0; #5;",
                    f"    in_{clock_port} = 1'b1; #5;",
                    f"    in_{clock_port} = 1'b0; #5;",
                    f"    in_{clock_port} = 1'b1; #5;",
                    f"    in_{clock_port} = 1'b0; #2;",
                    f"    in_{reset_port} = {rst_idle};",
                ]
            )

        scan_fmt = " ".join("%h" for _ in stim_inputs)
        scan_args = ", ".join(f"in_{p.name}" for p in stim_inputs)
        tb_lines.append(f'    fd = $fopen("{vec_file}", "r");')
        tb_lines.append('    if (fd == 0) begin $display("FATAL: cannot open vec"); $finish(2); end')
        tb_lines.append(f"    for (vec_idx = 0; vec_idx < {len(vectors)}; vec_idx = vec_idx + 1) begin")
        if stim_inputs:
            tb_lines.append(f'      status = $fscanf(fd, "{scan_fmt}", {scan_args});')
            tb_lines.append(
                f'      if (status != {len(stim_inputs)}) begin $display("FATAL: short vec"); $finish(2); end'
            )

        if clock_port is not None:
            tb_lines.extend(
                [
                    "      #4;",
                    f"      in_{clock_port} = 1'b1;",
                    "      #5;",
                    f"      in_{clock_port} = 1'b0;",
                    "      #2;",
                ]
            )
        else:
            tb_lines.append("      #5;")

        for p in out_ports:
            if clock_port is None:
                tb_lines.extend(
                    [
                        "      known_checks = known_checks + 1;",
                        f"      if ((rtl_{p.name} !== gate_{p.name}) || ((^gate_{p.name}) === 1'bx)) begin",
                        "        mismatches = mismatches + 1;",
                        "        if (first_vec < 0) begin",
                        "          first_vec = vec_idx;",
                        f'          first_port = "{p.name}";',
                        f"          first_rtl_val = {{128'd0, rtl_{p.name}}};",
                        f"          first_gate_val = {{128'd0, gate_{p.name}}};",
                        "        end",
                        "      end",
                    ]
                )
            elif p.width == 1:
                tb_lines.extend(
                    [
                        f"      if ((rtl_{p.name} !== 1'bx) && (rtl_{p.name} !== 1'bz)) begin",
                        "        known_checks = known_checks + 1;",
                        f"        if ((rtl_{p.name} !== gate_{p.name}) || (gate_{p.name} === 1'bx) || (gate_{p.name} === 1'bz)) begin",
                        "          mismatches = mismatches + 1;",
                        "          if (first_vec < 0) begin",
                        "            first_vec = vec_idx;",
                        f'            first_port = "{p.name}";',
                        f"            first_rtl_val = {{128'd0, rtl_{p.name}}};",
                        f"            first_gate_val = {{128'd0, gate_{p.name}}};",
                        "          end",
                        "        end",
                        f"      end else if ((gate_{p.name} === 1'bx) || (gate_{p.name} === 1'bz)) begin",
                        "        mismatches = mismatches + 1;",
                        "      end",
                    ]
                )
            else:
                tb_lines.extend(
                    [
                        f"      for (bit_idx = 0; bit_idx < {p.width}; bit_idx = bit_idx + 1) begin",
                        f"        if ((rtl_{p.name}[bit_idx] !== 1'bx) && (rtl_{p.name}[bit_idx] !== 1'bz)) begin",
                        "          known_checks = known_checks + 1;",
                        f"          if ((rtl_{p.name}[bit_idx] !== gate_{p.name}[bit_idx]) || (gate_{p.name}[bit_idx] === 1'bx) || (gate_{p.name}[bit_idx] === 1'bz)) begin",
                        "            mismatches = mismatches + 1;",
                        "            if (first_vec < 0) begin",
                        "              first_vec = vec_idx;",
                        f'              first_port = "{p.name}";',
                        f"              first_rtl_val = {{128'd0, rtl_{p.name}}};",
                        f"              first_gate_val = {{128'd0, gate_{p.name}}};",
                        "            end",
                        "          end",
                        f"        end else if ((gate_{p.name}[bit_idx] === 1'bx) || (gate_{p.name}[bit_idx] === 1'bz)) begin",
                        "          mismatches = mismatches + 1;",
                        "        end",
                        "      end",
                    ]
                )

        tb_lines.extend(
            [
                "    end",
                "    if (known_checks == 0) begin",
                "      mismatches = mismatches + 1;",
                "      first_vec = 0;",
                '      first_port = "all_outputs_uninitialized_x";',
                "    end",
                "    $fclose(fd);",
                '    $display("EQUIV_RESULT vectors=%0d mismatches=%0d first_vec=%0d first_port=%0s rtl_hex=%0h gate_hex=%0h",',
                f"      {len(vectors)}, mismatches, first_vec, first_port, first_rtl_val, first_gate_val);",
                "    $finish(0);",
                "  end",
                "endmodule",
            ]
        )

        tb_file = tmp / "tb_cmos130_equiv.sv"
        tb_file.write_text("\n".join(tb_lines) + "\n", encoding="utf-8")
        vvp_out = tmp / "equiv.vvp"

        compile_cmd = [
            iverilog,
            "-g2012",
            "-s",
            "tb_cmos130_equiv",
            "-o",
            str(vvp_out),
            str(CMOS130_CELLS_SV_PATH),
            *(str(s) for s in rtl_sources),
            str(renamed_gate_file),
            str(tb_file),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, env=_eda_env())
        if comp.returncode != 0:
            raise RuntimeError(
                f"iverilog failed compiling dual RTL/CMOS gate testbench for {top}:\n"
                f"{(comp.stdout + comp.stderr).strip()}"
            )

        sim = subprocess.run([vvp_bin, str(vvp_out)], capture_output=True, text=True, env=_eda_env())
        sim_out = (sim.stdout + sim.stderr).strip()
        if sim.returncode != 0 or "FATAL:" in sim_out:
            raise RuntimeError(f"vvp gate-level equivalence simulation failed for {top}:\n{sim_out}")

    m_res = re.search(
        r"EQUIV_RESULT\s+vectors=(\d+)\s+mismatches=(\d+)\s+first_vec=(-?\d+)\s+"
        r"first_port=(\S+)\s+rtl_hex=([0-9a-fA-FxzXZ]+)\s+gate_hex=([0-9a-fA-FxzXZ]+)",
        sim_out,
    )
    if not m_res:
        raise RuntimeError(f"Missing EQUIV_RESULT summary line in vvp output:\n{sim_out}")

    n_vecs = int(m_res.group(1))
    mismatches = int(m_res.group(2))
    first_vec = int(m_res.group(3))
    first_port = m_res.group(4)
    rtl_hex = m_res.group(5)
    gate_hex = m_res.group(6)

    first_mismatch: dict[str, Any] | None = None
    if mismatches > 0 and first_vec >= 0:
        first_mismatch = {
            "vector_index": first_vec,
            "port": first_port,
            "rtl_hex": f"0x{rtl_hex}",
            "gate_hex": f"0x{gate_hex}",
        }

    return {
        "top_module": top,
        "gate_module": f"gate_dut_{top}",
        "passed": mismatches == 0,
        "mismatches": mismatches,
        "vectors_tested": n_vecs,
        "output_ports": [p.name for p in out_ports],
        "first_mismatch": first_mismatch,
        "fault_injected": bool(inject_fault),
        "fault_detail": fault_detail,
    }
