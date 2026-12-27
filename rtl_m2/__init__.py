"""Zero-Multiplier Streaming SDR RTL Simulation, Parity, Mutation & Yosys Synthesis API (rtl_m2)."""

from .runner import (
    CLASSICAL_CORE_SV,
    RTL_M2_DIR,
    TRACE_FIELDS,
    compile_receiver,
    run_cordic_exhaustive,
    run_rtl_mutants,
    run_vvp_stream,
    synthesize_yosys,
    verify_stream_parity,
)

__all__ = [
    "CLASSICAL_CORE_SV",
    "RTL_M2_DIR",
    "TRACE_FIELDS",
    "compile_receiver",
    "run_cordic_exhaustive",
    "run_rtl_mutants",
    "run_vvp_stream",
    "synthesize_yosys",
    "verify_stream_parity",
]
