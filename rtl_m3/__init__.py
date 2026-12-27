"""RTL Verification & Synthesis Runner for Milestone 3 38 kHz IR Cloner (`rtl_m3/`)."""

from .runner_ir import (
    IR_CLASSICAL_CORE_SV,
    IR_CLONER_TOP_SV,
    IR_LOGICNET_CORE_SV,
    IR_TICK_CAPTURE_SV,
    IR_TRACE_FIELDS,
    TB_IR_CLONER_SV,
    compile_ir_cloner,
    run_ir_mutants,
    run_ir_vvp_stream,
    synthesize_ir_yosys,
    verify_ir_stream_parity,
)

__all__ = [
    "IR_CLASSICAL_CORE_SV",
    "IR_CLONER_TOP_SV",
    "IR_LOGICNET_CORE_SV",
    "IR_TICK_CAPTURE_SV",
    "IR_TRACE_FIELDS",
    "TB_IR_CLONER_SV",
    "compile_ir_cloner",
    "run_ir_mutants",
    "run_ir_vvp_stream",
    "synthesize_ir_yosys",
    "verify_ir_stream_parity",
]
