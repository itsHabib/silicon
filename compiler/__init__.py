"""Silicon Lab M2 Learned Silicon Compiler Package (`compiler/`).

Bridges Specialist Workshop formal baseline proofs (`ast_xray`, `pipeline_ceiling`,
`decision_workshop.tree`), trains quantized Oblivious GBDT ensembles and `K <= 6`
LUT-LogicNets over 8 streaming integer DSP features, and compiles both to
multiplierless SystemVerilog (`decision_core`) verified via `iverilog`/`vvp` & `yosys`.
"""

from __future__ import annotations

from .emit_sv import (
    emit_gbdt_sv,
    emit_logicnet_sv,
    synthesize_sv_yosys,
    verify_compiler_mutants,
    verify_sv_parity_vvp,
)
from .gbdt import GBDT_SCHEMA, HEAD_NAMES, evaluate_gbdt_python, fit_gbdt, normalize_training_row
from .logicnet import LOGICNET_SCHEMA, evaluate_logicnet_python, fit_logicnet
from .workshop_bridge import (
    CLASSICAL_ACTION_ORDER,
    classical_ood_scalar_policy,
    classical_scalar_policy,
    fit_workshop_diagnostic_tree,
    measure_quantization_ceiling,
    scan_escape_hatches,
    workshop_provenance,
    xray_classical_baseline,
)

__all__ = [
    "CLASSICAL_ACTION_ORDER",
    "GBDT_SCHEMA",
    "HEAD_NAMES",
    "LOGICNET_SCHEMA",
    "classical_ood_scalar_policy",
    "classical_scalar_policy",
    "emit_gbdt_sv",
    "emit_logicnet_sv",
    "evaluate_gbdt_python",
    "evaluate_logicnet_python",
    "fit_gbdt",
    "fit_logicnet",
    "fit_workshop_diagnostic_tree",
    "measure_quantization_ceiling",
    "normalize_training_row",
    "scan_escape_hatches",
    "synthesize_sv_yosys",
    "verify_compiler_mutants",
    "verify_sv_parity_vvp",
    "workshop_provenance",
    "xray_classical_baseline",
]
