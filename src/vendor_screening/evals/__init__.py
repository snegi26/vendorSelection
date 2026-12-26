"""Evaluation harness and constrained threshold hill climbing."""

from vendor_screening.evals.harness import (
    CalibrationBand,
    CasePrediction,
    EvalReport,
    LabeledVendorCase,
    SourceKind,
    compute_calibration_bands,
    evaluate_variant,
)
from vendor_screening.evals.hill_climbing import (
    DEFAULT_SEARCH_SPACE,
    HillClimbResult,
    HillClimbStep,
    ScoredVendorSample,
    ThresholdParamSpec,
    generate_benchmark_splits,
    hill_climb_thresholds,
    score_samples_with_thresholds,
)

__all__ = [
    "DEFAULT_SEARCH_SPACE",
    "CalibrationBand",
    "CasePrediction",
    "EvalReport",
    "HillClimbResult",
    "HillClimbStep",
    "LabeledVendorCase",
    "ScoredVendorSample",
    "SourceKind",
    "ThresholdParamSpec",
    "compute_calibration_bands",
    "evaluate_variant",
    "generate_benchmark_splits",
    "hill_climb_thresholds",
    "score_samples_with_thresholds",
]
