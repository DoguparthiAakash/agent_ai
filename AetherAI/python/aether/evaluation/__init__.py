"""Evaluation and benchmarking tools."""

from .benchmark import benchmark_python, benchmark_rust, full_benchmark, quantization_report
from .evaluate import evaluate_model_dir
from .metrics import (
    char_entropy,
    distinct_n,
    generation_report,
    next_token_accuracy,
    perplexity_from_loss,
    repetition_rate,
)

__all__ = [
    "evaluate_model_dir",
    "benchmark_python",
    "benchmark_rust",
    "quantization_report",
    "full_benchmark",
    "perplexity_from_loss",
    "next_token_accuracy",
    "repetition_rate",
    "distinct_n",
    "char_entropy",
    "generation_report",
]
