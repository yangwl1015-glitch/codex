#!/usr/bin/env python3
"""Estimate the minimum GPU VRAM required for a model.

The calculator focuses on the memory required to store model weights.
It can also add a configurable runtime overhead percentage to produce a
more practical recommendation for inference.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass

UNITS = {
    "": 1,
    "K": 1_000,
    "M": 1_000_000,
    "B": 1_000_000_000,
    "T": 1_000_000_000_000,
}

PRECISION_BITS = {
    "fp32": 32,
    "fp16": 16,
    "bf16": 16,
    "int8": 8,
    "int4": 4,
}

BYTES_PER_GIB = 1024 ** 3


@dataclass(frozen=True)
class Estimate:
    parameters: int
    precision: str
    bits_per_parameter: int
    weight_gib: float
    runtime_overhead_percent: float
    recommended_gib: float


def parse_model_size(value: str) -> int:
    """Parse values such as 7B, 13b, 405M, or 123456789 into parameters."""
    text = value.strip().replace(",", "")
    match = re.fullmatch(r"(?i)(\d+(?:\.\d+)?)([KMBT]?)", text)
    if not match:
        raise ValueError(
            f"Invalid model size: {value!r}. Use values such as 7B, 13B, 405M, or 7000000000."
        )

    number = float(match.group(1))
    unit = match.group(2).upper()
    return int(number * UNITS[unit])



def estimate_vram(
    model_size: str,
    precision: str = "fp16",
    runtime_overhead_percent: float = 10.0,
) -> Estimate:
    if precision not in PRECISION_BITS:
        supported = ", ".join(sorted(PRECISION_BITS))
        raise ValueError(f"Unsupported precision: {precision!r}. Choose from: {supported}.")

    if runtime_overhead_percent < 0:
        raise ValueError("Runtime overhead percent must be zero or greater.")

    parameters = parse_model_size(model_size)
    bits_per_parameter = PRECISION_BITS[precision]
    weight_bytes = parameters * bits_per_parameter / 8
    weight_gib = weight_bytes / BYTES_PER_GIB
    recommended_gib = weight_gib * (1 + runtime_overhead_percent / 100)

    return Estimate(
        parameters=parameters,
        precision=precision,
        bits_per_parameter=bits_per_parameter,
        weight_gib=weight_gib,
        runtime_overhead_percent=runtime_overhead_percent,
        recommended_gib=recommended_gib,
    )



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate the minimum GPU VRAM required by a model based on its parameter count and precision."
        )
    )
    parser.add_argument(
        "model_size",
        help="Model size such as 7B, 13B, 405M, or a raw parameter count.",
    )
    parser.add_argument(
        "--precision",
        choices=sorted(PRECISION_BITS),
        default="fp16",
        help="Precision or quantization format used to store weights.",
    )
    parser.add_argument(
        "--runtime-overhead",
        type=float,
        default=10.0,
        help="Extra percentage to reserve for runtime buffers and framework overhead.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the estimate as JSON.",
    )
    return parser



def format_human_readable(result: Estimate) -> str:
    min_whole_gpu = max(1, math.ceil(result.recommended_gib))
    lines = [
        f"Model parameters          : {result.parameters:,}",
        f"Precision                 : {result.precision} ({result.bits_per_parameter} bits/parameter)",
        f"Weight memory only        : {result.weight_gib:.2f} GiB",
        f"Runtime overhead reserved : {result.runtime_overhead_percent:.1f}%",
        f"Recommended minimum VRAM  : {result.recommended_gib:.2f} GiB",
        f"Nearest whole GPU size    : {min_whole_gpu} GiB",
        "",
        "Note: this estimate covers model weights plus optional runtime overhead.",
        "Large context windows, KV cache, batches, adapters, and training states require more VRAM.",
    ]
    return "\n".join(lines)



def format_json(result: Estimate) -> str:
    min_whole_gpu = max(1, math.ceil(result.recommended_gib))
    return (
        "{\n"
        f'  "parameters": {result.parameters},\n'
        f'  "precision": "{result.precision}",\n'
        f'  "bits_per_parameter": {result.bits_per_parameter},\n'
        f'  "weight_gib": {result.weight_gib:.4f},\n'
        f'  "runtime_overhead_percent": {result.runtime_overhead_percent:.1f},\n'
        f'  "recommended_gib": {result.recommended_gib:.4f},\n'
        f'  "nearest_whole_gpu_gib": {min_whole_gpu}\n'
        "}"
    )



def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        result = estimate_vram(
            model_size=args.model_size,
            precision=args.precision,
            runtime_overhead_percent=args.runtime_overhead,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.json:
        print(format_json(result))
    else:
        print(format_human_readable(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
