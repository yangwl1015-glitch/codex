# Model VRAM Calculator

A small Python command-line program that estimates the **minimum GPU VRAM** required for a model based on:

- model size / parameter count, and
- weight precision or quantization format.

It reports:

- raw weight memory,
- an optional runtime overhead reserve, and
- a recommended minimum VRAM target.

## Supported precisions

- `fp32`
- `fp16`
- `bf16`
- `int8`
- `int4`

## Usage

```bash
python3 model_vram_calculator.py 7B
python3 model_vram_calculator.py 70B --precision int4
python3 model_vram_calculator.py 13B --precision int8 --runtime-overhead 15
python3 model_vram_calculator.py 405M --json
```

## Example output

```text
Model parameters          : 7,000,000,000
Precision                 : fp16 (16 bits/parameter)
Weight memory only        : 13.04 GiB
Runtime overhead reserved : 10.0%
Recommended minimum VRAM  : 14.34 GiB
Nearest whole GPU size    : 15 GiB
```

## Calculation formula

```text
weight_memory_bytes = parameter_count × bits_per_parameter / 8
weight_memory_gib   = weight_memory_bytes / 1024^3
recommended_gib     = weight_memory_gib × (1 + runtime_overhead_percent / 100)
```

## Notes

This estimator is intentionally conservative about what it includes:

- It primarily models **weights in VRAM**.
- It can reserve extra VRAM for runtime/framework overhead.
- It does **not** fully model KV cache growth, long context windows, large batch sizes, LoRA adapters, or training optimizer states.

That means the actual VRAM needed for serving or training may be higher than the estimate.

## Run tests

```bash
python3 -m unittest discover -s tests
```
