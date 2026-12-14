# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @abtraore
- Branch of the public fork that holds the final code: opt-inkling
- Redacted agent logs (tar.gz): [shared sessions](https://huggingface.co/datasets/abtraore/halo-agent-trajectories/resolve/0eeaca59f658a65678694a5acead89a55b7f8b21/shared.tar.gz) and [kernel optimization sessions](https://huggingface.co/datasets/abtraore/halo-agent-trajectories/resolve/0eeaca59f658a65678694a5acead89a55b7f8b21/opt-inkling.tar.gz)

## What changed and why

Inkling-2-Mini repeatedly reads the same activations and waits for the CPU to dispatch work to individual
experts. We fused gates, normalization, attention residuals, clips, sinks and short convolutions, and reduced
copying in relative attention. On the RTX 6000 PRO, grouped Triton kernels now dispatch the experts' matrix
products in one launch per call without a host sync. Unsupported calls keep the original implementation.

## Result

On one RTX 6000 PRO, the geometric mean rose from **1,411.1 to 3,470.3 tokens/s/GPU (2.4594x)** across
seven distinct settings. This measures LoRA training steps, not the cost or duration of a whole job.
[The reference run](result.json) compared base `db5cca3f` with measured revision `98d34008`, not the later
submission commit. It used 25 steps per launch, seed 42 and three interleaved repeats per side after warm-up.
All checks passed and peak allocated memory fell at every fitting setting. At 8,192 tokens the largest batch
was one, so both labels describe the same setting. Neither revision fit 16,384 or 32,768 tokens.

In a separate [Sigma training comparison](sigma-training.json), two epochs took about 11,170 seconds on stock Halo
and 4,066 on our optimized checkout (exact revision not logged). That estimates GPU time at $10.52 versus $3.83.
This pair of runs is outside the reference score and does not establish equivalent model quality.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

That measures one setting. For the sweep, run `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`, then use `compare.py report` on its output directory.
Hugging Face Jobs ran the counted benchmark. See the [Modal launcher excerpts and interactive Lovable figures](PLATFORMS.md) for the separate H100 and B200 checks and the Sigma training comparison.

## What it builds on

The kernels extend Halo's Triton and PyTorch paths. [gigatoken](https://github.com/marcelroed/gigatoken) speeds up
compatible tokenizers in a separate [CPU preparation benchmark](result-data-processing.json). Its 8.66x result
used Inkling-2-Small at `4180d5c4`, was not rerun on the measured GPU revision and is excluded from the step gain.

## Limits

Rounding differs from the base. An earlier revision, `0a815449`, failed a mean-loss check. The kit reports but
does not judge the first-step gradient norm, which changed from 0.448 to 0.202 at 2,048 tokens and batch five.
The wider GPU suite passed 93 of 110 cases on `4d83882b`. Fifteen failures also occurred on `857baeeb`, but two
Mistral 4 packing failures were new. We did not rerun the full suite on `98d34008`. The grouped backward does
not support second derivatives. We did not measure multi-GPU scaling or Small training throughput.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @abtraore, 2026-12-01
