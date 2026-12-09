# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @abtraore
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Inkling-2-Mini's LoRA step ran most of Inkling 2's own layer operations as chains of small torch operations, each a
pass over the activations forward and another backward. This branch runs them on fused kernels. New Triton kernels in
`halo/kernels/` cover the attention residuals, the attention sinks, the L2 clips, the message gates and the static and
dynamic short convolutions. Halo's fused GLU kernel now also runs the experts' softcapped SwiGLU and the attention
output gate, and torch's fused `rms_norm` runs the weightless RMSNorm.

`halo/models/families/inkling2.py` sends each call to its kernel behind one switch per kernel family, on by default. A
call that no kernel covers runs the release's eager path and logs its reason once. The relative-position FlexAttention
(`halo/models/attention/inkling2_relative_flex.py`) gets tiles for SM120, joins the rows' gradients in one copy and
stores its compact relative logits heads first. The GPU tests hold the short convolutions and the sinks to the
release's bits, and the L2 clips wherever no row clips. They hold the message gates and the residuals to an fp64
reference, and the GLU combines to the eager result within rounding.

On a GPU whose compute capability is neither 9.x nor 10.x, such as the RTX 6000 PRO (12.0), torch's bf16 grouped GEMM
copies the offsets to the host and launches one matmul per expert, and Mini's LoRA step makes 288 such calls.
`halo/kernels/grouped_mm.py` now runs them on two Triton kernels, one launch per call with no host sync. Torch's
kernel stays on 9.x and 10.x and for any product torch refuses, and the GPU test holds both kernels to an fp64
product.

The branch keeps its raw-text bake work (`halo/data/pipeline/`) as a second optimization. Under the default
`tokenizer_backend: hf`, the bake encodes through gigatoken wherever gigatoken gives the tokenizer's own ids. Its map
workers take equal shares of the text, and its pack bins rows from their lengths alone.

## Result

On one RTX 6000 PRO, the step-time row `inkling2-mini-sft-lora-1gpu` goes from 1,411.1 to 3,470.3 tokens per second
per GPU, a gain of 2.4594 (+145.94%): the geometric mean of the speedups at the 7 sweep points both commits fit. The
row trains a LoRA of rank 16 on Inkling-2-Mini's attention, 25 steps a launch with seed 42. `compare.py run` measured
3 interleaved repeats a side against base `db5cca3f`, after one discarded warm-up launch a side. Every repeat passed
the kit's checks (finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean), and the peak memory is
lower at every point.

- 1,024 tokens, batch 1: 751.4 to 1,550.8 tokens/s (2.064x).
- 1,024 tokens, batch 8, the largest the base fits: 1,573.0 to 4,264.3 (2.711x).
- 2,048 tokens, batch 1: 1,348.1 to 3,064.5 (2.273x).
- 2,048 tokens, batch 5, the largest the base fits: 1,593.4 to 4,199.7 (2.636x).
- 4,096 tokens, batch 1: 1,603.3 to 4,109.3 (2.563x).
- 4,096 tokens, batch 2, the largest the base fits: 1,660.4 to 4,184.1 (2.520x).
- 8,192 tokens, batch 1, also the largest the base fits: 1,647.8 to 4,142.2 (2.514x).
- 16,384 and 32,768 tokens: out of memory on both commits, so the kit leaves them out.

The kit also measured each part on its own, one Hugging Face Jobs node per commit with one RTX 6000 PRO. Each ran at
batch 1 with 3 repeats a side, and every loss check passed. The commits between 7a47510d and c6e0ff58 change only the
tokenizer path.

| Commit | Measured over | 1,024 tokens | 8,192 tokens |
|---|---|---|---|
| 7a47510d, the softcapped SwiGLU | db5cca3f | 1.031x | 1.193x |
| a693c8a9, the RMSNorm | c6e0ff58 | within noise | 1.138x |
| ce5d2a72, the attention residuals | a693c8a9 | within noise | 1.136x |
| 857baeeb, everything else above | ce5d2a72 | 1.109x | 1.461x |
| the grouped GEMM, as one commit on 7a47510d before it moved onto 857baeeb | 7a47510d | 1.506x | 1.053x |

857baeeb over ce5d2a72 gave 1.228x and 1.259x on one B200 (Modal), where the grouped GEMM keeps torch's kernel. In its
own counted run, whose base rates agree within 0.8% with those of 857baeeb's counted run on the same sweep, 4d83882b
ran 1.08x to 1.72x as fast per point as 857baeeb, the most at 1,024 and 2,048 tokens and batch 1. The residual kernels
lower the peak memory at 8,192 tokens from 84.2 to 76.8 GiB.

The submitted head, 98d34008, follows 4d83882b by three commits. 00c9b225 makes a CPU test skip where Inkling-Small's
tokenizer is not cached. 0a815449 takes the weightless RMSNorms off the Liger specs, whose registry golden lies under
`tests/common`, which a rerun checks from outside, and 98d34008 makes the same torch call from Inkling 2's own
patches. From 2,048 tokens on, the losses and gradient norms of the counted run equal those of 4d83882b's bit for bit.
The counted run of 0a815449, with the value norm back on the release's eager chain, failed the kit's loss_mean check
at 1,024 tokens and batch 8 (0.554% above the base against 0.5% allowed).

The bake's own row, `inkling2-small-data-processing-cpu16`, went from 3,923.4 to 33,978.9 rows per second (8.66x) on
4180d5c4, the last commit of that work. It ran 5 repeats a side on CPUs 0-15 of a Hugging Face Jobs node, and every
check passed (`competition/result-data-processing.json`). It was not rerun on the submitted head. The two tokenizer
commits after 4180d5c4 change the encode only for a tokenizer with an NFC normalizer or Gemma 4's split, which Inkling
2's tokenizer does not have. Inkling-2-Mini ships the same tokenizer files as Inkling-2-Small.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

It needs 1 GPU. On an RTX 6000 PRO one launch at this point takes about 1.6 minutes, and about 4 from empty caches
with the model download, both derived from the counted run. The full comparison is `python
scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base
db5cca3f2f529557a50dc9c76d116469dfbbdb32`, then `compare.py report` on the result directory it names;
`competition/result.json` is that run's record.

## What it builds on

[gigatoken](https://github.com/marcelroed/gigatoken) 0.9 encodes the bake's text, the one entry in `builds_on`. The
kernels were written for this branch on Halo's own dependencies: Triton, PyTorch's FlexAttention and `rms_norm`, and
Halo's fused GLU kernel and `mul_rn` helper.

## Limits

- The kernels serve the Inkling 2 family only, and the step-time gain was measured on Inkling-2-Mini alone. Small runs
  the same modules but was not measured.
- The GLU combines, torch's RMSNorm, the message gates, the residuals and the SM120 attention tiles round differently
  from the release's eager operations, so the kit's loss checks hold the losses within their bands, not bit for bit.
- In the counted run the step-1 loss moved by up to 0.40% of the base's (1,024 tokens, batch 8) against the kit's 1%
  band, and the run's mean loss by up to 0.16% (1,024 tokens, batch 1), 32% of its allowance.
- At 2,048 tokens and batch 5, the step-1 gradient norm that the kit prints without judging is 0.448 on the base and
  0.202 on this branch in all three repeats, and the run's median is 0.166 against 0.170. The other six points agree
  within 3.3%. A diagnostic run (HF job `6b146d1e`) traced it to the base, whose 0.448 is a spike at one step: the
  branch's first commit, the fused softcapped SwiGLU, already reads 0.211 there, every later commit up to 857baeeb
  0.203 to 0.213, and 857baeeb with its six kernel switches off 0.210.
- The kernels compile for SM90, SM100 and SM120 and were tested on an H100, a B200 and an RTX 5090; their FSDP2 checks
  ran on the RTX 5090 only. The grouped GEMM kernels take bf16 only, run only off 9.x and 10.x, and were tested on an
  RTX 5090 and an RTX 6000 PRO. H200, B300 and more than one GPU were not measured.
- On 4d83882b on one RTX 6000 PRO, 93 of the 110 one-GPU rows of `tests/gpu` that reach a grouped GEMM, build a tiny
  MoE model or test Inkling 2's kernels pass, and 15 of the other 17 fail on 857baeeb as well. The last two are
  mistral4's rows of `test_family_packing_isolation.py` (its default attention and `flash_attention_2`), which pass on
  857baeeb. On an RTX 5090, one token's fourth expert in the last MoE layer flips on a bf16 softmax tie, its scores
  3.4e-4 apart alone and tied when packed, and its logits move by 5.2e-2 of their largest against the test's 2e-2 bar.
  On all 168 grouped GEMM calls of that row the kernels' output is within 3.7e-3 of an fp64 product, as torch's is. On
  the RTX 6000 PRO the rows fail `flash_matches_sdpa_on_one_document` instead, which was not traced.
- The grouped GEMM's backward records no graph, so a second derivative through the experts raises on every GPU.
  Nothing in Halo takes one.
- A call that a kernel does not cover runs the release's eager path and logs its reason once: a trained or sharded
  convolution weight, a bias, `seq_idx`, more than 4 taps, or states that are not plain bf16, fp16 or fp32 CUDA
  tensors. The load-time warm-up adds compile time to the model load, which was not measured on its own.
- gigatoken encodes only for tokenizers it reads alike, 39 of the 48 tokenizers in our Hub cache, and compares its ids
  with the tokenizer's on probe texts, not on every text. A rebaked dataset gets a new fingerprint, so a training run
  maps it again even when its rows are the same.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @abtraore, 2026-12-01
