# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, baseten, nebius, white-circle
- Team lead: @abtraore
- Branch of the public fork that holds the final code: ft-inkling
- Redacted agent logs (tar.gz): [shared sessions](https://huggingface.co/datasets/abtraore/halo-agent-trajectories/resolve/0eeaca59f658a65678694a5acead89a55b7f8b21/shared.tar.gz) and [Sigma fine-tuning sessions](https://huggingface.co/datasets/abtraore/halo-agent-trajectories/resolve/0eeaca59f658a65678694a5acead89a55b7f8b21/ft-inkling.tar.gz)

## What changed and why

Inkling-Sigma writes a detection rule from a brief or repairs a noisy rule. The scorer parses the YAML, checks the requested log source and fields, compiles the rule with pySigma and replays it in SQLite. The scorer tests each rule on events withheld from the prompt. I trained an attention LoRA on 2,827 authoring, 3,427 repair and 1,650 general examples. I chose the first epoch checkpoint using local evaluation to limit the drop on general questions.

## Result

A strict pass requires at least one true positive and no missed events or false alerts. Each sampling seed (42, 43, 44) repeats the same 100 standard, 60 fresh-family and 60 general items at data seed 42. Batch size 16, temperature 0.2, top-p 0.95, up to 2048 new tokens for Sigma and 1024 for general questions.

| Metric | Base | Adapter |
|---|---:|---:|
| Standard Sigma strict passes | 254/300 | 284/300 |
| Standard mean F1 | 0.8635 | 0.9759 |
| Fresh-family strict passes | 135/180 | 165/180 |
| Fresh-family mean F1 | 0.7679 | 0.9265 |
| Local general answers correct | 176/180 | 173/180 |

[Per-seed results and case ID hashes](ft_inkling_results.json) / [Training log and recipe](ft_inkling_training.json) / [Teacher counts and Modal launcher excerpts](ft_inkling/README.md)

## How to reproduce

```bash
python3 competition/ft_inkling/run_train.py
```

Run from the checkout root in the Halo 1.3.0 Blackwell image on one RTX 6000 PRO. Our optimized checkout took 4,066 seconds for both epochs (exact commit not recorded). The command restores a masked UltraChat span and checks the full input hash. It uses standard kernels with Halo's [segmented-turn fix](https://github.com/whitecircle/halo/commit/dbfe106a552e509cf50cfe4808d459b47b877d0a) backported to train on both reasoning and answers. CPU replay matched token counts at all 294 updates. We did not time this exact checkout end to end. Keep the two-epoch cosine schedule (packed length 4096, batch 2, accumulation 8) and select `checkpoint-147`.

Run `finetune.eval_command` from [the manifest](submission.yaml) with `--model thinkingmachines/Inkling-2-Mini` for the base and `--model abtraore/inkling-2-mini-sigma-lora` for the adapter. Check the adapter against `extra.adapter_revision` first: the command uses the default revision.

## What it builds on

[Halo](https://github.com/whitecircle/halo), [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [pySigma](https://github.com/SigmaHQ/pySigma), [SQLite backend](https://github.com/SigmaHQ/pySigma-backend-sqlite), [ARC](https://huggingface.co/datasets/allenai/ai2_arc), [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k). Teacher models are in `finetune.generated_with`.

## Limits

These are synthetic logs. A rule can pass on the example account and fail on another account. White Circle audited account scope after training, not as a reward. Its revised policy caught only one of seven scope errors on answers held out of policy calibration. General accuracy declined. The organizer's unseen cases may behave differently.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @abtraore, 2026-12-01
