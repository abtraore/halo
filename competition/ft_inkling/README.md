# Inkling-Sigma: from teacher answers to a trained adapter

[Interactive replay](https://inkling-sigma-fieldnotes.lovable.app/) / [Training data](https://huggingface.co/datasets/abtraore/ft-inkling-sigma-sft) / [First-epoch adapter](https://huggingface.co/abtraore/inkling-2-mini-sigma-lora) / [Reproduction commands](../submission.yaml)

## What the teachers contributed

Of the 6,254 Sigma answers in `train.jsonl`, 970 passed only after the teacher received feedback from the verifier. For example, a rule could parse correctly but raise an alert on the wrong account. The next request included the failed answer and a description of what went wrong.

| Answer provider | Teacher | In `train.jsonl` | Of those, passed after feedback | In `val.jsonl` |
| --- | --- | ---: | ---: | ---: |
| Nebius Token Factory | GLM-5.4 and Kimi-K3.1-Pro | 3,335 | 461 | 184 |
| Baseten | GLM-5.4 | 1,673 | 360 | 83 |
| Mistral | Mistral Large 4 | 1,246 | 149 | 64 |
| **Total** | | **6,254** | **970** | **331** |

These are retained answers, not API calls or provider success rates. Nebius supplied 1,826 GLM and 1,509 Kimi answers in the training file. The [dataset card](https://huggingface.co/datasets/abtraore/ft-inkling-sigma-sft#sources-and-transformations) breaks down both files by model. To count retries, we matched each retained row to its generation record by scenario ID, provider, model and messages. The [builder records a retry](build_dataset.py#L193-L244) when an answer passes after an earlier attempt. The public rows contain the accepted conversation, not the rejected attempts or retry flag.

**Scenario generation was separate.** Nebius GLM supplied 354 accepted scenarios, Baseten Kimi supplied 172 and Mistral supplied 253. A scenario describes a task, not the answer to it. Do not add these counts to the table.

- [Scenario requests](synthesize_scenarios.py#L1629-L1655) and [answer requests](build_dataset.py#L183-L207) use the same [provider client](synthesize_scenarios.py#L1202-L1247).
- [Replay and acceptance](scorer.py#L196-L311) require valid rules and fields, the right log source, successful execution, at least one true positive, no misses and no false alarms on the supplied events.
- The [builder](build_dataset.py#L389-L424) removes duplicate prompts and records the answer source. The 3,427 repair tasks in the training file ask the model to fix a supplied rule. That is different from retrying a teacher answer during generation.

## What ran on Modal

We added 1,650 general conversations to the 6,254 Sigma answers. Halo split those 7,904 rows into 7,508 training and 396 internal validation rows. The 331 builder validation rows in the table were not used to compute training loss.

The [measured run](../ft_inkling_training.json) used one RTX PRO 6000, seed 42, attention LoRA rank 16 and alpha 32, packed length 4,096, batch size two and eight accumulation steps. The learning rate warmed up for 16 updates to 0.00005 and followed a two-epoch cosine schedule. We trained for 294 updates and selected `checkpoint-147` after reviewing evaluation results. Keep the full [schedule](configs/inkling2-mini-sigma-lora.yaml) when reproducing it.

### Launcher excerpts

These excerpts show the calls used for the runs. They omit local paths, authentication, volume setup and job bodies. They are not standalone launchers. Use [run_train.py](run_train.py) for the published recipe.

The optimized run mounted our Halo checkout over the Blackwell image. The launcher passed the run's settings explicitly rather than relying on its defaults.

```python
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .add_local_dir(str(LOCAL_OPT_HALO_DIR), remote_path="/workspace/halo")
    .add_local_dir(str(LOCAL_OPT_SCRIPTS_DIR), remote_path="/workspace/scripts")
    .add_local_dir(str(LOCAL_FT_DIR), remote_path="/workspace/competition/ft_inkling")
)
```

```python
call = train_sft_remote.spawn(
    run_name=run_name,
    dataset_path=dataset_path,
    base_config=base_config,
    seed=seed,
    learning_rate=learning_rate,
    num_train_epochs=num_train_epochs,
    lora_r=lora_r,
    lora_alpha=lora_alpha,
    max_length=max_length,
    per_device_train_batch_size=per_device_train_batch_size,
    gradient_accumulation_steps=gradient_accumulation_steps,
)
```

For the stock comparison we applied the upstream `db5cca3f` training sources to the same image, checked the recipe and input hashes, and checked the supervised token counts at startup. The launcher validated the source changes before dispatch:

```python
check_overlay(changes)
call = train.spawn(changes)
```

Stock Halo took about 11,170 trainer seconds versus 4,066 for the optimized checkout. The [paired measurements](https://github.com/abtraore/halo/blob/opt-inkling/competition/sigma-training.json) cover all 294 updates. The optimized checkout's exact commit was not logged. The published recipe uses standard kernels with a segmented-turn fix. We verified its token counts on CPU, not its end-to-end runtime.

Evaluation jobs invoked [run_eval.sh](run_eval.sh) separately from training. They used sampling seeds 42, 43 and 44 on the same cases, with data seed 42. The [per-seed results](../ft_inkling_results.json) count repeated attempts, not independent test cases.

```python
call = run_eval_remote.spawn(
    run_name=run_name,
    model=model,
    split=split,
    seeds=seeds,
    data_seed=data_seed,
    count=count,
    batch_size=batch_size,
    max_new_tokens=max_new_tokens,
    temperature=temperature,
    top_p=top_p,
)
```

## Independent White Circle audit

White Circle reviewed 12 calibration answers once and 12 comparison answers twice, for 36 verdicts. The revised policy caught one of seven account-scope errors. The [audit results](../ft_inkling_results.json#L258-L327) concern training families, not an unseen benchmark. The verdicts were neither a training reward nor part of the replay score.
