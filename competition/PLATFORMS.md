# Where we measured Inkling-2-Mini

[Hugging Face Jobs ran the scored benchmark](result.json) on one RTX 6000 PRO. Comparing `98d34008` with `db5cca3f` across seven fitting settings gave a 2.4594x geometric mean speedup. The [CPU preprocessing comparison](result-data-processing.json), the Modal checks below and the Sigma training times do not enter that score.

## Modal: checking other GPUs

We used one H100 and one B200 to check whether the kernels worked beyond the GPU we optimized for. The checks and comparisons used about 0.2 H100 hours and 1.6 B200 hours, around $11 in credits.

- **Kernel tests:** At `857baeeb`, the kernel checks in ten scripts passed on both GPUs. Five scripts on each GPU also reported failures in their FSDP2 checks. We launched without `torchrun`, so the distributed checks lacked the required process environment. We do not count them as passes on Modal.
- **Throughput:** On the B200 we compared the first gate change (`7a47510d`) with the base at six settings. We then compared the layer changes (`857baeeb`) with `ce5d2a72`. At batch size one, the latter comparison gave 1.228x at 1,024 tokens and 1.259x at 8,192 tokens. Neither comparison measures the later grouped matrix kernel, which uses PyTorch's implementation on these GPUs.

### Launcher excerpts

These are excerpts from the Modal launcher, not a standalone job. We omitted checkout and authentication setup, volume names and optional diagnostics. The two functions used the same test script with a different Halo image for each GPU.

```python
@app.function(
    gpu="B200",
    image=modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0"),
    volumes={RESULTS_MOUNT: VOLUME},
    timeout=3 * 3600,
    **RESOURCES,
)
def on_b200(name: str, script: str, settings: dict[str, str]) -> int:
    return _run(name, script, settings)


@app.function(
    gpu="H100",
    image=modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0"),
    volumes={RESULTS_MOUNT: VOLUME},
    timeout=3600,
    **RESOURCES,
)
def on_h100(name: str, script: str, settings: dict[str, str]) -> int:
    return _run(name, script, settings)
```

The local entry point selected the function and passed the comparison settings to the job.

```python
function = {"B200": on_b200, "H100": on_h100}[gpu]
settings = {"BRANCH": branch, "BASE": base, "POINTS": points, "REPEATS": str(repeats), "TESTS": tests}
status = function.remote(name, JOB_SCRIPT.read_text(), settings)
```

The worker called `_save` every ten minutes while the subprocess ran and once more on exit. Committing completed points to a Modal volume let us read them even if the job timed out.

```python
def _save(name: str) -> None:
    if pathlib.Path(KIT_RESULTS).exists():
        shutil.copytree(KIT_RESULTS, f"{RESULTS_MOUNT}/{name}", dirs_exist_ok=True)
        VOLUME.commit()
```

## Lovable: exploring training time and cost

In the [execution timeline](https://inkling-mini-kernels.lovable.app/#where-the-step-s-time-went), switch between 1,024 and 4,096 tokens to see how the idle gaps change. This profile used a reduced model on an RTX 5090, not the scored setup.

The [training chart and calculator](https://inkling-mini-kernels.lovable.app/#what-a-full-training-run-cost) use [294 paired updates](sigma-training.json) from two [Sigma training runs on Modal](https://github.com/abtraore/halo/tree/ft-inkling/competition/ft_inkling). Compare loss by time, then by step. The runs supervised the same number of tokens at every update, but the optimized run finished in 4,066 trainer seconds versus about 11,170 for stock Halo.

The calculator uses the full trainer intervals, including validation, rather than the last plotted update. At $3.39 per GPU hour, that gives $3.83 versus $10.52. These estimates exclude startup, evaluation, storage, CPU and stopped jobs. The original optimized checkout's exact commit was not logged.
