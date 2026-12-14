"""One-command evaluation CLI for ft-inkling Sigma detection rules and general capability checks."""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from competition.ft_inkling.general_eval import (
    GENERAL_SYSTEM_PROMPT,
    aggregate_general_scores,
    get_general_items,
    get_oracle_answer,
    score_general_item,
)
from competition.ft_inkling.generator import generate_scenarios
from competition.ft_inkling.schemas import SYSTEM_PROMPT, format_user_prompt
from competition.ft_inkling.scorer import ScoreResult, aggregate_scores, score_rule

logger = logging.getLogger(__name__)

_RECIPE = Path(__file__).with_name("configs") / "inkling2-mini-sigma-lora.yaml"


def _parse_seeds(raw: str) -> list[int]:
    """Parse a comma-separated list of integer seeds."""
    seeds = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not seeds:
        raise ValueError("At least one integer seed is required.")
    return seeds


def _load_responses_map(path: str) -> dict[tuple[int, str], str]:
    """Load saved JSONL predictions keyed by (seed, item_id)."""
    mapping: dict[tuple[int, str], str] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            seed = int(row["seed"])
            item_id = str(row.get("scenario_id") or row["item_id"])
            mapping[(seed, item_id)] = str(row["raw_output"])
    return mapping


def _mean_std(values: list[float]) -> dict[str, float]:
    """Return mean and sample std across seeds."""
    mean_val = statistics.mean(values) if values else 0.0
    std_val = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean_val, 6), "std": round(std_val, 6)}


def _evaluate_sigma_split(
    split: str,
    *,
    data_seed: int,
    eval_seeds: list[int],
    count: int | None,
    backend: str,
    runner: Any | None,
    responses_map: dict[tuple[int, str], str],
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    output_dir: Path | None,
) -> dict[str, Any]:
    """Run and score one Sigma split (eval or fresh) across all requested evaluation seeds."""
    include_oracle = backend == "oracle"
    scenarios = generate_scenarios(split, seed=data_seed, count=count, include_oracle=include_oracle)
    prompts = [(SYSTEM_PROMPT, format_user_prompt(sc)) for sc in scenarios]

    per_seed_summaries: dict[str, Any] = {}
    for seed in eval_seeds:
        t0 = time.monotonic()
        gen_stats: dict[str, Any] = {}
        if backend == "halo":
            outputs, gen_stats = runner.generate_batch(
                prompts,
                seed=seed,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        elif backend == "oracle":
            fence = "`" * 3
            outputs = [f"{fence}yaml\n{sc['oracle_yaml']}\n{fence}" for sc in scenarios]
        elif backend == "responses":
            outputs = [responses_map.get((seed, sc["scenario_id"]), "") for sc in scenarios]
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        elapsed_s = round(time.monotonic() - t0, 3)
        results: list[ScoreResult] = [score_rule(out, sc) for out, sc in zip(outputs, scenarios, strict=True)]
        agg = aggregate_scores(results)
        per_schema: dict[str, dict[str, float | int]] = {}
        for schema_name in sorted({r.schema for r in results}):
            per_schema[schema_name] = aggregate_scores([r for r in results if r.schema == schema_name])
        per_task_type: dict[str, dict[str, float | int]] = {}
        for ttype in sorted({str(sc.get("task_type") or "author") for sc in scenarios}):
            per_task_type[ttype] = aggregate_scores(
                [r for r, sc in zip(results, scenarios, strict=True) if str(sc.get("task_type") or "author") == ttype]
            )

        per_seed_summaries[str(seed)] = {
            "seed": seed,
            "elapsed_s": elapsed_s,
            "generation_stats": gen_stats,
            "metrics": agg,
            "per_task_type": per_task_type,
            "per_schema": per_schema,
        }

        if output_dir is not None:
            out_path = output_dir / f"{split}_seed{seed}.jsonl"
            with open(out_path, "w", encoding="utf-8") as handle:
                for sc, raw_out, res in zip(scenarios, outputs, results, strict=True):
                    record = {
                        "seed": seed,
                        "split": split,
                        "task_type": sc.get("task_type", "author"),
                        "flaw_kind": sc.get("flaw_kind"),
                        "scenario_id": sc["scenario_id"],
                        "family_id": sc["family_id"],
                        "schema": sc["schema"],
                        "tactic": sc["tactic"],
                        "raw_output": raw_out,
                        "score": res.to_dict(),
                    }
                    handle.write(json.dumps(record) + "\n")

    metric_keys = (
        "valid_yaml_rate",
        "valid_sigma_rate",
        "logsource_match_rate",
        "fields_valid_rate",
        "mean_recall",
        "mean_precision",
        "mean_fpr",
        "mean_f1",
        "strict_pass_rate",
    )
    across_seeds = {
        key: _mean_std([float(per_seed_summaries[str(s)]["metrics"][key]) for s in eval_seeds]) for key in metric_keys
    }
    return {
        "split": split,
        "data_seed": data_seed,
        "num_items": len(scenarios),
        "across_seeds": across_seeds,
        "per_seed": per_seed_summaries,
    }


def _evaluate_general(
    *,
    data_seed: int,
    eval_seeds: list[int],
    count: int | None,
    backend: str,
    runner: Any | None,
    responses_map: dict[tuple[int, str], str],
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    output_dir: Path | None,
) -> dict[str, Any]:
    """Run and score the 4-category general-capability regression check."""
    items = get_general_items(seed=data_seed, count=count)
    prompts = [(GENERAL_SYSTEM_PROMPT, item["prompt"]) for item in items]

    per_seed_summaries: dict[str, Any] = {}
    for seed in eval_seeds:
        t0 = time.monotonic()
        gen_stats: dict[str, Any] = {}
        if backend == "halo":
            outputs, gen_stats = runner.generate_batch(
                prompts,
                seed=seed,
                batch_size=batch_size,
                max_new_tokens=min(max_new_tokens, 1024),
                temperature=temperature,
                top_p=top_p,
            )
        elif backend == "oracle":
            outputs = [get_oracle_answer(item["item_id"]) for item in items]
        elif backend == "responses":
            outputs = [responses_map.get((seed, item["item_id"]), "") for item in items]
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        elapsed_s = round(time.monotonic() - t0, 3)
        results = [score_general_item(out, item) for out, item in zip(outputs, items, strict=True)]
        agg = aggregate_general_scores(results)
        per_seed_summaries[str(seed)] = {
            "seed": seed,
            "elapsed_s": elapsed_s,
            "generation_stats": gen_stats,
            "metrics": agg,
        }

        if output_dir is not None:
            out_path = output_dir / f"general_seed{seed}.jsonl"
            with open(out_path, "w", encoding="utf-8") as handle:
                for item, raw_out, res in zip(items, outputs, results, strict=True):
                    record = {
                        "seed": seed,
                        "split": "general",
                        "item_id": item["item_id"],
                        "category": item["category"],
                        "raw_output": raw_out,
                        "score": res,
                    }
                    handle.write(json.dumps(record) + "\n")

    metric_keys = ("overall_accuracy", "instruction_following", "general_knowledge", "math", "tool_use")
    across_seeds = {
        key: _mean_std([float(per_seed_summaries[str(s)]["metrics"][key]) for s in eval_seeds]) for key in metric_keys
    }
    return {
        "split": "general",
        "data_seed": data_seed,
        "num_items": len(items),
        "across_seeds": across_seeds,
        "per_seed": per_seed_summaries,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ft-inkling evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a base or LoRA-adapted Inkling-2-Mini model on ft-inkling Sigma and general checks."
    )
    recipe = yaml.safe_load(_RECIPE.read_text(encoding="utf-8"))
    parser.set_defaults(base_model=recipe["model_name_or_path"], base_revision=recipe["model_revision"])
    parser.add_argument(
        "--model",
        default=recipe["model_name_or_path"],
        help="HF Hub model/adapter ID or local checkpoint/adapter path.",
    )
    parser.add_argument(
        "--split",
        choices=("eval", "fresh", "general", "all"),
        default="all",
        help="Which evaluation split(s) to run.",
    )
    parser.add_argument(
        "--seeds",
        default="42,43,44",
        help="Comma-separated evaluation sampling seeds (judges rerun 3 seeds).",
    )
    parser.add_argument(
        "--data_seed",
        type=int,
        default=42,
        help="Seed for scenario generation (pass any new integer with --split fresh for unseen items).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Optional item count override per split (default: eval=100, fresh=60, general=60).",
    )
    parser.add_argument("--batch_size", type=int, default=16, help="Generation batch size.")
    parser.add_argument("--max_new_tokens", type=int, default=2048, help="Maximum generated tokens per prompt.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (0.0 for greedy).")
    parser.add_argument("--top_p", type=float, default=0.95, help="Nucleus sampling top_p.")
    parser.add_argument(
        "--backend",
        choices=("halo", "responses", "oracle"),
        default="halo",
        help="Model execution backend: halo (GPU inference), responses (rescore JSONL), or oracle (self-check).",
    )
    parser.add_argument(
        "--responses_file",
        default=None,
        help="Path to JSONL predictions when --backend responses is selected.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory outside the repo to write summary.json and per-seed JSONL outputs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run evaluation and print a structured JSON summary to stdout."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    eval_seeds = _parse_seeds(args.seeds)

    output_dir: Path | None = None
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    responses_map: dict[tuple[int, str], str] = {}
    if args.backend == "responses":
        if not args.responses_file:
            raise ValueError("--responses_file is required when --backend responses is set.")
        responses_map = _load_responses_map(args.responses_file)

    runner: Any | None = None
    if args.backend == "halo":
        # Lazy import because host environments outside the Halo Docker image lack torch/halo.
        from competition.ft_inkling.halo_runner import HaloModelRunner  # noqa: PLC0415

        revision = args.base_revision if args.model == args.base_model else None
        runner = HaloModelRunner(args.model, revision=revision)

    splits_to_run = ["eval", "fresh", "general"] if args.split == "all" else [args.split]
    report: dict[str, Any] = {
        "model": args.model,
        "backend": args.backend,
        "eval_seeds": eval_seeds,
        "data_seed": args.data_seed,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
        },
        "splits": {},
    }

    for sp in splits_to_run:
        if sp in ("eval", "fresh"):
            report["splits"][sp] = _evaluate_sigma_split(
                sp,
                data_seed=args.data_seed,
                eval_seeds=eval_seeds,
                count=args.count,
                backend=args.backend,
                runner=runner,
                responses_map=responses_map,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                output_dir=output_dir,
            )
        else:
            report["splits"][sp] = _evaluate_general(
                data_seed=args.data_seed,
                eval_seeds=eval_seeds,
                count=args.count,
                backend=args.backend,
                runner=runner,
                responses_map=responses_map,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                output_dir=output_dir,
            )

    summary_json = json.dumps(report, indent=2)
    if output_dir is not None:
        (output_dir / "summary.json").write_text(summary_json + "\n", encoding="utf-8")
    sys.stdout.write(summary_json + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
