"""Multi-teacher Sigma SFT dataset builder with pySigma verification, compact reasoning, and preference pairs."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from competition.ft_inkling.check_contamination import audit_dataset, scan_text_for_secrets_and_pii
from competition.ft_inkling.generator import generate_scenarios
from competition.ft_inkling.repair_tasks import build_repair_variant
from competition.ft_inkling.schemas import SCHEMAS, SYSTEM_PROMPT, format_user_prompt
from competition.ft_inkling.scorer import ScoreResult, score_rule
from competition.ft_inkling.synthesize_scenarios import (
    PROVIDER_ENDPOINTS as _BASE_ENDPOINTS,
)
from competition.ft_inkling.synthesize_scenarios import (
    call_chat_api,
    load_api_key,
)

logger = logging.getLogger(__name__)

PROVIDER_ENDPOINTS: dict[str, tuple[str, str]] = {
    **_BASE_ENDPOINTS,
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}


def _resolve_api_key(provider: str, env_file: str | None) -> str:
    """Resolve provider API key from env_file or environment without printing secrets."""
    if provider in _BASE_ENDPOINTS:
        return load_api_key(provider, env_file)
    _, env_name = PROVIDER_ENDPOINTS[provider]
    if env_file:
        for raw_line in Path(env_file).read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == env_name and v.strip():
                    return v.strip()
    val = os.environ.get(env_name, "").strip()
    if not val:
        raise RuntimeError(f"Environment variable {env_name} is not set for provider {provider}.")
    return val


def _build_repair_feedback(res: ScoreResult) -> str:
    """Create non-leaking verifier feedback from a failed ScoreResult for teacher retry."""
    issues: list[str] = []
    if not res.valid_yaml:
        issues.append(f"Invalid YAML ({res.error}).")
    elif not res.fields_valid:
        issues.append(f"Invalid field usage ({res.error}). Use only fields listed in the prompt.")
    elif not res.logsource_match:
        issues.append("The logsource product/category/service did not match the required logsource exactly.")
    elif not res.executed_ok:
        issues.append(f"Rule failed compilation or execution ({res.error}).")
    else:
        if res.fn > 0:
            issues.append(
                f"Missed {res.fn} of {res.tp + res.fn} attack events (recall={res.recall:.2f}). "
                "Ensure every described attack variant and flag spelling is matched."
            )
        if res.fp > 0:
            issues.append(
                f"Triggered {res.fp} false positives on benign or excluded events (fpr={res.fpr:.2f}). "
                "Add or tighten the required exclusions and filters."
            )
    return (
        "Your previous Sigma rule did not pass verification:\n"
        + "\n".join(f"- {item}" for item in issues)
        + "\nUse a valid Sigma status (stable, test, or experimental), avoid duplicate YAML keys (use |all or "
        "separate selections), and output only the corrected Sigma rule inside a single ```yaml code block."
    )


def _format_clean_assistant(extracted_yaml: str) -> str:
    """Wrap verified Sigma YAML in a clean standard ```yaml fenced block."""
    fence = "`" * 3
    return f"{fence}yaml\n{extracted_yaml.strip()}\n{fence}"


def build_compact_reasoning(extracted_yaml: str, scenario: dict[str, Any]) -> str:
    """Build a crisp 3-bullet structured reasoning plan (~60 to 80 tokens) faithful to the verified rule."""
    doc = yaml.safe_load(extracted_yaml)
    schema = SCHEMAS[scenario["schema"]]
    ls_parts = [f"product={schema.product}"]
    if schema.category:
        ls_parts.append(f"category={schema.category}")
    if schema.service:
        ls_parts.append(f"service={schema.service}")

    det = doc.get("detection") if isinstance(doc, dict) else {}
    if not isinstance(det, dict):
        det = {}

    sel_names: list[str] = []
    filter_names: list[str] = []
    fields_used: set[str] = set()
    modifiers_used: set[str] = set()
    for block_name, block in det.items():
        if block_name == "condition":
            continue
        if str(block_name).startswith(("filter", "excl")):
            filter_names.append(str(block_name))
        else:
            sel_names.append(str(block_name))
        items = block if isinstance(block, list) else [block]
        for entry in items:
            if isinstance(entry, dict):
                for raw_key in entry:
                    parts = str(raw_key).split("|")
                    fields_used.add(parts[0])
                    for mod in parts[1:]:
                        modifiers_used.add(f"|{mod}")

    condition = str(det.get("condition") or "selection").strip()
    status = str((doc or {}).get("status") or "test").strip()
    task_type = str(scenario.get("task_type") or "author")
    action = f"repair ({scenario.get('flaw_kind') or 'rule fix'})" if task_type == "repair" else "author new rule"
    mod_str = ", ".join(sorted(modifiers_used)) if modifiers_used else "exact match"
    filt_str = ", ".join(filter_names) if filter_names else "none"
    sel_str = ", ".join(sel_names) if sel_names else "selection"

    return (
        f"1. Task & logsource: {action}; {', '.join(ls_parts)}; fields: {', '.join(sorted(fields_used))}.\n"
        f"2. Detection blocks: {sel_str} using modifiers ({mod_str}) to cover all attack variants.\n"
        f"3. Exclusions & validation: filters ({filt_str}); condition `{condition}`; status `{status}`."
    )


def _generate_one_row(
    scenario: dict[str, Any],
    *,
    provider: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
    max_repairs: int,
    compact_reasoning: bool,
) -> dict[str, Any]:
    """Generate and verify one Sigma rule example; captures failed attempts as preference pairs."""
    user_prompt = format_user_prompt(scenario)
    if provider == "oracle":
        raw = _format_clean_assistant(scenario["oracle_yaml"])
        res = score_rule(raw, scenario)
        clean_content = _format_clean_assistant(res.extracted_yaml or "")
        asst_msg: dict[str, Any] = {"role": "assistant", "content": clean_content}
        if compact_reasoning and res.strict_pass and res.extracted_yaml:
            asst_msg["reasoning_content"] = build_compact_reasoning(res.extracted_yaml, scenario)
        return {
            "scenario_id": scenario["scenario_id"],
            "task_type": scenario.get("task_type", "author"),
            "flaw_kind": scenario.get("flaw_kind"),
            "family_id": scenario["family_id"],
            "schema": scenario["schema"],
            "tactic": scenario["tactic"],
            "passed": res.strict_pass,
            "repaired": False,
            "provider": "oracle",
            "model": "oracle",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                asst_msg,
            ],
            "rejected_attempts": [],
            "score": res.to_dict(),
        }

    url, _ = PROVIDER_ENDPOINTS[provider]
    base_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    conversation = list(base_messages)
    rejected_attempts: list[dict[str, Any]] = []
    repaired = False
    res: ScoreResult | None = None

    for attempt_idx in range(1 + max(0, max_repairs)):
        temp = temperature if attempt_idx == 0 else max(0.1, temperature - 0.1 * attempt_idx)
        raw = call_chat_api(
            url=url,
            api_key=api_key,
            model=model,
            messages=conversation,
            temperature=temp,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        res = score_rule(raw, scenario)
        if res.strict_pass:
            repaired = attempt_idx > 0
            break
        if raw.strip():
            rejected_attempts.append(
                {
                    "attempt": attempt_idx,
                    "content": raw.strip(),
                    "f1": res.f1,
                    "error": res.error,
                    "tp": res.tp,
                    "fp": res.fp,
                    "fn": res.fn,
                }
            )
        if attempt_idx < max_repairs:
            conversation = [
                *base_messages,
                {"role": "assistant", "content": raw},
                {"role": "user", "content": _build_repair_feedback(res)},
            ]

    assert res is not None
    clean_content = _format_clean_assistant(res.extracted_yaml or "") if res.strict_pass else ""
    asst_msg = {"role": "assistant", "content": clean_content}
    if compact_reasoning and res.strict_pass and res.extracted_yaml:
        asst_msg["reasoning_content"] = build_compact_reasoning(res.extracted_yaml, scenario)

    return {
        "scenario_id": scenario["scenario_id"],
        "task_type": scenario.get("task_type", "author"),
        "flaw_kind": scenario.get("flaw_kind"),
        "family_id": scenario["family_id"],
        "schema": scenario["schema"],
        "tactic": scenario["tactic"],
        "passed": res.strict_pass,
        "repaired": repaired,
        "provider": provider,
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            asst_msg,
        ],
        "rejected_attempts": rejected_attempts,
        "score": res.to_dict(),
    }


def _expand_synthesized_scenarios(
    jsonl_paths: list[str],
    *,
    repairs_per_synth: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Load verified synthesized scenarios and expand each into Authoring + Tuning/Repair tasks."""
    rng = random.Random(seed + 777)
    expanded: list[dict[str, Any]] = []
    for path_str in jsonl_paths:
        with open(path_str, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                base = json.loads(line)
                base_id = str(base["scenario_id"])
                oracle_yaml = str(base["oracle_yaml"])
                triage_samples = base["triage_samples"]
                author_sc = {
                    "scenario_id": f"{base_id}-author",
                    "split": "train",
                    "task_type": "author",
                    "family_id": base["family_id"],
                    "tactic": base["tactic"],
                    "schema": base["schema"],
                    "title": base["title"],
                    "description": base["description"],
                    "requirements": list(base.get("requirements") or []),
                    "triage_samples": triage_samples,
                    "events": base["events"],
                    "oracle_yaml": oracle_yaml,
                }
                expanded.append(author_sc)
                seen_broken: set[str] = set()
                for r_idx in range(repairs_per_synth):
                    repair_info = build_repair_variant(oracle_yaml, author_sc, triage_samples, rng)
                    broken = repair_info["broken_yaml"].strip()
                    if broken in seen_broken:
                        continue
                    seen_broken.add(broken)
                    expanded.append(
                        {
                            **author_sc,
                            "scenario_id": f"{base_id}-repair{r_idx}",
                            "task_type": "repair",
                            "broken_yaml": broken,
                            "flaw_kind": repair_info["flaw_kind"],
                            "flaw_summary": repair_info["flaw_summary"],
                        }
                    )
    return expanded


def _load_general_jsonl(path: str, max_rows: int, seed: int) -> list[dict[str, Any]]:
    """Load clean messages-formatted general instruction rows preserving reasoning_content."""
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            msgs = item.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            joined = "\n".join(str(m.get("content") or "") for m in msgs)
            if scan_text_for_secrets_and_pii(joined):
                continue
            clean_msgs = []
            for m in msgs:
                entry = {"role": str(m["role"]), "content": str(m["content"])}
                if m.get("reasoning_content"):
                    entry["reasoning_content"] = str(m["reasoning_content"])
                clean_msgs.append(entry)
            rows.append(
                {
                    "id": str(item.get("id") or f"general-{idx:05d}"),
                    "source": str(item.get("source") or "general_mix"),
                    "messages": clean_msgs,
                }
            )
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:max_rows]


def _extract_preference_pairs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert verified records that had rejected attempts into Halo SMPO/DPO preference pairs."""
    pairs: list[dict[str, Any]] = []
    for rec in records:
        if not rec.get("passed"):
            continue
        rejected_list = rec.get("rejected_attempts") or []
        if not rejected_list:
            continue
        msgs = rec["messages"]
        prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
        chosen_msg = next((m for m in msgs if m["role"] == "assistant"), None)
        if not chosen_msg or not chosen_msg.get("content"):
            continue
        # Pick the highest-F1 failed attempt (hardest negative) for sharpest preference signal.
        hardest = max(rejected_list, key=lambda a: float(a.get("f1", 0.0)))
        pairs.append(
            {
                "id": f"pref-{rec['scenario_id']}",
                "scenario_id": rec["scenario_id"],
                "task_type": rec.get("task_type", "author"),
                "schema": rec["schema"],
                "provider": rec["provider"],
                "model": rec["model"],
                "prompt": prompt_msgs,
                "chosen": [chosen_msg],
                "rejected": [{"role": "assistant", "content": hardest["content"]}],
                "rejected_f1": hardest.get("f1", 0.0),
                "rejected_error": hardest.get("error"),
            }
        )
    return pairs


def _write_final_bundle(
    records: list[dict[str, Any]],
    *,
    out_dir: Path,
    seed: int,
    val_fraction: float,
    general_jsonl: str | None,
    general_ratio: float,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Deduplicate verified records, blend general mix, audit, and write train/val/preferences JSONL."""
    verified_sigma_rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    repaired_count = 0
    for rec in records:
        if not rec.get("passed"):
            continue
        user_text = next((m["content"] for m in rec["messages"] if m["role"] == "user"), "")
        norm = user_text.strip().lower()
        if not norm or norm in seen_prompts:
            continue
        seen_prompts.add(norm)
        if rec.get("repaired"):
            repaired_count += 1
        verified_sigma_rows.append(
            {
                "id": rec["scenario_id"],
                "source": f"sigma:{rec['provider']}:{rec['model']}",
                "task_type": rec.get("task_type", "author"),
                "family_id": rec["family_id"],
                "schema": rec["schema"],
                "tactic": rec["tactic"],
                "messages": rec["messages"],
            }
        )

    rng = random.Random(seed + 1000)
    rng.shuffle(verified_sigma_rows)
    n_val = max(1, int(round(len(verified_sigma_rows) * val_fraction))) if len(verified_sigma_rows) > 10 else 0
    val_rows = verified_sigma_rows[:n_val]
    train_sigma_rows = verified_sigma_rows[n_val:]

    general_rows: list[dict[str, Any]] = []
    if general_jsonl and train_sigma_rows and general_ratio > 0.0:
        target_general = int(round(len(train_sigma_rows) * general_ratio / max(1e-6, 1.0 - general_ratio)))
        for grow in _load_general_jsonl(general_jsonl, target_general, seed=seed + 2000):
            general_rows.append(
                {
                    "id": grow["id"],
                    "source": grow["source"],
                    "task_type": "general",
                    "family_id": "general",
                    "schema": "general",
                    "tactic": "general",
                    "messages": grow["messages"],
                }
            )

    train_rows = train_sigma_rows + general_rows
    rng.shuffle(train_rows)

    pref_pairs = _extract_preference_pairs(records)
    audit = audit_dataset(train_rows + val_rows)
    dropped_by_audit = 0
    if not audit["clean"]:
        bad_ids: set[str] = set()
        for key in ("exact_hits_sample", "ngram_hits_sample", "ast_hits_sample", "secret_hits_sample"):
            for hit in audit.get(key) or []:
                bad_ids.add(str(hit["row_id"]))
        if bad_ids:
            before = len(train_rows) + len(val_rows)
            train_rows = [r for r in train_rows if str(r["id"]) not in bad_ids]
            val_rows = [r for r in val_rows if str(r["id"]) not in bad_ids]
            verified_sigma_rows = [r for r in verified_sigma_rows if str(r["id"]) not in bad_ids]
            train_sigma_rows = [r for r in train_sigma_rows if str(r["id"]) not in bad_ids]
            pref_pairs = [p for p in pref_pairs if str(p["scenario_id"]) not in bad_ids]
            dropped_by_audit = before - (len(train_rows) + len(val_rows))
            audit = audit_dataset(train_rows + val_rows)

    with open(out_dir / "train.jsonl", "w", encoding="utf-8") as handle:
        for row in train_rows:
            handle.write(json.dumps(row) + "\n")
    with open(out_dir / "val.jsonl", "w", encoding="utf-8") as handle:
        for row in val_rows:
            handle.write(json.dumps(row) + "\n")
    with open(out_dir / "preferences.jsonl", "w", encoding="utf-8") as handle:
        for pair in pref_pairs:
            handle.write(json.dumps(pair) + "\n")

    by_task = {
        "author": sum(1 for r in verified_sigma_rows if r.get("task_type") == "author"),
        "repair": sum(1 for r in verified_sigma_rows if r.get("task_type") == "repair"),
    }
    by_provider: dict[str, int] = {}
    for r in verified_sigma_rows:
        src = str(r.get("source") or "unknown")
        by_provider[src] = by_provider.get(src, 0) + 1

    manifest = {
        **meta,
        "dropped_by_audit": dropped_by_audit,
        "verified_sigma": len(verified_sigma_rows),
        "verified_by_task_type": by_task,
        "verified_by_source": by_provider,
        "verified_repaired": repaired_count,
        "preference_pairs": len(pref_pairs),
        "train_sigma_rows": len(train_sigma_rows),
        "train_general_rows": len(general_rows),
        "train_total_rows": len(train_rows),
        "val_rows": len(val_rows),
        "audit": audit,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for multi-teacher dataset generation or shard combining."""
    parser = argparse.ArgumentParser(description="Generate pySigma-verified Sigma SFT dataset for ft-inkling.")
    parser.add_argument(
        "--provider",
        choices=("nebius", "openrouter", "mistral", "baseten", "oracle", "combine"),
        required=True,
        help="Teacher API provider, 'oracle' for offline self-check, or 'combine' to merge shard directories.",
    )
    parser.add_argument("--model", default="combine", help="Teacher model ID for the chosen provider.")
    parser.add_argument("--env_file", default=None, help="Optional KEY=VALUE env file holding API keys.")
    parser.add_argument(
        "--scenarios_jsonl",
        nargs="*",
        default=None,
        help="Optional synthesized scenario JSONL file(s) from synthesize_scenarios.py.",
    )
    parser.add_argument(
        "--repairs_per_synth",
        type=int,
        default=2,
        help="Number of distinct Tuning/Repair tasks generated per synthesized scenario.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=2400,
        help="Number of parametric generator.py train scenarios to include (0 to use only --scenarios_jsonl).",
    )
    parser.add_argument("--start_index", type=int, default=0, help="Start offset into the deduplicated scenario list.")
    parser.add_argument("--limit", type=int, default=0, help="Max scenarios to process from start_index (0 = all).")
    parser.add_argument("--seed", type=int, default=42, help="Seed for train scenario generation.")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent teacher API workers.")
    parser.add_argument("--temperature", type=float, default=0.3, help="Teacher sampling temperature.")
    parser.add_argument("--max_tokens", type=int, default=2048, help="Teacher max completion tokens.")
    parser.add_argument("--reasoning_effort", default=None, help="Optional reasoning_effort (e.g. 'low').")
    parser.add_argument("--max_repairs", type=int, default=2, help="Verifier repair retries per scenario.")
    parser.add_argument("--no_repair", action="store_true", help="Disable verifier repair retries.")
    parser.add_argument(
        "--no_compact_reasoning",
        action="store_true",
        help="Omit compact 3-bullet reasoning_content on Sigma assistant turns.",
    )
    parser.add_argument(
        "--combine_dirs",
        nargs="*",
        default=None,
        help="Shard output directories containing raw_attempts.jsonl when --provider combine is used.",
    )
    parser.add_argument(
        "--general_jsonl",
        default=None,
        help="Optional JSONL of clean general-capability conversations to blend in.",
    )
    parser.add_argument(
        "--general_ratio",
        type=float,
        default=0.20,
        help="Target fraction of general rows in the final train split when --general_jsonl is provided.",
    )
    parser.add_argument(
        "--val_fraction", type=float, default=0.05, help="Fraction of verified rows held for val.jsonl."
    )
    parser.add_argument("--output_dir", required=True, help="Output directory outside the git repository.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Generate, filter, blend, audit, and save the SFT dataset and preference pairs."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser().parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if args.provider == "combine":
        if not args.combine_dirs:
            raise ValueError("--combine_dirs is required when --provider combine is set.")
        merged_records: list[dict[str, Any]] = []
        for dir_str in args.combine_dirs:
            cache_file = Path(dir_str) / "raw_attempts.jsonl"
            if not cache_file.is_file():
                logger.warning("Skipping missing cache file: %s", cache_file)
                continue
            with open(cache_file, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        merged_records.append(json.loads(line))
        manifest = _write_final_bundle(
            merged_records,
            out_dir=out_dir,
            seed=args.seed,
            val_fraction=args.val_fraction,
            general_jsonl=args.general_jsonl,
            general_ratio=args.general_ratio,
            meta={
                "provider": "combine",
                "combine_dirs": args.combine_dirs,
                "seed": args.seed,
                "attempted": len(merged_records),
                "elapsed_s": round(time.monotonic() - t0, 2),
            },
        )
        sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
        return 0 if manifest["audit"]["clean"] else 1

    api_key = "" if args.provider == "oracle" else _resolve_api_key(args.provider, args.env_file)
    raw_cache_path = out_dir / "raw_attempts.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if raw_cache_path.is_file():
        with open(raw_cache_path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    existing[str(rec["scenario_id"])] = rec
        logger.info("Resuming from %d cached attempts in %s.", len(existing), raw_cache_path)

    raw_scenarios: list[dict[str, Any]] = []
    if args.scenarios_jsonl:
        raw_scenarios.extend(
            _expand_synthesized_scenarios(
                args.scenarios_jsonl,
                repairs_per_synth=args.repairs_per_synth,
                seed=args.seed,
            )
        )
    if args.count > 0:
        raw_scenarios.extend(
            generate_scenarios(
                "train",
                seed=args.seed,
                count=args.count,
                include_oracle=(args.provider == "oracle"),
                task_mode="mixed",
            )
        )

    deduped: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    for sc in raw_scenarios:
        norm = format_user_prompt(sc).strip().lower()
        if norm in seen_prompts:
            continue
        seen_prompts.add(norm)
        deduped.append(sc)

    end_idx = (args.start_index + args.limit) if args.limit > 0 else len(deduped)
    scenarios = deduped[args.start_index : end_idx]
    pending = [sc for sc in scenarios if sc["scenario_id"] not in existing]
    logger.info(
        "Shard scenarios [%d:%d] of %d unique: %d total (%d pending, %d cached).",
        args.start_index,
        end_idx,
        len(deduped),
        len(scenarios),
        len(pending),
        len(existing),
    )

    max_repairs = 0 if args.no_repair else args.max_repairs
    if pending:
        with (
            open(raw_cache_path, "a", encoding="utf-8") as cache_handle,
            concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool,
        ):
            future_map = {
                pool.submit(
                    _generate_one_row,
                    sc,
                    provider=args.provider,
                    model=args.model,
                    api_key=api_key,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    max_repairs=max_repairs,
                    compact_reasoning=not args.no_compact_reasoning,
                ): sc["scenario_id"]
                for sc in pending
            }
            done_count = 0
            for fut in concurrent.futures.as_completed(future_map):
                sc_id = future_map[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    logger.error("Scenario %s failed with exception: %s", sc_id, exc)
                    continue
                existing[sc_id] = rec
                cache_handle.write(json.dumps(rec) + "\n")
                cache_handle.flush()
                done_count += 1
                if done_count % 50 == 0 or done_count == len(pending):
                    passed_now = sum(1 for r in existing.values() if r.get("passed"))
                    logger.info(
                        "Progress: %d/%d completed (%d verified strict_pass so far).",
                        done_count,
                        len(pending),
                        passed_now,
                    )

    ordered_records = [existing[sc["scenario_id"]] for sc in scenarios if sc["scenario_id"] in existing]
    manifest = _write_final_bundle(
        ordered_records,
        out_dir=out_dir,
        seed=args.seed,
        val_fraction=args.val_fraction,
        general_jsonl=args.general_jsonl,
        general_ratio=args.general_ratio,
        meta={
            "provider": args.provider,
            "model": args.model,
            "seed": args.seed,
            "attempted": len(scenarios),
            "elapsed_s": round(time.monotonic() - t0, 2),
        },
    )
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
    return 0 if manifest["audit"]["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
