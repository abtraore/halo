"""Synthetic Sigma SFT dataset builder with partner-API teachers, pySigma rejection sampling, and general mix."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from competition.ft_inkling.check_contamination import audit_dataset, scan_text_for_secrets_and_pii
from competition.ft_inkling.generator import generate_scenarios
from competition.ft_inkling.schemas import SYSTEM_PROMPT, format_user_prompt
from competition.ft_inkling.scorer import ScoreResult, score_rule

logger = logging.getLogger(__name__)

PROVIDER_ENDPOINTS: dict[str, tuple[str, str]] = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY"),
    "baseten": ("https://inference.baseten.co/v1/chat/completions", "BASETEN_API_KEY"),
}


def _call_chat_api(
    *,
    url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout_s: float = 90.0,
    max_retries: int = 4,
) -> str:
    """Invoke an OpenAI-compatible chat completions endpoint with exponential backoff."""
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                raise ValueError("API response contained no choices.")
            return str(choices[0]["message"]["content"] or "")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            sleep_s = min(30.0, (2.0**attempt) + random.uniform(0.1, 0.8))
            logger.warning(
                "API call failed (attempt %d/%d): %s; retrying in %.1fs", attempt + 1, max_retries, exc, sleep_s
            )
            time.sleep(sleep_s)
    raise RuntimeError(f"Chat API failed after {max_retries} attempts: {last_err}")


def _build_repair_feedback(res: ScoreResult) -> str:
    """Create non-leaking verifier feedback from a failed ScoreResult for one teacher retry."""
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
        + "\nFix the rule and output only the corrected Sigma rule inside a single ```yaml code block."
    )


def _format_clean_assistant(extracted_yaml: str) -> str:
    """Wrap verified Sigma YAML in a clean standard ```yaml fenced block."""
    fence = "`" * 3
    return f"{fence}yaml\n{extracted_yaml.strip()}\n{fence}"


def _generate_one_row(
    scenario: dict[str, Any],
    *,
    provider: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    allow_repair: bool,
) -> dict[str, Any]:
    """Generate and verify one Sigma rule example; returns status record."""
    user_prompt = format_user_prompt(scenario)
    if provider == "oracle":
        raw = _format_clean_assistant(scenario["oracle_yaml"])
        res = score_rule(raw, scenario)
        return {
            "scenario_id": scenario["scenario_id"],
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
                {"role": "assistant", "content": _format_clean_assistant(res.extracted_yaml or "")},
            ],
            "score": res.to_dict(),
        }

    url, _ = PROVIDER_ENDPOINTS[provider]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    raw = _call_chat_api(
        url=url,
        api_key=api_key,
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    res = score_rule(raw, scenario)
    repaired = False

    if not res.strict_pass and allow_repair:
        repair_messages = [
            *messages,
            {"role": "assistant", "content": raw},
            {"role": "user", "content": _build_repair_feedback(res)},
        ]
        raw_retry = _call_chat_api(
            url=url,
            api_key=api_key,
            model=model,
            messages=repair_messages,
            temperature=max(0.1, temperature - 0.1),
            max_tokens=max_tokens,
        )
        res_retry = score_rule(raw_retry, scenario)
        if res_retry.strict_pass:
            res = res_retry
            repaired = True

    assistant_text = _format_clean_assistant(res.extracted_yaml or "") if res.strict_pass else ""
    return {
        "scenario_id": scenario["scenario_id"],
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
            {"role": "assistant", "content": assistant_text},
        ],
        "score": res.to_dict(),
    }


def _load_general_jsonl(path: str, max_rows: int, seed: int) -> list[dict[str, Any]]:
    """Load clean messages-formatted general instruction rows for capability preservation."""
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


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for synthetic dataset generation."""
    parser = argparse.ArgumentParser(description="Generate pySigma-verified Sigma SFT dataset for ft-inkling.")
    parser.add_argument(
        "--provider",
        choices=("nebius", "openrouter", "mistral", "baseten", "oracle"),
        required=True,
        help="Teacher API provider (or 'oracle' for offline CPU pipeline verification).",
    )
    parser.add_argument("--model", required=True, help="Teacher model ID for the chosen provider.")
    parser.add_argument("--count", type=int, default=2400, help="Number of train scenarios to attempt.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for train scenario generation.")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent teacher API workers.")
    parser.add_argument("--temperature", type=float, default=0.3, help="Teacher sampling temperature.")
    parser.add_argument("--max_tokens", type=int, default=1024, help="Teacher max completion tokens.")
    parser.add_argument("--no_repair", action="store_true", help="Disable single-shot verifier repair retry.")
    parser.add_argument(
        "--general_jsonl",
        default=None,
        help="Optional JSONL of clean general-capability conversations to blend in.",
    )
    parser.add_argument(
        "--general_ratio",
        type=float,
        default=0.18,
        help="Target fraction of general rows in the final train split when --general_jsonl is provided.",
    )
    parser.add_argument(
        "--val_fraction", type=float, default=0.05, help="Fraction of verified rows held for val.jsonl."
    )
    parser.add_argument("--output_dir", required=True, help="Output directory outside the git repository.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Generate, filter, blend, audit, and save the SFT dataset."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser().parse_args(argv)

    api_key = ""
    if args.provider != "oracle":
        _, env_name = PROVIDER_ENDPOINTS[args.provider]
        api_key = os.environ.get(env_name, "").strip()
        if not api_key:
            raise RuntimeError(f"Environment variable {env_name} is not set for provider {args.provider}.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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

    raw_scenarios = generate_scenarios(
        "train", seed=args.seed, count=args.count, include_oracle=(args.provider == "oracle")
    )
    scenarios: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    for sc in raw_scenarios:
        norm = format_user_prompt(sc).strip().lower()
        if norm in seen_prompts:
            continue
        seen_prompts.add(norm)
        scenarios.append(sc)
    pending = [sc for sc in scenarios if sc["scenario_id"] not in existing]
    logger.info(
        "Unique train scenarios: %d/%d (%d pending, %d cached).",
        len(scenarios),
        len(raw_scenarios),
        len(pending),
        len(existing),
    )

    t0 = time.monotonic()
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
                    allow_repair=not args.no_repair,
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

    verified_sigma_rows: list[dict[str, Any]] = []
    repaired_count = 0
    for sc in scenarios:
        rec = existing.get(sc["scenario_id"])
        if not rec or not rec.get("passed"):
            continue
        if rec.get("repaired"):
            repaired_count += 1
        verified_sigma_rows.append(
            {
                "id": rec["scenario_id"],
                "source": f"sigma:{rec['provider']}:{rec['model']}",
                "family_id": rec["family_id"],
                "schema": rec["schema"],
                "tactic": rec["tactic"],
                "messages": rec["messages"],
            }
        )

    rng = random.Random(args.seed + 1000)
    rng.shuffle(verified_sigma_rows)
    n_val = max(1, int(round(len(verified_sigma_rows) * args.val_fraction))) if len(verified_sigma_rows) > 10 else 0
    val_rows = verified_sigma_rows[:n_val]
    train_sigma_rows = verified_sigma_rows[n_val:]

    general_rows: list[dict[str, Any]] = []
    if args.general_jsonl and train_sigma_rows and args.general_ratio > 0.0:
        target_general = int(round(len(train_sigma_rows) * args.general_ratio / max(1e-6, 1.0 - args.general_ratio)))
        general_rows = _load_general_jsonl(args.general_jsonl, target_general, seed=args.seed + 2000)

    train_rows = train_sigma_rows + general_rows
    rng.shuffle(train_rows)

    audit = audit_dataset(train_rows + val_rows)

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    with open(train_path, "w", encoding="utf-8") as handle:
        for row in train_rows:
            handle.write(json.dumps(row) + "\n")
    with open(val_path, "w", encoding="utf-8") as handle:
        for row in val_rows:
            handle.write(json.dumps(row) + "\n")

    manifest = {
        "provider": args.provider,
        "model": args.model,
        "seed": args.seed,
        "attempted": len(scenarios),
        "verified_sigma": len(verified_sigma_rows),
        "verified_repaired": repaired_count,
        "train_sigma_rows": len(train_sigma_rows),
        "train_general_rows": len(general_rows),
        "train_total_rows": len(train_rows),
        "val_rows": len(val_rows),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "audit": audit,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
    return 0 if audit["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
