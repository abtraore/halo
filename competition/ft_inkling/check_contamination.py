"""Contamination, duplicate, and PII/secret audit for ft-inkling training datasets."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from competition.ft_inkling.general_eval import get_general_items
from competition.ft_inkling.generator import generate_scenarios
from competition.ft_inkling.schemas import format_user_prompt
from competition.ft_inkling.scorer import extract_yaml

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9_\\./-]+")
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{30,}")),
    ("gh_token", re.compile(r"gh[opsu]_[A-Za-z0-9]{36}")),
    ("api_key", re.compile(r"(?:^|[^A-Za-z0-9])(?:sk|ak|as)-[A-Za-z0-9_-]{20,}")),
    ("firecrawl_key", re.compile(r"fc-[0-9a-f]{32}")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private_key", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")),
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SAFE_EMAIL_DOMAINS = frozenset(
    {"example.com", "example.org", "example.net", "example.test", "corp.local", "test.local"}
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_GENERIC_SIGMA_TOKENS = frozenset({"true", "false", "setvalue", "172.16.", "192.168.", "127.", ".corp.local"})


def _strip_schema_footer(prompt: str) -> str:
    """Remove the static log-stream/schema boilerplate footer so n-gram checks measure scenario content."""
    marker = "\nLog stream:"
    idx = prompt.find(marker)
    return prompt[:idx] if idx != -1 else prompt


def _normalize_text(text: str) -> list[str]:
    """Lowercase and tokenize text into comparable words."""
    return _WORD_RE.findall(text.lower())


def _ngrams(tokens: list[str], n: int = 5) -> set[tuple[str, ...]]:
    """Build a set of contiguous n-grams from a token list."""
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    """Compute Jaccard similarity between two n-gram sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _sigma_value_signature(raw_yaml: str | None) -> set[str]:
    """Extract normalized leaf detection tokens from a Sigma YAML rule for structural overlap checks."""
    if not raw_yaml:
        return set()
    extracted = extract_yaml(raw_yaml) or raw_yaml
    try:
        parsed = yaml.safe_load(extracted)
    except yaml.YAMLError:
        return set()
    if not isinstance(parsed, dict) or not isinstance(parsed.get("detection"), dict):
        return set()

    tokens: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key == "condition":
                    continue
                _walk(val)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)
        elif obj is not None:
            text = str(obj).strip().lower()
            if len(text) >= 4 and text not in _GENERIC_SIGMA_TOKENS:
                tokens.add(text)

    _walk(parsed["detection"])
    return tokens


def _extract_user_and_assistant(row: dict[str, Any]) -> tuple[str, str]:
    """Read the user prompt and assistant response from a messages-formatted SFT row."""
    messages = row.get("messages") or []
    user_parts: list[str] = []
    assistant_parts: list[str] = []
    for msg in messages:
        role = msg.get("role")
        content = str(msg.get("content") or "")
        if role == "user":
            user_parts.append(content)
        elif role == "assistant":
            assistant_parts.append(content)
    return "\n".join(user_parts), "\n".join(assistant_parts)


def scan_text_for_secrets_and_pii(text: str) -> list[str]:
    """Return a list of secret or PII finding labels (never returning the matched value itself)."""
    findings: list[str] = []
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            findings.append(label)
    for match in _EMAIL_RE.finditer(text):
        domain = match.group(1).lower()
        if domain not in _SAFE_EMAIL_DOMAINS and not domain.endswith((".example", ".test", ".local")):
            findings.append("non_placeholder_email")
            break
    if _SSN_RE.search(text):
        findings.append("ssn_shape")
    return findings


def audit_dataset(
    train_rows: list[dict[str, Any]],
    *,
    eval_seed: int = 42,
    fresh_seeds: tuple[int, ...] = (42, 1337, 9999),
    ngram_threshold: float = 0.45,
    ast_threshold: float = 0.70,
) -> dict[str, Any]:
    """Audit training rows for eval/fresh/general contamination, duplicates, and secret/PII shapes."""
    held_out_prompts: list[tuple[str, str, set[tuple[str, ...]], set[str]]] = []
    for sc in generate_scenarios("eval", seed=eval_seed, count=100, include_oracle=True):
        prompt = format_user_prompt(sc)
        held_out_prompts.append(
            (
                f"eval:{sc['scenario_id']}",
                prompt.strip().lower(),
                _ngrams(_normalize_text(_strip_schema_footer(prompt))),
                _sigma_value_signature(sc["oracle_yaml"]),
            )
        )
    for fseed in fresh_seeds:
        for sc in generate_scenarios("fresh", seed=fseed, count=60, include_oracle=True):
            prompt = format_user_prompt(sc)
            held_out_prompts.append(
                (
                    f"fresh:{fseed}:{sc['scenario_id']}",
                    prompt.strip().lower(),
                    _ngrams(_normalize_text(_strip_schema_footer(prompt))),
                    _sigma_value_signature(sc["oracle_yaml"]),
                )
            )
    for item in get_general_items(seed=42):
        prompt = item["prompt"]
        held_out_prompts.append(
            (
                f"general:{item['item_id']}",
                prompt.strip().lower(),
                _ngrams(_normalize_text(prompt)),
                set(),
            )
        )

    exact_hits: list[dict[str, Any]] = []
    ngram_hits: list[dict[str, Any]] = []
    ast_hits: list[dict[str, Any]] = []
    secret_hits: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    duplicate_prompts = 0

    for idx, row in enumerate(train_rows):
        row_id = str(row.get("id") or row.get("scenario_id") or f"row-{idx}")
        user_text, asst_text = _extract_user_and_assistant(row)
        full_text = f"{user_text}\n{asst_text}"

        findings = scan_text_for_secrets_and_pii(full_text)
        if findings:
            secret_hits.append({"row_id": row_id, "findings": findings})

        norm_prompt = user_text.strip().lower()
        if norm_prompt in seen_prompts:
            duplicate_prompts += 1
        seen_prompts.add(norm_prompt)

        row_ngrams = _ngrams(_normalize_text(_strip_schema_footer(user_text)))
        row_ast = _sigma_value_signature(asst_text)

        for target_id, target_norm, target_ngrams, target_ast in held_out_prompts:
            if norm_prompt and norm_prompt == target_norm:
                exact_hits.append({"row_id": row_id, "held_out_id": target_id})
                break
            sim = _jaccard(row_ngrams, target_ngrams)
            if sim >= ngram_threshold:
                ngram_hits.append({"row_id": row_id, "held_out_id": target_id, "jaccard": round(sim, 4)})
                break
            if row_ast and target_ast:
                ast_sim = len(row_ast & target_ast) / len(row_ast | target_ast)
                if ast_sim >= ast_threshold:
                    ast_hits.append({"row_id": row_id, "held_out_id": target_id, "ast_jaccard": round(ast_sim, 4)})
                    break

    clean = not (exact_hits or ngram_hits or ast_hits or secret_hits)
    return {
        "clean": clean,
        "train_rows": len(train_rows),
        "held_out_targets": len(held_out_prompts),
        "duplicate_train_prompts": duplicate_prompts,
        "exact_contamination_count": len(exact_hits),
        "ngram_contamination_count": len(ngram_hits),
        "ast_contamination_count": len(ast_hits),
        "secret_or_pii_count": len(secret_hits),
        "exact_hits_sample": exact_hits[:10],
        "ngram_hits_sample": ngram_hits[:10],
        "ast_hits_sample": ast_hits[:10],
        "secret_hits_sample": secret_hits[:10],
    }


def main(argv: list[str] | None = None) -> int:
    """Audit a JSONL dataset file and exit non-zero if any check fails."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Audit ft-inkling training JSONL for contamination and secrets/PII.")
    parser.add_argument("--input", required=True, help="Path to training JSONL file.")
    parser.add_argument("--ngram_threshold", type=float, default=0.45, help="Max allowed 5-gram prompt Jaccard.")
    parser.add_argument("--ast_threshold", type=float, default=0.70, help="Max allowed Sigma value-set Jaccard.")
    parser.add_argument("--output", default=None, help="Optional path to write JSON audit report.")
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    report = audit_dataset(rows, ngram_threshold=args.ngram_threshold, ast_threshold=args.ast_threshold)
    rendered = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    sys.stdout.write(rendered + "\n")
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
