"""Disjoint triage-log splitting and verified Sigma rule-flaw injection for Tuning/Repair tasks."""

from __future__ import annotations

import copy
import random
from typing import Any

import yaml

from competition.ft_inkling.schemas import SCHEMAS
from competition.ft_inkling.scorer import score_rule


def _public_event_view(event: dict[str, Any], schema_name: str) -> dict[str, Any]:
    """Strip ground-truth labels and internal IDs from an event for prompt display."""
    fields = SCHEMAS[schema_name].field_names
    return {name: event[name] for name in fields if name in event}


def split_triage_samples(
    events: list[dict[str, Any]],
    schema_name: str,
    rng: random.Random,
    *,
    n_attack: int = 2,
    n_benign: int = 2,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Partition events into prompt triage samples and strictly disjoint SQLite-scored test events."""
    positives = [e for e in events if int(e["label"]) == 1]
    hard_negs = [e for e in events if int(e["label"]) == 0 and bool(e.get("hard_negative"))]
    backgrounds = [e for e in events if int(e["label"]) == 0 and not bool(e.get("hard_negative"))]

    # Keep at least 4 positives and 6 hard negatives in the scored test pool.
    take_pos = min(n_attack, max(1, len(positives) - 4))
    take_hn = min(n_benign, max(1, len(hard_negs) - 6))

    pos_indices = list(range(len(positives)))
    rng.shuffle(pos_indices)
    chosen_pos_ids = {positives[i]["event_id"] for i in pos_indices[:take_pos]}

    hn_indices = list(range(len(hard_negs)))
    rng.shuffle(hn_indices)
    chosen_neg_ids = {hard_negs[i]["event_id"] for i in hn_indices[:take_hn]}
    if len(chosen_neg_ids) < n_benign and backgrounds:
        bg_indices = list(range(len(backgrounds)))
        rng.shuffle(bg_indices)
        needed = n_benign - len(chosen_neg_ids)
        for i in bg_indices[:needed]:
            chosen_neg_ids.add(backgrounds[i]["event_id"])

    sample_ids = chosen_pos_ids | chosen_neg_ids
    attack_examples = [_public_event_view(e, schema_name) for e in positives if e["event_id"] in chosen_pos_ids]
    benign_examples = [
        _public_event_view(e, schema_name) for e in (hard_negs + backgrounds) if e["event_id"] in chosen_neg_ids
    ]
    remaining = [e for e in events if e["event_id"] not in sample_ids]
    return {"attack_examples": attack_examples, "benign_examples": benign_examples}, remaining


def _dump_sigma_yaml(doc: dict[str, Any]) -> str:
    """Serialize a Sigma dictionary back into clean YAML."""
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=1000).strip()


def _flaw_missing_exclusion(doc: dict[str, Any], rng: random.Random) -> tuple[str, str] | None:
    """Drop one filter block so legitimate admin or decoy activity triggers false positives."""
    det = doc.get("detection")
    if not isinstance(det, dict):
        return None
    filter_keys = [k for k in det if k.startswith("filter")]
    if not filter_keys:
        return None
    drop_key = rng.choice(filter_keys)
    mutated = copy.deepcopy(doc)
    mutated["detection"].pop(drop_key, None)
    remaining_filters = [k for k in mutated["detection"] if k.startswith("filter")]
    sel_keys = [k for k in mutated["detection"] if k != "condition" and not k.startswith("filter")]
    sel_expr = sel_keys[0] if len(sel_keys) == 1 else "all of selection*"
    if len(remaining_filters) == 0:
        mutated["detection"]["condition"] = sel_expr
    elif len(remaining_filters) == 1:
        mutated["detection"]["condition"] = f"{sel_expr} and not {remaining_filters[0]}"
    else:
        mutated["detection"]["condition"] = f"{sel_expr} and not 1 of filter_*"
    return (
        _dump_sigma_yaml(mutated),
        "The current rule fires false positives on legitimate administrative or internal activity because an exclusion filter is missing.",
    )


def _flaw_missed_variant(doc: dict[str, Any], rng: random.Random) -> tuple[str, str] | None:
    """Remove one value from a multi-value selection list so real attack variants are missed."""
    det = doc.get("detection")
    if not isinstance(det, dict):
        return None
    candidates: list[tuple[str, str]] = []
    for block_name, block in det.items():
        if block_name == "condition" or block_name.startswith("filter") or not isinstance(block, dict):
            continue
        for field_key, val in block.items():
            if isinstance(val, list) and len(val) >= 2 and "|all" not in field_key:
                candidates.append((block_name, field_key))
    if not candidates:
        return None
    block_name, field_key = rng.choice(candidates)
    mutated = copy.deepcopy(doc)
    vals = list(mutated["detection"][block_name][field_key])
    drop_idx = rng.randrange(len(vals))
    vals.pop(drop_idx)
    mutated["detection"][block_name][field_key] = vals[0] if len(vals) == 1 else vals
    return (
        _dump_sigma_yaml(mutated),
        "The current rule misses some attacker variants because its detection list is too narrow.",
    )


def _flaw_overbroad_selection(doc: dict[str, Any], rng: random.Random) -> tuple[str, str] | None:
    """Drop one qualifying selection key or sub-selection so benign events match."""
    det = doc.get("detection")
    if not isinstance(det, dict):
        return None
    mutated = copy.deepcopy(doc)
    sel_blocks = [k for k in mutated["detection"] if k != "condition" and not k.startswith("filter")]
    if len(sel_blocks) >= 2:
        drop_block = rng.choice(sel_blocks[1:])
        mutated["detection"].pop(drop_block, None)
        remaining_sels = [k for k in mutated["detection"] if k != "condition" and not k.startswith("filter")]
        filter_keys = [k for k in mutated["detection"] if k.startswith("filter")]
        sel_expr = remaining_sels[0] if len(remaining_sels) == 1 else "all of selection*"
        if not filter_keys:
            mutated["detection"]["condition"] = sel_expr
        elif len(filter_keys) == 1:
            mutated["detection"]["condition"] = f"{sel_expr} and not {filter_keys[0]}"
        else:
            mutated["detection"]["condition"] = f"{sel_expr} and not 1 of filter_*"
        return (
            _dump_sigma_yaml(mutated),
            "The current rule is overly broad and alerts on benign usage because a required behavioral condition is missing.",
        )

    only_sel = sel_blocks[0]
    block = mutated["detection"][only_sel]
    if isinstance(block, dict) and len(block) >= 2:
        drop_field = rng.choice(list(block.keys())[1:])
        block.pop(drop_field, None)
        return (
            _dump_sigma_yaml(mutated),
            "The current rule is overly broad and triggers false positives because a qualifying field constraint was omitted.",
        )
    return None


def _flaw_syntax_or_status(doc: dict[str, Any], schema_name: str, rng: random.Random) -> tuple[str, str]:
    """Inject a realistic Sigma authoring mistake (invalid status, Sysmon EventType ID, or duplicate key)."""
    mutated = copy.deepcopy(doc)
    choice = rng.choice(("status_production", "dup_key_or_eventtype", "bad_condition_ref"))
    if choice == "status_production":
        mutated["status"] = "production"
        return (
            _dump_sigma_yaml(mutated),
            "The current rule fails pySigma validation and needs to be repaired so it parses cleanly and matches the threat scope.",
        )
    if choice == "dup_key_or_eventtype" and schema_name == "windows_registry_set":
        sel = mutated["detection"].get("selection")
        if isinstance(sel, dict) and "EventType" in sel:
            sel["EventType"] = "13"
            return (
                _dump_sigma_yaml(mutated),
                "The current rule misses all attack events because it checks the wrong registry EventType value.",
            )
    if choice == "dup_key_or_eventtype":
        # Turn an `|all` list into invalid duplicate YAML keys if present.
        raw_yaml = _dump_sigma_yaml(mutated)
        det = mutated.get("detection") or {}
        for block_name, block in det.items():
            if block_name == "condition" or not isinstance(block, dict):
                continue
            for field_key, val in block.items():
                if "|all" in field_key and isinstance(val, list) and len(val) >= 2:
                    base_key = field_key.replace("|all", "")
                    dup_lines = "\n".join(f"    {base_key}: {v!r}" for v in val)
                    target_block = f"    {field_key}:\n" + "\n".join(f"    - {v}" for v in val)
                    if target_block in raw_yaml:
                        return (
                            raw_yaml.replace(target_block, dup_lines, 1),
                            "The current rule fails Sigma YAML parsing due to duplicate mapping keys and needs proper Sigma modifiers.",
                        )
    mutated["detection"]["condition"] = f"{mutated['detection']['condition']} and not filter_unlisted"
    return (
        _dump_sigma_yaml(mutated),
        "The current rule fails Sigma compilation because its detection condition references an undefined filter.",
    )


def build_repair_variant(
    oracle_yaml: str,
    scenario_stub: dict[str, Any],
    triage_samples: dict[str, list[dict[str, Any]]],
    rng: random.Random,
) -> dict[str, Any]:
    """Construct a verified failing Sigma rule and triage summary for a Tuning/Repair task."""
    doc = yaml.safe_load(oracle_yaml)
    schema_name = str(scenario_stub["schema"])
    generators = [
        ("missing_exclusion", lambda: _flaw_missing_exclusion(doc, rng)),
        ("missed_variant", lambda: _flaw_missed_variant(doc, rng)),
        ("overbroad_selection", lambda: _flaw_overbroad_selection(doc, rng)),
        ("syntax_or_status", lambda: _flaw_syntax_or_status(doc, schema_name, rng)),
    ]
    rng.shuffle(generators)

    # Always keep syntax_or_status as guaranteed fallback at the end.
    generators.sort(key=lambda pair: 1 if pair[0] == "syntax_or_status" else 0)

    chosen_yaml = ""
    chosen_kind = ""
    chosen_summary = ""
    for kind, builder in generators:
        candidate = builder()
        if candidate is None:
            continue
        broken_yaml, summary = candidate
        check = score_rule(broken_yaml, scenario_stub)
        if not check.strict_pass:
            chosen_yaml = broken_yaml
            chosen_kind = kind
            chosen_summary = summary
            break

    if not chosen_yaml:
        chosen_yaml, chosen_summary = _flaw_syntax_or_status(doc, schema_name, rng)
        chosen_kind = "syntax_or_status"

    return {
        "broken_yaml": chosen_yaml,
        "flaw_kind": chosen_kind,
        "flaw_summary": chosen_summary,
        "triage_samples": triage_samples,
    }
