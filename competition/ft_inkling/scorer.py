"""Deterministic pySigma parser, SQLite compiler, and log-replay scorer for ft-inkling."""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

import re2
import yaml
from sigma.backends.sqlite import sqliteBackend
from sigma.exceptions import SigmaError
from sigma.rule import SigmaRule
from sigma.rule.detection import SigmaDetection, SigmaDetectionItem

from competition.ft_inkling.schemas import SCHEMAS, LogSchema

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"```(?:ya?ml)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_SQLITE_PROGRESS_STEP = 10_000
_SQLITE_MAX_STEPS = 50
_ALLOWED_AUTHORIZER_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
)


@dataclass
class ScoreResult:
    """Per-scenario deterministic evaluation output."""

    scenario_id: str
    schema: str
    valid_yaml: bool = False
    valid_sigma: bool = False
    logsource_match: bool = False
    fields_valid: bool = False
    unknown_fields: list[str] | None = None
    compiled_sql: bool = False
    executed_ok: bool = False
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    recall: float = 0.0
    precision: float = 0.0
    fpr: float = 0.0
    f1: float = 0.0
    strict_pass: bool = False
    error: str | None = None
    extracted_yaml: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize score result to a plain JSON-safe dictionary."""
        return asdict(self)


def _looks_like_sigma_yaml(candidate: str) -> bool:
    """Quick structural check for a YAML document containing a Sigma detection block."""
    try:
        parsed = yaml.safe_load(candidate)
    except yaml.YAMLError:
        return False
    return isinstance(parsed, dict) and "detection" in parsed


def extract_yaml(raw_output: str) -> str | None:
    """Extract the best Sigma YAML block from raw model text."""
    if not raw_output or not raw_output.strip():
        return None

    blocks = [match.group(1).strip() for match in _FENCE_RE.finditer(raw_output) if match.group(1).strip()]
    for block in reversed(blocks):
        if _looks_like_sigma_yaml(block):
            return block
    if blocks:
        return blocks[-1]

    stripped = raw_output.strip()
    if _looks_like_sigma_yaml(stripped):
        return stripped

    # Fall back to slicing from the first top-level `title:` line if prose precedes raw YAML.
    title_match = re.search(r"(?m)^title\s*:", stripped)
    if title_match:
        sliced = stripped[title_match.start() :].strip()
        if _looks_like_sigma_yaml(sliced):
            return sliced
        return sliced
    return None


def _collect_detection_fields(detection: SigmaDetection | SigmaDetectionItem) -> set[str]:
    """Recursively collect every field name referenced by a parsed SigmaRule detection."""
    fields: set[str] = set()
    if isinstance(detection, SigmaDetection):
        for item in detection.detection_items:
            fields.update(_collect_detection_fields(item))
    elif isinstance(detection, SigmaDetectionItem) and detection.field is not None:
        fields.add(detection.field)
    return fields


def _has_fieldless_items(detection: SigmaDetection | SigmaDetectionItem) -> bool:
    """Return True if any detection leaf is a bare keyword without a field name."""
    if isinstance(detection, SigmaDetection):
        return any(_has_fieldless_items(item) for item in detection.detection_items)
    return isinstance(detection, SigmaDetectionItem) and detection.field is None


def _check_logsource(rule: SigmaRule, schema: LogSchema) -> bool:
    """Verify the rule's logsource matches the scenario schema's product, category, and service."""
    product_ok = (rule.logsource.product or "").lower() == schema.product.lower()
    if schema.category is not None:
        category_ok = (rule.logsource.category or "").lower() == schema.category.lower()
    else:
        category_ok = rule.logsource.category is None
    if schema.service is not None:
        service_ok = (rule.logsource.service or "").lower() == schema.service.lower()
    else:
        service_ok = rule.logsource.service is None
    return product_ok and category_ok and service_ok


def _re2_regexp(pattern: str | None, value: Any) -> int:
    """Linear-time SQLite REGEXP function backed by Google RE2."""
    if pattern is None or value is None:
        return 0
    text = str(value)
    try:
        return 1 if re2.search(pattern, text) is not None else 0
    except re2.error as exc:
        raise ValueError(f"Unsupported or invalid RE2 regex pattern: {exc}") from exc


def _build_memory_db(schema: LogSchema, events: list[dict[str, Any]]) -> sqlite3.Connection:
    """Create an in-memory SQLite table named `logs` populated with the scenario's labelled events."""
    conn = sqlite3.connect(":memory:")
    col_defs = ["event_id INTEGER PRIMARY KEY"] + [f'"{name}" {sql_type}' for name, sql_type in schema.fields]
    conn.execute(f"CREATE TABLE logs ({', '.join(col_defs)})")

    field_names = list(schema.field_names)
    col_sql = ", ".join(["event_id"] + [f'"{name}"' for name in field_names])
    placeholders = ", ".join("?" for _ in range(len(field_names) + 1))
    rows = []
    for idx, event in enumerate(events):
        event_id = int(event.get("event_id", idx))
        row = [event_id] + [event.get(name) for name in field_names]
        rows.append(tuple(row))
    conn.executemany(f"INSERT INTO logs ({col_sql}) VALUES ({placeholders})", rows)
    conn.commit()

    conn.create_function("REGEXP", 2, _re2_regexp)

    def _authorizer(action: int, arg1: str | None, arg2: str | None, db_name: str | None, trigger: str | None) -> int:
        if action == sqlite3.SQLITE_READ:
            return sqlite3.SQLITE_OK if arg1 == "logs" else sqlite3.SQLITE_DENY
        if action in _ALLOWED_AUTHORIZER_ACTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(_authorizer)
    return conn


def _execute_queries(conn: sqlite3.Connection, queries: list[str]) -> set[int]:
    """Run compiled SQLite SELECT queries under an instruction budget and return matched event IDs."""
    matched: set[int] = set()
    for query in queries:
        stripped = query.strip()
        if not stripped.upper().startswith("SELECT "):
            raise ValueError(f"Refusing non-SELECT compiled query: {stripped[:60]}")
        steps = 0

        def _progress() -> int:
            nonlocal steps
            steps += 1
            return 1 if steps > _SQLITE_MAX_STEPS else 0

        conn.set_progress_handler(_progress, _SQLITE_PROGRESS_STEP)
        try:
            cursor = conn.execute(stripped)
            for row in cursor.fetchall():
                matched.add(int(row[0]))
        finally:
            conn.set_progress_handler(None, 0)
    return matched


def score_rule(raw_output: str, scenario: dict[str, Any]) -> ScoreResult:
    """Parse, validate, compile, and execute a Sigma rule against one scenario's labelled logs."""
    scenario_id = str(scenario["scenario_id"])
    schema_name = str(scenario["schema"])
    schema = SCHEMAS[schema_name]
    events = scenario["events"]
    positive_ids = {int(e.get("event_id", idx)) for idx, e in enumerate(events) if int(e["label"]) == 1}
    negative_ids = {int(e.get("event_id", idx)) for idx, e in enumerate(events) if int(e["label"]) == 0}

    result = ScoreResult(
        scenario_id=scenario_id,
        schema=schema_name,
        unknown_fields=[],
        fn=len(positive_ids),
        tn=len(negative_ids),
    )

    extracted = extract_yaml(raw_output)
    result.extracted_yaml = extracted
    if extracted is None:
        result.error = "No YAML block found in model output"
        return result

    try:
        parsed_yaml = yaml.safe_load(extracted)
    except yaml.YAMLError as exc:
        result.error = f"YAML parse error: {exc}"
        return result

    if not isinstance(parsed_yaml, dict):
        result.error = "Extracted YAML is not a mapping"
        return result
    result.valid_yaml = True

    try:
        rule = SigmaRule.from_yaml(extracted)
    except (SigmaError, yaml.YAMLError, ValueError, TypeError, KeyError) as exc:
        result.error = f"pySigma parse error: {exc}"
        return result

    result.logsource_match = _check_logsource(rule, schema)

    referenced_fields: set[str] = set()
    has_fieldless = False
    for det in rule.detection.detections.values():
        referenced_fields.update(_collect_detection_fields(det))
        if _has_fieldless_items(det):
            has_fieldless = True

    unknown = sorted(referenced_fields - schema.field_set)
    result.unknown_fields = unknown
    if has_fieldless:
        result.fields_valid = False
        result.error = "Rule contains fieldless keyword search; structured schema fields are required"
        return result
    if not referenced_fields:
        result.fields_valid = False
        result.error = "Rule references no schema fields"
        return result
    if unknown:
        result.fields_valid = False
        result.error = f"Rule references unknown schema field(s): {', '.join(unknown)}"
        return result
    result.fields_valid = True

    try:
        backend = sqliteBackend()
        queries = backend.convert_rule(rule)
    except (SigmaError, ValueError, TypeError, NotImplementedError) as exc:
        result.error = f"SQLite backend compile error: {exc}"
        return result

    if not queries:
        result.error = "SQLite backend produced no queries"
        return result
    result.compiled_sql = True
    result.valid_sigma = True

    conn = _build_memory_db(schema, events)
    try:
        matched_ids = _execute_queries(conn, queries)
    except (sqlite3.Error, ValueError) as exc:
        result.error = f"SQLite execution error: {exc}"
        return result
    finally:
        conn.close()

    result.executed_ok = True
    tp = len(matched_ids & positive_ids)
    fp = len(matched_ids & negative_ids)
    fn = len(positive_ids - matched_ids)
    tn = len(negative_ids - matched_ids)

    recall = tp / len(positive_ids) if positive_ids else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / len(negative_ids) if negative_ids else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    result.tp = tp
    result.fp = fp
    result.fn = fn
    result.tn = tn
    result.recall = round(recall, 6)
    result.precision = round(precision, 6)
    result.fpr = round(fpr, 6)
    result.f1 = round(f1, 6)
    result.strict_pass = bool(
        result.valid_sigma
        and result.logsource_match
        and result.fields_valid
        and result.executed_ok
        and fn == 0
        and fp == 0
        and tp > 0
    )
    return result


def aggregate_scores(results: list[ScoreResult]) -> dict[str, float | int]:
    """Compute mean benchmark metrics over a list of ScoreResult entries."""
    n = len(results)
    if n == 0:
        return {
            "count": 0,
            "valid_yaml_rate": 0.0,
            "valid_sigma_rate": 0.0,
            "logsource_match_rate": 0.0,
            "fields_valid_rate": 0.0,
            "mean_recall": 0.0,
            "mean_precision": 0.0,
            "mean_fpr": 0.0,
            "mean_f1": 0.0,
            "strict_pass_rate": 0.0,
        }
    return {
        "count": n,
        "valid_yaml_rate": round(sum(r.valid_yaml for r in results) / n, 6),
        "valid_sigma_rate": round(sum(r.valid_sigma for r in results) / n, 6),
        "logsource_match_rate": round(sum(r.logsource_match for r in results) / n, 6),
        "fields_valid_rate": round(sum(r.fields_valid for r in results) / n, 6),
        "mean_recall": round(sum(r.recall for r in results) / n, 6),
        "mean_precision": round(sum(r.precision for r in results) / n, 6),
        "mean_fpr": round(sum(r.fpr for r in results) / n, 6),
        "mean_f1": round(sum(r.f1 for r in results) / n, 6),
        "strict_pass_rate": round(sum(r.strict_pass for r in results) / n, 6),
    }
