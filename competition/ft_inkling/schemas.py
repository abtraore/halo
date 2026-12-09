"""Defensive log schemas and prompt formatters for the ft-inkling Sigma rule benchmark."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TAG_RE = re.compile(r"<\|[^|]+?\|>")
_CONTENT_TEXT_MARKER = "<|content_text|>"
_CONTENT_THINKING_MARKER = "<|content_thinking|>"


def extract_inkling_final_text(raw_decoded: str, *, prompt_opened_thinking: bool = False) -> tuple[str, bool]:
    """Split Inkling-2-Mini thinking from final assistant text; returns (final_text, truncated_in_thinking)."""
    text = raw_decoded
    for marker in ("<|content_model_end_sampling|>", "<|endoftext|>"):
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]

    if _CONTENT_TEXT_MARKER in text:
        final_part = text.rsplit(_CONTENT_TEXT_MARKER, 1)[-1]
        end_idx = final_part.find("<|end_message|>")
        if end_idx != -1:
            final_part = final_part[:end_idx]
        return _TAG_RE.sub("", final_part).strip(), False

    if prompt_opened_thinking or _CONTENT_THINKING_MARKER in text:
        return "", True

    end_idx = text.find("<|end_message|>")
    if end_idx != -1:
        text = text[:end_idx]
    return _TAG_RE.sub("", text).strip(), False


SYSTEM_PROMPT = (
    "You are a defensive security detection engineer. "
    "Given a description of attacker behavior, a Sigma logsource, and the exact available log fields, "
    "write one valid Sigma detection rule in YAML inside a ```yaml fenced code block. "
    "Use only the declared logsource and field names. "
    "Catch all described malicious behaviors while excluding legitimate administrative or system activity "
    "so false positives stay at zero."
)


@dataclass(frozen=True)
class LogSchema:
    """Column specification and Sigma logsource for one defensive telemetry stream."""

    name: str
    product: str
    category: str | None
    service: str | None
    fields: tuple[tuple[str, str], ...]
    description: str

    @property
    def field_names(self) -> tuple[str, ...]:
        """Ordered field names exposed in SQLite and Sigma rules."""
        return tuple(name for name, _ in self.fields)

    @property
    def field_set(self) -> frozenset[str]:
        """Set of valid field names for fast validation."""
        return frozenset(self.field_names)

    def format_logsource_yaml(self) -> str:
        """Render the expected Sigma logsource YAML snippet."""
        lines = [f"product: {self.product}"]
        if self.category is not None:
            lines.append(f"category: {self.category}")
        if self.service is not None:
            lines.append(f"service: {self.service}")
        return "\n".join(lines)


SCHEMAS: dict[str, LogSchema] = {
    "windows_process_creation": LogSchema(
        name="windows_process_creation",
        product="windows",
        category="process_creation",
        service=None,
        fields=(
            ("Image", "TEXT"),
            ("OriginalFileName", "TEXT"),
            ("CommandLine", "TEXT"),
            ("ParentImage", "TEXT"),
            ("ParentCommandLine", "TEXT"),
            ("User", "TEXT"),
            ("IntegrityLevel", "TEXT"),
            ("CurrentDirectory", "TEXT"),
        ),
        description="Windows Sysmon Event ID 1 / Security 4688 process creation telemetry.",
    ),
    "windows_network_connection": LogSchema(
        name="windows_network_connection",
        product="windows",
        category="network_connection",
        service=None,
        fields=(
            ("Image", "TEXT"),
            ("User", "TEXT"),
            ("Protocol", "TEXT"),
            ("SourceIp", "TEXT"),
            ("DestinationIp", "TEXT"),
            ("DestinationPort", "INTEGER"),
            ("DestinationHostname", "TEXT"),
            ("Initiated", "TEXT"),
        ),
        description="Windows Sysmon Event ID 3 outbound and inbound network connection telemetry.",
    ),
    "windows_registry_set": LogSchema(
        name="windows_registry_set",
        product="windows",
        category="registry_set",
        service=None,
        fields=(
            ("EventType", "TEXT"),
            ("Image", "TEXT"),
            ("TargetObject", "TEXT"),
            ("Details", "TEXT"),
            ("User", "TEXT"),
        ),
        description="Windows Sysmon Event ID 13 registry value modification telemetry.",
    ),
    "linux_auditd": LogSchema(
        name="linux_auditd",
        product="linux",
        category=None,
        service="auditd",
        fields=(
            ("type", "TEXT"),
            ("exe", "TEXT"),
            ("comm", "TEXT"),
            ("cmdline", "TEXT"),
            ("uid", "INTEGER"),
            ("auid", "INTEGER"),
            ("parent_exe", "TEXT"),
            ("cwd", "TEXT"),
            ("key", "TEXT"),
        ),
        description="Linux auditd execution and syscall telemetry.",
    ),
}


def format_user_prompt(scenario: dict) -> str:
    """Format a scenario dictionary into the user prompt given to the model."""
    schema = SCHEMAS[scenario["schema"]]
    field_list = ", ".join(f"{name} ({sql_type})" for name, sql_type in schema.fields)
    requirements = scenario.get("requirements") or []
    req_lines = "\n".join(f"- {item}" for item in requirements)
    parts = [
        f"Detection request: {scenario['title']}",
        "",
        f"Behavior to detect:\n{scenario['description']}",
    ]
    if req_lines:
        parts.extend(["", f"Detection scope and exclusions:\n{req_lines}"])
    parts.extend(
        [
            "",
            f"Log stream: {schema.description}",
            "Required Sigma logsource:",
            schema.format_logsource_yaml(),
            "",
            f"Available fields (use only these): {field_list}",
            "",
            "Output a single valid Sigma rule inside a ```yaml code block.",
        ]
    )
    return "\n".join(parts)
