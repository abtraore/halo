"""Synthesize pySigma-verified defensive detection scenarios via partner APIs for ft-inkling."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from competition.ft_inkling.check_contamination import (
    _jaccard,
    _ngrams,
    _normalize_text,
    _sigma_value_signature,
    _strip_schema_footer,
    scan_text_for_secrets_and_pii,
)
from competition.ft_inkling.generator import EVAL_FAMILY_IDS, FRESH_FAMILY_IDS, generate_scenarios
from competition.ft_inkling.repair_tasks import build_repair_variant, split_triage_samples
from competition.ft_inkling.schemas import SCHEMAS, LogSchema, format_user_prompt
from competition.ft_inkling.scorer import score_rule

logger = logging.getLogger(__name__)

PROVIDER_ENDPOINTS: dict[str, tuple[str, str]] = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
    "baseten": ("https://inference.baseten.co/v1/chat/completions", "BASETEN_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY"),
}

_SCHEMA_SHORT_NAMES: dict[str, str] = {
    "windows_process_creation": "wpc",
    "windows_network_connection": "wnc",
    "windows_registry_set": "wrs",
    "linux_auditd": "la",
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_SLUG_RE = re.compile(r"[^a-z0-9]+")

# Keywords associated with held-out eval (28) and fresh (24) families per schema.
# Used by dry-run self-checks to guarantee SCENARIO_TOPICS stays strictly disjoint.
_FORBIDDEN_EVAL_FRESH_KEYWORDS: dict[str, tuple[str, ...]] = {
    "windows_process_creation": (
        "mshta",
        "bitsadmin",
        "sc create",
        "sc.exe",
        "wevtutil",
        "procdump",
        "psexec",
        "whoami",
        "regsvr32",
        "forfiles",
        "bcdedit",
        "ntdsutil",
        "cmdkey",
        "makecab",
    ),
    "windows_network_connection": (
        "mshta",
        "bitsadmin",
        "curl",
        "ldap",
        "telnet",
        "installutil",
        "notepad",
        "hh.exe",
        ".chm",
        "chm",
        "certreq",
        "plink",
        "mssql",
        "1433",
        "socks",
        "1080",
        "ntp",
        "123",
    ),
    "windows_registry_set": (
        "screensaver",
        "scrnsave",
        "print monitor",
        "port monitor",
        "amsi",
        "vba",
        "netsh helper",
        "safeboot",
        "safemode",
        "credential guard",
        "lsacfgflags",
        "inproc",
        "inprocserver32",
        "userinitmpr",
        "scriptblock",
        "autorun",
        "time provider",
        "timeproviders",
        "w32time",
        "smbv1",
        "smb1",
        "requiresecuritysignature",
    ),
    "linux_auditd": (
        "wget",
        "systemd",
        "auditctl",
        "gcore",
        "scp",
        "pty",
        "find -perm",
        "find suid",
        "ld_preload",
        "ld.so.preload",
        "base64",
        "chattr",
        "socat",
        "rsync",
        "useradd",
    ),
}

_WPC_TOPICS: tuple[tuple[str, str, str], ...] = (
    (
        "windows_process_creation",
        "execution",
        "wscript.exe executing VBScript or JScript files staged in user Temp, AppData, or ProgramData folders",
    ),
    (
        "windows_process_creation",
        "execution",
        "cscript.exe running unsigned scripts from Public or Downloads directories with quiet batch flags",
    ),
    (
        "windows_process_creation",
        "collection",
        "robocopy.exe mirroring sensitive corporate documents or finance shares into hidden staging folders",
    ),
    (
        "windows_process_creation",
        "credential_access",
        "esentutl.exe using Volume Shadow Copy flags (/vss or /y) to copy Active Directory DIT or SAM hive files",
    ),
    (
        "windows_process_creation",
        "impact",
        "wbadmin.exe deleting system state backups or catalog entries (delete catalog, delete systemstatebackup)",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "takeown.exe seizing recursive ownership of protected System32 or security agent directories",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "icacls.exe granting full control to Everyone or Users on sensitive system folders or staging paths",
    ),
    (
        "windows_process_creation",
        "impact",
        "cipher.exe wiping free disk space (/w:) on workstations outside scheduled maintenance accounts",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "fltmc.exe unloading security or Sysmon minifilter drivers via fltmc unload",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "netsh.exe disabling Windows Defender Firewall profiles or adding permissive inbound rules via advfirewall",
    ),
    (
        "windows_process_creation",
        "command_and_control",
        "netsh.exe creating TCP port forwarding proxies via interface portproxy add v4tov4",
    ),
    (
        "windows_process_creation",
        "discovery",
        "nltest.exe enumerating domain trusts (/domain_trusts) and domain controllers (/dclist) from user sessions",
    ),
    (
        "windows_process_creation",
        "discovery",
        "dsquery.exe querying Active Directory user, computer, or privileged group objects",
    ),
    (
        "windows_process_creation",
        "collection",
        "csvde.exe exporting Active Directory directory objects to CSV files in user-writable folders",
    ),
    (
        "windows_process_creation",
        "collection",
        "ldifde.exe exporting Active Directory schema or account attributes to LDIF staging files",
    ),
    (
        "windows_process_creation",
        "discovery",
        "adfind.exe executing bulk Active Directory reconnaissance filters for subnets, trusts, or admin groups",
    ),
    (
        "windows_process_creation",
        "credential_access",
        "klist.exe listing or purging Kerberos ticket-granting tickets from unusual scripting parents",
    ),
    (
        "windows_process_creation",
        "credential_access",
        "vaultcmd.exe enumerating Windows Credential Vault entries (/listcreds or /listproperties)",
    ),
    (
        "windows_process_creation",
        "credential_access",
        "reg.exe saving or exporting HKLM SAM, SECURITY, or SYSTEM registry hives to disk",
    ),
    (
        "windows_process_creation",
        "execution",
        "msiexec.exe installing remote packages directly over HTTP or HTTPS URLs with silent flags (/q, /qn)",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "cmstp.exe loading crafted INF connection profiles silently (/ni /s) to proxy command execution",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "odbcconf.exe invoking REGSVR or response files (/f) to load arbitrary DLLs from user paths",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "mavinject.exe injecting a DLL into a running process via /INJECTRUNNING",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "SyncAppvPublishingServer.exe executing inline PowerShell payloads via command-line arguments",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "control.exe launching non-standard CPL or DLL payloads located in Temp or Downloads directories",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "pcalua.exe proxying indirect program execution (-a) of binaries or scripts in user-writable directories",
    ),
    (
        "windows_process_creation",
        "impact",
        "wmic.exe deleting Volume Shadow Copies (shadowcopy delete) to inhibit system recovery",
    ),
    (
        "windows_process_creation",
        "persistence",
        "wmic.exe enumerating or manipulating startup items and permanent WMI event subscriptions",
    ),
    (
        "windows_process_creation",
        "credential_access",
        "diskshadow.exe executing script files (/s) to expose Volume Shadow Copies for offline hive access",
    ),
    (
        "windows_process_creation",
        "impact",
        "vssadmin.exe deleting shadow copies (delete shadows /all) or resizing shadow storage to minimum",
    ),
    (
        "windows_process_creation",
        "persistence",
        "schtasks.exe creating scheduled tasks pointing to executables or scripts in Temp, AppData, or Public paths",
    ),
    (
        "windows_process_creation",
        "persistence",
        "at.exe scheduling legacy administrative command execution for persistence or lateral movement",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "dnscmd.exe configuring server-level plugin DLLs (/config /serverlevelplugindll) on DNS servers",
    ),
    (
        "windows_process_creation",
        "credential_access",
        "pktmon.exe starting packet capture filters targeting authentication or internal network traffic",
    ),
    (
        "windows_process_creation",
        "credential_access",
        "netsh.exe starting network trace sessions (trace start capture=yes) to capture credentials on the wire",
    ),
    (
        "windows_process_creation",
        "discovery",
        "driverquery.exe enumerating loaded kernel drivers from non-administrative or scripting parent processes",
    ),
    (
        "windows_process_creation",
        "discovery",
        "tasklist.exe searching running processes for security agents or credential utilities from script parents",
    ),
    (
        "windows_process_creation",
        "credential_access",
        "findstr.exe recursively scanning configuration files and shares for cleartext password keywords",
    ),
    (
        "windows_process_creation",
        "execution",
        "powershell.exe invoking remote download-and-execute cradles (DownloadString, Invoke-Expression, IEX)",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "powershell.exe adding Windows Defender path or process exclusions via Add-MpPreference",
    ),
    (
        "windows_process_creation",
        "defense_evasion",
        "svchost.exe spawned by an anomalous parent process other than services.exe",
    ),
    (
        "windows_process_creation",
        "lateral_movement",
        "wsmprovhost.exe or mmc.exe spawning interactive command shells (cmd.exe, powershell.exe) during remote admin",
    ),
)

_WNC_TOPICS: tuple[tuple[str, str, str], ...] = (
    (
        "windows_network_connection",
        "command_and_control",
        "powershell.exe establishing outbound connections to external hosts over non-standard high TCP ports",
    ),
    (
        "windows_network_connection",
        "execution",
        "python.exe or pythonw.exe initiating outbound HTTP or HTTPS connections to untrusted external IP addresses",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "cscript.exe connecting outbound to external web servers outside corporate update domains",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "wscript.exe initiating external outbound connections on HTTP, HTTPS, or custom C2 ports",
    ),
    (
        "windows_network_connection",
        "execution",
        "msiexec.exe connecting to external non-corporate servers to retrieve remote installer packages",
    ),
    (
        "windows_network_connection",
        "defense_evasion",
        "regsvr32.exe initiating unexpected outbound network connections to external hosts",
    ),
    (
        "windows_network_connection",
        "defense_evasion",
        "rundll32.exe making outbound TCP connections to external IP addresses or non-corporate domains",
    ),
    (
        "windows_network_connection",
        "exfiltration",
        "ftp.exe establishing outbound FTP control or data connections (port 21) to external servers",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "ssh.exe connecting outbound to external SSH servers on port 22 or alternate ports from workstations",
    ),
    (
        "windows_network_connection",
        "exfiltration",
        "scp.exe transferring files outbound over port 22 to external hosts outside approved bastion servers",
    ),
    (
        "windows_network_connection",
        "lateral_movement",
        "winrs.exe connecting over WinRM ports (5985 or 5986) from non-admin workstations to internal servers",
    ),
    (
        "windows_network_connection",
        "lateral_movement",
        "wmic.exe initiating outbound RPC/DCOM connections (port 135) from standard user sessions to peer hosts",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "java.exe or javaw.exe spawned from user-writable folders connecting outbound to external IP addresses",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "node.exe running from Temp or AppData connecting outbound to external non-registry hosts",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "ruby.exe establishing outbound TCP connections to external hosts on high or custom ports",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "php.exe initiating outbound HTTP or raw TCP connections to external IP addresses",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "perl.exe making outbound connections to external destinations on non-standard ports",
    ),
    (
        "windows_network_connection",
        "exfiltration",
        "rclone.exe connecting outbound over HTTPS (443) to cloud storage or external staging endpoints",
    ),
    (
        "windows_network_connection",
        "exfiltration",
        "megasync.exe or megacmd.exe transferring data outbound from corporate workstations to external endpoints",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "ngrok.exe opening outbound reverse tunnel connections on port 443 or 4443 from enterprise hosts",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "cloudflared.exe establishing unauthorized outbound tunnel connections from user-writable paths",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "chisel.exe connecting outbound over HTTP, HTTPS, or high ports to establish reverse port tunnels",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "frpc.exe establishing Fast Reverse Proxy client connections to external relay servers on port 7000",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "Non-browser binaries communicating with public DNS-over-HTTPS resolvers on port 443",
    ),
    (
        "windows_network_connection",
        "lateral_movement",
        "Unsigned executables running from Users or ProgramData directories initiating SMB connections on port 445",
    ),
    (
        "windows_network_connection",
        "lateral_movement",
        "Scripting engines (powershell.exe, python.exe) initiating internal WinRM connections on ports 5985 or 5986",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "Endpoint processes establishing outbound IRC connections on ports 6667, 6668, or 6697",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "Endpoint binaries connecting to Tor relay or directory ports (9001, 9030, or 9050)",
    ),
    (
        "windows_network_connection",
        "exfiltration",
        "Script interpreters (powershell.exe, cscript.exe, python.exe) connecting to external SMTP ports (25, 465, 587)",
    ),
    (
        "windows_network_connection",
        "lateral_movement",
        "Non-standard binaries in user directories connecting internally to RDP port 3389",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "certutil.exe initiating outbound HTTP or HTTPS connections to external hosts outside internal PKI",
    ),
    (
        "windows_network_connection",
        "defense_evasion",
        "cmd.exe establishing unexpected direct outbound TCP connections to external hosts",
    ),
    (
        "windows_network_connection",
        "defense_evasion",
        "svchost.exe running from a non-System32 path initiating outbound external network connections",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "odbcconf.exe or cmstp.exe initiating outbound network connections to external hosts",
    ),
    (
        "windows_network_connection",
        "exfiltration",
        "robocopy.exe transferring data to external SMB endpoints on port 445 outside RFC1918 networks",
    ),
    (
        "windows_network_connection",
        "discovery",
        "net.exe or net1.exe initiating SMB connections (port 445) to external IP addresses",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "schtasks.exe making unexpected outbound network connections to remote hosts",
    ),
    (
        "windows_network_connection",
        "collection",
        "Non-database user processes connecting internally to PostgreSQL (5432) or MySQL (3306) servers",
    ),
    (
        "windows_network_connection",
        "exfiltration",
        "Non-browser binaries uploading data over WebDAV or HTTPS to external file-sharing hosts from Temp directories",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "msbuild.exe initiating outbound HTTP, HTTPS, or raw TCP connections to external servers",
    ),
    (
        "windows_network_connection",
        "command_and_control",
        "regasm.exe or regsvcs.exe establishing outbound network connections to external IP addresses",
    ),
    (
        "windows_network_connection",
        "lateral_movement",
        "Unauthorized executables initiating outbound VNC (5900) or remote support connections (5938)",
    ),
)

_WRS_TOPICS: tuple[tuple[str, str, str], ...] = (
    (
        "windows_registry_set",
        "persistence",
        "Setting RunOnce or RunOnceEx registry values pointing to executables or scripts in user-writable folders",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Modifying Image File Execution Options Debugger values to hijack execution of system binaries",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Configuring SilentProcessExit MonitorProcess and ReportingMode values for stealthy persistence",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Registering an unauthorized DLL under Control Session Manager AppCertDlls",
    ),
    (
        "windows_registry_set",
        "credential_access",
        "Appending a custom module to Control Lsa Authentication Packages",
    ),
    (
        "windows_registry_set",
        "credential_access",
        "Adding a custom SSP DLL to Control Lsa Security Packages",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Modifying Winlogon Shell registry value to append secondary payloads alongside explorer.exe",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Registering a DLL under Winlogon Notify for logon event execution",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Setting Policies System DisableTaskMgr to 1 to block Task Manager access",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Setting Policies System DisableRegistryTools to 1 to prevent registry inspection",
    ),
    (
        "windows_registry_set",
        "privilege_escalation",
        "Disabling User Account Control by setting Policies System EnableLUA to 0",
    ),
    (
        "windows_registry_set",
        "privilege_escalation",
        "Weakening UAC elevation prompts by setting ConsentPromptBehaviorAdmin to 0",
    ),
    (
        "windows_registry_set",
        "lateral_movement",
        "Enabling Remote Desktop access by setting Terminal Server fDenyTSConnections to 0",
    ),
    (
        "windows_registry_set",
        "credential_access",
        "Enabling WDigest cleartext credential caching by setting WDigest UseLogonCredential to 1",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Disabling Windows Defender real-time protection via Real-Time Protection DisableRealtimeMonitoring set to 1",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Disabling Windows Defender behavior monitoring via DisableBehaviorMonitoring set to 1",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Suppressing Windows Defender cloud sample submission via Spynet SubmitSamplesConsent set to 2",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Adding suspicious folder paths to Windows Defender Exclusions Paths registry key",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Weakening LSA protection by modifying Control Lsa RunAsPPL to 0",
    ),
    (
        "windows_registry_set",
        "lateral_movement",
        "Changing the RDP listening port under Terminal Server WinStations RDP-Tcp PortNumber",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Adding a malicious StubPath value under Active Setup Installed Components",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Modifying Session Manager BootExecute to execute unauthorized native binaries at startup",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Overwriting an existing Windows service ImagePath under CurrentControlSet Services to point to Temp or Public",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Registering an untrusted Browser Helper Object CLSID under Explorer Browser Helper Objects",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Hijacking file association handlers under Classes shell open command to execute scripts or payloads",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Modifying Windows AppInit_DLLs or LoadAppInit_DLLs to inject unsigned DLLs into user-mode processes",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Disabling Windows Firewall domain or standard profiles via FirewallPolicy EnableFirewall set to 0",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Disabling Windows Defender IOAV download scanning via DisableIOAVProtection set to 1",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Disabling SmartScreen enforcement by setting Explorer SmartScreenEnabled to Off",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Registering a malicious ServiceDll under a service Parameters subkey pointing to a user-writable directory",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Disabling Windows Error Reporting or crash dumps via Windows Error Reporting Disabled set to 1",
    ),
    (
        "windows_registry_set",
        "credential_access",
        "Registering a custom password filter DLL under Control Lsa Notification Packages",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Hijacking Terminal Server WinStations RDP-Tcp InitialProgram to run commands on RDP logon",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Disabling Event Log service startup by setting Services EventLog Start to 4",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Modifying Environment COR_PROFILER and COR_ENABLE_PROFILING values for .NET CLR profiler hijacking",
    ),
    (
        "windows_registry_set",
        "lateral_movement",
        "Weakening UAC remote restrictions via Policies System LocalAccountTokenFilterPolicy set to 1",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Registering a rogue logon script entry under Group Policy Scripts Logon",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Disabling Windows Security Center notifications via Security Center Svc AntiVirusDisableNotify set to 1",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Adding unauthorized startup entries under Policies Explorer Run pointing to user-writable paths",
    ),
    (
        "windows_registry_set",
        "credential_access",
        "Enabling Restricted Admin mode for pass-the-hash RDP via Control Lsa DisableRestrictedAdmin set to 0",
    ),
    (
        "windows_registry_set",
        "defense_evasion",
        "Shrinking Security Event Log retention via Policies Windows EventLog Security MaxSize tampering",
    ),
    (
        "windows_registry_set",
        "persistence",
        "Modifying Explorer User Shell Folders Startup to redirect the startup directory to a staging folder",
    ),
)

_LA_TOPICS: tuple[tuple[str, str, str], ...] = (
    (
        "linux_auditd",
        "persistence",
        "Editing or installing user crontabs via crontab loading a schedule file from /tmp or /dev/shm",
    ),
    (
        "linux_auditd",
        "persistence",
        "Scheduling delayed command execution using the at utility with scripts from user-writable folders",
    ),
    (
        "linux_auditd",
        "privilege_escalation",
        "Setting the SUID or SGID bit (chmod +s, chmod u+s, chmod 4755) on binaries in /tmp, /var/tmp, or /dev/shm",
    ),
    (
        "linux_auditd",
        "privilege_escalation",
        "Changing file ownership to root (chown root) on user-staged scripts or binaries",
    ),
    (
        "linux_auditd",
        "privilege_escalation",
        "Granting elevated Linux capabilities (setcap cap_setuid+ep or cap_net_raw) to non-system binaries",
    ),
    (
        "linux_auditd",
        "persistence",
        "Loading unsigned or out-of-tree kernel modules with insmod or modprobe from /tmp or /home",
    ),
    (
        "linux_auditd",
        "defense_evasion",
        "Flushing host firewall rules with iptables -F or disabling ufw outside authorized maintenance",
    ),
    (
        "linux_auditd",
        "defense_evasion",
        "Stopping or disabling security or logging daemons via systemctl stop or service stop on rsyslog, wazuh, or ossec",
    ),
    (
        "linux_auditd",
        "defense_evasion",
        "Purging system journal logs using journalctl --vacuum-time or --vacuum-size",
    ),
    (
        "linux_auditd",
        "defense_evasion",
        "Securely wiping log or evidence files with shred or srm under /var/log or user home directories",
    ),
    (
        "linux_auditd",
        "defense_evasion",
        "Recursively deleting log directories (rm -rf /var/log) to erase intrusion trails",
    ),
    (
        "linux_auditd",
        "credential_access",
        "Reading raw disk devices or /proc/kcore with dd into staging paths",
    ),
    (
        "linux_auditd",
        "credential_access",
        "Running packet sniffers (tcpdump or tshark) writing captures to /tmp or /dev/shm",
    ),
    (
        "linux_auditd",
        "discovery",
        "Running network socket reconnaissance (ss -tulpn or netstat -antp) from web server or service accounts",
    ),
    (
        "linux_auditd",
        "discovery",
        "Enumerating routing tables and neighbor caches (ip route, ip neigh, arp -a) from web application parents",
    ),
    (
        "linux_auditd",
        "credential_access",
        "Reading /etc/shadow or /etc/gshadow using cat, head, tail, or less by non-backup processes",
    ),
    (
        "linux_auditd",
        "discovery",
        "Dumping user account databases with getent passwd or getent shadow from web or container processes",
    ),
    (
        "linux_auditd",
        "persistence",
        "Generating SSH keys (ssh-keygen) or appending keys into authorized_keys from unusual processes",
    ),
    (
        "linux_auditd",
        "privilege_escalation",
        "Modifying /etc/sudoers or /etc/sudoers.d/ via visudo, tee, or shell redirection",
    ),
    (
        "linux_auditd",
        "privilege_escalation",
        "Invoking pkexec from non-interactive or web-server parent processes to escalate privileges",
    ),
    (
        "linux_auditd",
        "privilege_escalation",
        "Switching user context to root via su - or su root from service accounts (www-data, nginx, apache)",
    ),
    (
        "linux_auditd",
        "discovery",
        "Checking sudo privileges (sudo -l) from web server or non-interactive service processes",
    ),
    (
        "linux_auditd",
        "execution",
        "Piping downloaded remote scripts directly from curl into bash or sh (curl ... | bash)",
    ),
    (
        "linux_auditd",
        "command_and_control",
        "Executing inline perl -e socket one-liners to establish reverse shells",
    ),
    (
        "linux_auditd",
        "command_and_control",
        "Executing inline ruby -rsocket one-liners to open outbound interactive shells",
    ),
    (
        "linux_auditd",
        "command_and_control",
        "Executing inline php -r fsockopen reverse shell commands from CLI or web processes",
    ),
    (
        "linux_auditd",
        "command_and_control",
        "Executing awk /inet/tcp/ reverse shell one-liners for command and control",
    ),
    (
        "linux_auditd",
        "command_and_control",
        "Creating named pipes with mkfifo in /tmp or /dev/shm to relay interactive shells",
    ),
    (
        "linux_auditd",
        "execution",
        "Launching backgrounded payloads from /tmp or /dev/shm via nohup",
    ),
    (
        "linux_auditd",
        "collection",
        "Archiving /etc or /home directories with tar or zip into /tmp or /dev/shm for staging",
    ),
    (
        "linux_auditd",
        "collection",
        "Encrypting staged archives in /tmp using gpg or openssl enc prior to exfiltration",
    ),
    (
        "linux_auditd",
        "defense_evasion",
        "Removing scheduled audit or monitoring cron jobs using crontab -r",
    ),
    (
        "linux_auditd",
        "defense_evasion",
        "Using mount -o bind over /proc/ PID directories to hide running malicious processes",
    ),
    (
        "linux_auditd",
        "credential_access",
        "Attaching strace -p to sshd, sudo, or su processes to intercept credentials",
    ),
    (
        "linux_auditd",
        "credential_access",
        "Attaching gdb -p to running authentication daemons or password managers to inspect memory",
    ),
    (
        "linux_auditd",
        "persistence",
        "Writing persistence entries into /etc/cron.d/, /etc/cron.hourly/, or /etc/rc.local referencing /dev/shm",
    ),
    (
        "linux_auditd",
        "privilege_escalation",
        "Launching privileged container escapes via docker run --privileged mounting the host root filesystem",
    ),
    (
        "linux_auditd",
        "privilege_escalation",
        "Entering host namespaces using nsenter --target 1 --mount --uts --ipc --net --pid",
    ),
    (
        "linux_auditd",
        "privilege_escalation",
        "Creating isolated user or mount namespaces via unshare -rm from unprivileged sessions",
    ),
    (
        "linux_auditd",
        "defense_evasion",
        "Clearing shell command history via history -c, unset HISTFILE, or truncating .bash_history",
    ),
    (
        "linux_auditd",
        "defense_evasion",
        "Timestomping files in /tmp, /usr/local/bin, or /var/www using touch -r or touch -d",
    ),
    (
        "linux_auditd",
        "command_and_control",
        "Opening outbound reverse shells using nc or ncat with -e or -c execution flags",
    ),
)

# Interleave topics round-robin across all 4 schemas so any [start_index:start_index+count] slice is balanced.
SCENARIO_TOPICS: list[tuple[str, str, str]] = [
    topic for group in zip(_WPC_TOPICS, _WNC_TOPICS, _WRS_TOPICS, _LA_TOPICS, strict=True) for topic in group
]

_VARIANT_DIRECTIVES: tuple[str, ...] = (
    "Enterprise workstation focus: cover common flag spellings and exclude legitimate IT admin or backup service accounts.",
    "Evasion-aware focus: include alternate command flags, mixed paths, or staging directories while excluding CI/CD automation.",
    "Parent or user-context focus: tighten detection around anomalous parent processes or standard users and exclude scheduled maintenance.",
    "Multi-selection precision focus: use structured selection_* and filter_* blocks so noisy administrative lookalikes never alert.",
    "Post-exploitation staging focus: detect suspicious user-writable paths or external RFC 5737 endpoints while excluding approved monitoring agents.",
    "Boundary-enforcement focus: require strict path, port, or registry subkey scoping with near-miss benign service decoys.",
    "Multi-variant coverage focus: match at least two realistic attacker invocation styles while excluding internal corp.local infrastructure.",
    "SOC tuning focus: craft realistic developer and operations hard-negative decoys that share the same binary or key prefix.",
)

_SYNTH_SYSTEM_PROMPT = (
    "You are a senior defensive detection engineer creating synthetic, pySigma-verified benchmark scenarios. "
    "Output ONLY one valid JSON object with no extra prose outside the JSON object. "
    "Use only RFC 2606 / RFC 5737 safe placeholder domains (.example, .test, .corp.local), "
    "RFC 5737 external IPs (192.0.2.x, 198.51.100.x, 203.0.113.x), RFC 1918 internal IPs (10.x, 172.16.x, 192.168.x), "
    "and fictional corporate usernames. Never include real personal data, real emails, real domains, or API keys."
)


@dataclass(frozen=True)
class HeldOutTarget:
    """Precomputed contamination fingerprint for one held-out eval or fresh scenario."""

    target_id: str
    prompt_norm: str
    prompt_ngrams: set[tuple[str, ...]]
    ast_sig: set[str]


def _slugify(text: str, max_len: int = 36) -> str:
    """Turn a topic description into a compact ASCII identifier slug."""
    slug = _SLUG_RE.sub("_", text.lower()).strip("_")
    return slug[:max_len].strip("_") or "topic"


def _keyword_matches(text_lower: str, keyword: str) -> bool:
    """Check whether a forbidden eval/fresh keyword appears in a topic string."""
    kw = keyword.lower()
    if kw.isalnum():
        return re.search(rf"\b{re.escape(kw)}\b", text_lower) is not None
    return kw in text_lower


def audit_scenario_topics() -> dict[str, Any]:
    """Validate SCENARIO_TOPICS balance, uniqueness, and strict disjointness from eval/fresh families."""
    schema_counts = Counter(schema_name for schema_name, _, _ in SCENARIO_TOPICS)
    tactic_counts = Counter(tactic for _, tactic, _ in SCENARIO_TOPICS)
    unique_topics = {(schema_name, desc.strip().lower()) for schema_name, _, desc in SCENARIO_TOPICS}

    overlaps: list[dict[str, str]] = []
    invalid_schemas: list[str] = []
    for idx, (schema_name, tactic, desc) in enumerate(SCENARIO_TOPICS):
        if schema_name not in SCHEMAS:
            invalid_schemas.append(f"{idx}:{schema_name}")
            continue
        desc_lower = f"{tactic} {desc}".lower()
        for kw in _FORBIDDEN_EVAL_FRESH_KEYWORDS.get(schema_name, ()):
            if _keyword_matches(desc_lower, kw):
                overlaps.append({"index": str(idx), "schema": schema_name, "keyword": kw, "topic": desc})

    min_per_schema = min(schema_counts.get(s, 0) for s in SCHEMAS)
    max_per_schema = max(schema_counts.get(s, 0) for s in SCHEMAS)
    ok = (
        len(SCENARIO_TOPICS) >= 160
        and len(unique_topics) == len(SCENARIO_TOPICS)
        and not invalid_schemas
        and not overlaps
        and min_per_schema >= 40
        and min_per_schema == max_per_schema
    )
    return {
        "ok": ok,
        "total_topics": len(SCENARIO_TOPICS),
        "unique_topics": len(unique_topics),
        "eval_family_count": len(EVAL_FAMILY_IDS),
        "fresh_family_count": len(FRESH_FAMILY_IDS),
        "schema_counts": {name: schema_counts.get(name, 0) for name in SCHEMAS},
        "tactic_counts": dict(sorted(tactic_counts.items())),
        "invalid_schemas": invalid_schemas,
        "eval_fresh_keyword_overlaps": overlaps,
    }


def build_held_out_index(
    *,
    eval_seed: int = 42,
    fresh_seeds: tuple[int, ...] = (42, 1337, 9999),
) -> list[HeldOutTarget]:
    """Precompute prompt 5-grams and Sigma AST signatures for held-out eval (100) and fresh (60 x 3)."""
    targets: list[HeldOutTarget] = []
    for sc in generate_scenarios("eval", seed=eval_seed, count=100, include_oracle=True):
        prompt = format_user_prompt(sc)
        targets.append(
            HeldOutTarget(
                target_id=f"eval:{sc['scenario_id']}",
                prompt_norm=prompt.strip().lower(),
                prompt_ngrams=_ngrams(_normalize_text(_strip_schema_footer(prompt))),
                ast_sig=_sigma_value_signature(sc["oracle_yaml"]),
            )
        )
    for fseed in fresh_seeds:
        for sc in generate_scenarios("fresh", seed=fseed, count=60, include_oracle=True):
            prompt = format_user_prompt(sc)
            targets.append(
                HeldOutTarget(
                    target_id=f"fresh:{fseed}:{sc['scenario_id']}",
                    prompt_norm=prompt.strip().lower(),
                    prompt_ngrams=_ngrams(_normalize_text(_strip_schema_footer(prompt))),
                    ast_sig=_sigma_value_signature(sc["oracle_yaml"]),
                )
            )
    return targets


def _parse_env_file(env_file: str) -> dict[str, str]:
    """Read KEY=VALUE assignments from a local .env file without logging values."""
    values: dict[str, str] = {}
    with open(env_file, encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key:
                values[key] = val
    return values


def load_api_key(provider: str, env_file: str | None) -> str:
    """Resolve the partner API key from --env_file first, then os.environ, never printing the value."""
    _, env_name = PROVIDER_ENDPOINTS[provider]
    if env_file:
        env_path = Path(env_file)
        if not env_path.is_file():
            raise FileNotFoundError(f"Specified --env_file does not exist: {env_file}")
        file_vars = _parse_env_file(env_file)
        val = file_vars.get(env_name, "").strip()
        if val:
            return val
    val = os.environ.get(env_name, "").strip()
    if not val:
        raise RuntimeError(f"API key {env_name} not found in --env_file or environment for provider {provider!r}.")
    return val


def extract_message_content(content: Any) -> str:
    """Extract text from both OpenAI string content and Mistral list-of-blocks message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strip reasoning tags or markdown fences and parse a single JSON object from model output."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    if not cleaned:
        raise ValueError("Empty model response.")

    for match in reversed(list(_JSON_FENCE_RE.finditer(cleaned))):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    start = cleaned.find("{")
    while start != -1:
        try:
            parsed, _ = decoder.raw_decode(cleaned[start:])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        start = cleaned.find("{", start + 1)

    raise ValueError("Could not extract a valid JSON object from model response.")


def call_chat_api(
    *,
    url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None = None,
    timeout_s: float = 120.0,
    max_retries: int = 4,
) -> str:
    """Call an OpenAI-compatible partner API with exponential backoff on transient errors."""
    body_obj: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        body_obj["reasoning_effort"] = reasoning_effort
    payload = json.dumps(body_obj).encode("utf-8")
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
            message = choices[0].get("message") or {}
            text = extract_message_content(message.get("content"))
            if not text.strip():
                raise ValueError("API response message content was empty.")
            return text
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
        ) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            if attempt + 1 >= max_retries:
                break
            sleep_s = min(30.0, (2.0**attempt) + random.uniform(0.1, 0.8))
            logger.warning(
                "API call failed (attempt %d/%d): %s; retrying in %.1fs",
                attempt + 1,
                max_retries,
                type(exc).__name__,
                sleep_s,
            )
            time.sleep(sleep_s)
    raise RuntimeError(f"Chat API failed after {max_retries} attempts: {last_err}")


def _build_synthesis_prompt(
    *,
    schema_name: str,
    tactic: str,
    topic_description: str,
    variant_idx: int,
    rng: random.Random,
) -> str:
    """Create a schema-grounded synthesis prompt for one defensive scenario topic and variant."""
    schema = SCHEMAS[schema_name]
    fields_spec = "\n".join(f"  - {name}: {sql_type}" for name, sql_type in schema.fields)
    directive = _VARIANT_DIRECTIVES[variant_idx % len(_VARIANT_DIRECTIVES)]
    ext_octet = rng.randint(10, 220)
    int_octet = rng.randint(10, 220)
    host_num = rng.randint(11, 98)

    schema_notes: list[str] = []
    if schema_name == "windows_registry_set":
        schema_notes.append('For windows_registry_set, EventType must be "SetValue" on every event.')
    elif schema_name == "windows_network_connection":
        schema_notes.append(
            'For windows_network_connection, Initiated must be "true" or "false" and DestinationPort must be an integer.'
        )
    elif schema_name == "linux_auditd":
        schema_notes.append("For linux_auditd, uid and auid must be integers (such as 0, 33, 1000, 1001).")

    extra_notes = "\n".join(f"- {note}" for note in schema_notes)
    return (
        f"Synthesize one complete, realistic defensive cyber-detection scenario for Sigma rule authoring and repair.\n\n"
        f"Target schema: {schema_name} ({schema.description})\n"
        f"MITRE ATT&CK tactic: {tactic}\n"
        f"Detection topic: {topic_description}\n"
        f"Variant index: {variant_idx}\n"
        f"Variation angle: {directive}\n"
        f"Suggested fictional environment seeds: host WKSTN-{host_num:02d} / SRV-{host_num:02d}, "
        f"internal IP 10.24.{int_octet}.x, external IP 198.51.100.{ext_octet} or 203.0.113.{ext_octet}, "
        f"domains *.corp.local (internal) and *.example / *.test (external).\n\n"
        f"Required Sigma logsource (use EXACTLY these keys and values):\n"
        f"{schema.format_logsource_yaml()}\n\n"
        f"Allowed schema fields (EVERY event must contain ALL of these keys, and Sigma detection may ONLY reference these fields):\n"
        f"{fields_spec}\n\n"
        f"Strict validation rules:\n"
        f"- Output a SINGLE JSON object with keys: schema, title, description, requirements, reference_sigma_yaml, "
        f"attack_events, hard_negative_events, background_events.\n"
        f'- schema must be exactly "{schema_name}".\n'
        f"- requirements must be a JSON array of 2 to 5 concise strings stating detection criteria and required exclusions.\n"
        f"- reference_sigma_yaml must be valid pySigma YAML compatible with pySigma-backend-sqlite:\n"
        f"  * Include title, status (test, experimental, or stable; NEVER production), description, logsource, detection, level.\n"
        f"  * Use ONLY the allowed schema fields; no bare/fieldless keyword lists.\n"
        f"  * Use only SQLite-compatible modifiers: |contains, |startswith, |endswith, |all, |re. "
        f"Do NOT use |cidr, |base64, |windash, or |expand.\n"
        f"  * Never repeat the same YAML key inside one mapping; use Field|contains|all with a list.\n"
        f"  * Include at least one selection block and at least one filter_* exclusion block in detection.\n"
        f"- attack_events: provide 8 distinct malicious events (minimum 6). Every attack event MUST match reference_sigma_yaml.\n"
        f"- hard_negative_events: provide 8 distinct benign lookalike events (minimum 6) that exercise the required exclusions "
        f"or near-miss boundaries and MUST NOT match reference_sigma_yaml.\n"
        f"- background_events: provide 12 distinct routine enterprise baseline events (minimum 10) for {schema_name} that MUST NOT match.\n"
        f"{extra_notes}\n"
        f"Return ONLY the raw JSON object."
    )


def _coerce_event(raw_event: Any, schema: LogSchema) -> dict[str, Any] | None:
    """Validate and coerce one synthesized event to match schema field names and SQLite types."""
    if not isinstance(raw_event, dict):
        return None
    coerced: dict[str, Any] = {}
    for field_name, sql_type in schema.fields:
        if field_name not in raw_event or raw_event[field_name] is None:
            return None
        val = raw_event[field_name]
        if sql_type == "INTEGER":
            if isinstance(val, bool):
                return None
            try:
                coerced[field_name] = int(val)
            except (TypeError, ValueError):
                return None
        else:
            if isinstance(val, (dict, list)):
                return None
            if isinstance(val, bool):
                coerced[field_name] = "true" if val else "false"
            else:
                coerced[field_name] = str(val)
    return coerced


def _event_fingerprint(event: dict[str, Any], schema: LogSchema) -> tuple[Any, ...]:
    """Build a hashable tuple of all schema field values for collision detection."""
    return tuple(event[name] for name in schema.field_names)


def validate_synthesized_scenario(
    raw_obj: dict[str, Any],
    *,
    scenario_id: str,
    expected_schema: str,
    tactic: str,
    topic_description: str,
    topic_idx: int,
    variant_idx: int,
    provider: str,
    model: str,
    rng: random.Random,
    held_out_targets: list[HeldOutTarget],
    ngram_threshold: float = 0.45,
    ast_threshold: float = 0.70,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run all deterministic schema, pySigma, repair, PII/secret, and contamination gates."""
    if not isinstance(raw_obj, dict):
        return None, "response_not_json_object"

    raw_schema = str(raw_obj.get("schema") or "").strip().lower()
    schema_aliases = {
        "process_creation": "windows_process_creation",
        "network_connection": "windows_network_connection",
        "registry_set": "windows_registry_set",
        "auditd": "linux_auditd",
        "linux_audit": "linux_auditd",
    }
    schema_name = schema_aliases.get(raw_schema, raw_schema) or expected_schema
    if schema_name not in SCHEMAS or schema_name != expected_schema:
        return None, f"schema_mismatch:{raw_schema!r}!=expected:{expected_schema!r}"
    schema = SCHEMAS[schema_name]

    title = str(raw_obj.get("title") or "").strip()
    description = str(raw_obj.get("description") or "").strip()
    if len(title) < 8:
        return None, "invalid_title"
    if len(description) < 20:
        return None, "invalid_description"

    req_raw = raw_obj.get("requirements")
    if not isinstance(req_raw, list) or not (2 <= len(req_raw) <= 5):
        return None, "invalid_requirements_count"
    requirements = [str(item).strip() for item in req_raw if isinstance(item, str) and item.strip()]
    if len(requirements) != len(req_raw):
        return None, "invalid_requirements_entry"

    reference_sigma_yaml = str(raw_obj.get("reference_sigma_yaml") or "").strip()
    if not reference_sigma_yaml:
        return None, "missing_reference_sigma_yaml"

    attack_raw = raw_obj.get("attack_events")
    hard_neg_raw = raw_obj.get("hard_negative_events")
    bg_raw = raw_obj.get("background_events")
    if not (isinstance(attack_raw, list) and isinstance(hard_neg_raw, list) and isinstance(bg_raw, list)):
        return None, "events_not_lists"

    attack_events: list[dict[str, Any]] = []
    for ev in attack_raw:
        coerced = _coerce_event(ev, schema)
        if coerced is None:
            return None, "invalid_attack_event_fields"
        attack_events.append(coerced)

    hard_negative_events: list[dict[str, Any]] = []
    for ev in hard_neg_raw:
        coerced = _coerce_event(ev, schema)
        if coerced is None:
            return None, "invalid_hard_negative_event_fields"
        hard_negative_events.append(coerced)

    background_events: list[dict[str, Any]] = []
    for ev in bg_raw:
        coerced = _coerce_event(ev, schema)
        if coerced is None:
            return None, "invalid_background_event_fields"
        background_events.append(coerced)

    if len(attack_events) < 6:
        return None, f"too_few_attack_events:{len(attack_events)}"
    if len(hard_negative_events) < 6:
        return None, f"too_few_hard_negative_events:{len(hard_negative_events)}"
    if len(background_events) < 10:
        return None, f"too_few_background_events:{len(background_events)}"

    pos_fps = {_event_fingerprint(ev, schema) for ev in attack_events}
    neg_fps = {_event_fingerprint(ev, schema) for ev in (hard_negative_events + background_events)}
    if pos_fps & neg_fps:
        return None, "attack_benign_event_collision"

    combined: list[dict[str, Any]] = []
    for ev in attack_events:
        combined.append({"label": 1, "hard_negative": False, **ev})
    for ev in hard_negative_events:
        combined.append({"label": 0, "hard_negative": True, **ev})
    for ev in background_events:
        combined.append({"label": 0, "hard_negative": False, **ev})
    rng.shuffle(combined)

    all_events: list[dict[str, Any]] = []
    for ev_idx, ev in enumerate(combined, start=1):
        row: dict[str, Any] = {
            "event_id": ev_idx,
            "label": int(ev["label"]),
            "hard_negative": bool(ev["hard_negative"]),
        }
        for fname in schema.field_names:
            row[fname] = ev[fname]
        all_events.append(row)

    triage_samples, scored_events = split_triage_samples(all_events, schema_name, rng)
    scored_pos = sum(1 for e in scored_events if int(e["label"]) == 1)
    scored_neg = sum(1 for e in scored_events if int(e["label"]) == 0)
    if scored_pos < 4:
        return None, f"too_few_scored_positives:{scored_pos}"
    if scored_neg < 10:
        return None, f"too_few_scored_negatives:{scored_neg}"
    if not triage_samples.get("attack_examples") or not triage_samples.get("benign_examples"):
        return None, "empty_triage_samples"

    full_scenario: dict[str, Any] = {
        "scenario_id": scenario_id,
        "schema": schema_name,
        "title": title,
        "description": description,
        "requirements": requirements,
        "triage_samples": triage_samples,
        "events": all_events,
        "task_type": "author",
    }
    full_score = score_rule(reference_sigma_yaml, full_scenario)
    if not (
        full_score.strict_pass
        and full_score.recall == 1.0
        and full_score.fpr == 0.0
        and full_score.valid_sigma
        and full_score.logsource_match
        and full_score.fields_valid
    ):
        return (
            None,
            f"full_score_failed:valid_sigma={full_score.valid_sigma},logsource={full_score.logsource_match},"
            f"fields={full_score.fields_valid},tp={full_score.tp},fn={full_score.fn},fp={full_score.fp},"
            f"err={full_score.error}",
        )

    scored_scenario = dict(full_scenario)
    scored_scenario["events"] = scored_events
    scored_score = score_rule(reference_sigma_yaml, scored_scenario)
    if not (
        scored_score.strict_pass
        and scored_score.recall == 1.0
        and scored_score.fpr == 0.0
        and scored_score.valid_sigma
        and scored_score.logsource_match
        and scored_score.fields_valid
    ):
        return (
            None,
            f"scored_events_failed:tp={scored_score.tp},fn={scored_score.fn},fp={scored_score.fp},"
            f"err={scored_score.error}",
        )

    clean_yaml = (scored_score.extracted_yaml or reference_sigma_yaml).strip()
    repair_info = build_repair_variant(clean_yaml, scored_scenario, triage_samples, rng)
    broken_yaml = str(repair_info.get("broken_yaml") or "").strip()
    if not broken_yaml:
        return None, "repair_variant_empty"
    broken_score = score_rule(broken_yaml, scored_scenario)
    if broken_score.strict_pass:
        return None, "repair_variant_still_strict_pass"

    family_id = f"synth_{_SCHEMA_SHORT_NAMES[schema_name]}_{_slugify(topic_description)}"
    record: dict[str, Any] = {
        "scenario_id": scenario_id,
        "split": "train_synth",
        "family_id": family_id,
        "topic_index": topic_idx,
        "variant_idx": variant_idx,
        "schema": schema_name,
        "tactic": tactic,
        "topic": topic_description,
        "provider": provider,
        "model": model,
        "title": title,
        "description": description,
        "requirements": requirements,
        "oracle_yaml": clean_yaml,
        "reference_sigma_yaml": clean_yaml,
        "triage_samples": triage_samples,
        "events": scored_events,
        "broken_yaml": broken_yaml,
        "flaw_kind": repair_info["flaw_kind"],
        "flaw_summary": repair_info["flaw_summary"],
        "score_full": full_score.to_dict(),
        "score_eval": scored_score.to_dict(),
    }

    serialized = json.dumps(record, ensure_ascii=False)
    pii_findings = scan_text_for_secrets_and_pii(serialized)
    if pii_findings:
        return None, f"secret_or_pii:{','.join(sorted(set(pii_findings)))}"

    author_prompt = format_user_prompt({**record, "task_type": "author"})
    repair_prompt = format_user_prompt({**record, "task_type": "repair"})
    for prompt_label, prompt_text in (("author", author_prompt), ("repair", repair_prompt)):
        prompt_pii = scan_text_for_secrets_and_pii(prompt_text)
        if prompt_pii:
            return None, f"prompt_secret_or_pii:{prompt_label}:{','.join(sorted(set(prompt_pii)))}"

    cand_ast = _sigma_value_signature(clean_yaml)
    prompt_views = [
        (p.strip().lower(), _ngrams(_normalize_text(_strip_schema_footer(p)))) for p in (author_prompt, repair_prompt)
    ]
    for target in held_out_targets:
        for p_norm, p_ngrams in prompt_views:
            if p_norm == target.prompt_norm:
                return None, f"exact_contamination:{target.target_id}"
            sim = _jaccard(p_ngrams, target.prompt_ngrams)
            if sim >= ngram_threshold:
                return None, f"ngram_contamination:{target.target_id}:{sim:.3f}"
        if cand_ast and target.ast_sig:
            ast_sim = len(cand_ast & target.ast_sig) / len(cand_ast | target.ast_sig)
            if ast_sim >= ast_threshold:
                return None, f"ast_contamination:{target.target_id}:{ast_sim:.3f}"

    return record, None


def synthesize_one_scenario(
    *,
    global_idx: int,
    provider: str,
    model: str,
    api_key: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
    timeout_s: float,
    max_attempts: int,
    held_out_targets: list[HeldOutTarget],
    ngram_threshold: float,
    ast_threshold: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """Generate and validate one synthesized scenario with optional feedback-guided retry."""
    topic_idx = global_idx % len(SCENARIO_TOPICS)
    variant_idx = global_idx // len(SCENARIO_TOPICS)
    schema_name, tactic, topic_description = SCENARIO_TOPICS[topic_idx]
    scenario_id = f"synth-{global_idx:05d}-{_SCHEMA_SHORT_NAMES[schema_name]}-v{variant_idx}"
    url, _ = PROVIDER_ENDPOINTS[provider]

    prompt_rng = random.Random(seed * 1_000_003 + global_idx * 97 + 13)
    user_prompt = _build_synthesis_prompt(
        schema_name=schema_name,
        tactic=tactic,
        topic_description=topic_description,
        variant_idx=variant_idx,
        rng=prompt_rng,
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYNTH_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    last_reason = "unknown_error"
    for attempt in range(max(1, max_attempts)):
        try:
            raw_text = call_chat_api(
                url=url,
                api_key=api_key,
                model=model,
                messages=messages,
                temperature=temperature if attempt == 0 else max(0.2, temperature - 0.2),
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                timeout_s=timeout_s,
            )
            raw_obj = extract_json_object(raw_text)
        except Exception as exc:
            last_reason = f"api_or_json_error:{type(exc).__name__}:{exc}"
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            continue

        val_rng = random.Random(seed * 1_000_033 + global_idx * 131 + attempt)
        record, reason = validate_synthesized_scenario(
            raw_obj,
            scenario_id=scenario_id,
            expected_schema=schema_name,
            tactic=tactic,
            topic_description=topic_description,
            topic_idx=topic_idx,
            variant_idx=variant_idx,
            provider=provider,
            model=model,
            rng=val_rng,
            held_out_targets=held_out_targets,
            ngram_threshold=ngram_threshold,
            ast_threshold=ast_threshold,
        )
        if record is not None:
            return record, None

        last_reason = reason or "validation_failed"
        if attempt + 1 < max_attempts:
            messages = [
                {"role": "system", "content": _SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": raw_text},
                {
                    "role": "user",
                    "content": (
                        f"Your JSON scenario failed deterministic validation ({last_reason}). "
                        "Fix the issue so the Sigma rule parses with pySigma, compiles to SQLite, "
                        "matches 100% of attack_events (recall=1.0), matches 0% of hard_negative_events and "
                        "background_events (fpr=0.0), includes all required schema fields with valid types, "
                        "and contains no secrets or real PII. Return ONLY the corrected JSON object."
                    ),
                },
            ]

    return None, last_reason


def _load_existing_ids(output_path: Path) -> set[str]:
    """Load already-synthesized scenario_ids from an existing JSONL output for resume support."""
    existing_ids: set[str] = set()
    if not output_path.is_file():
        return existing_ids
    with open(output_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sc_id = rec.get("scenario_id")
            if isinstance(sc_id, str) and sc_id:
                existing_ids.add(sc_id)
    return existing_ids


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for partner-API defensive scenario synthesis."""
    parser = argparse.ArgumentParser(
        description="Synthesize pySigma-verified defensive detection scenarios across partner APIs for ft-inkling."
    )
    parser.add_argument(
        "--provider",
        choices=("nebius", "baseten", "mistral"),
        required=True,
        help="Partner LLM API provider.",
    )
    parser.add_argument("--model", required=True, help="Model ID served by the selected provider.")
    parser.add_argument(
        "--env_file",
        default=None,
        help="Optional .env file containing NEBIUS_API_KEY, BASETEN_API_KEY, or MISTRAL_API_KEY.",
    )
    parser.add_argument("--count", type=int, default=300, help="Number of scenario indices to attempt.")
    parser.add_argument(
        "--start_index",
        type=int,
        default=0,
        help="Starting global topic/variant index (use disjoint ranges to shard across providers).",
    )
    parser.add_argument("--concurrency", type=int, default=8, help="Number of concurrent API worker threads.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for sampling and splitting.")
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSONL path (resumable by scenario_id; required unless --dry_run is set).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Audit and display topic distribution without calling any API.",
    )
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature for synthesis.")
    parser.add_argument("--max_tokens", type=int, default=6144, help="Maximum completion tokens per API call.")
    parser.add_argument(
        "--reasoning_effort",
        default=None,
        help="Optional reasoning_effort passed to reasoning-capable APIs (e.g. 'low').",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds.")
    parser.add_argument("--max_attempts", type=int, default=2, help="Max generation attempts per scenario index.")
    parser.add_argument(
        "--ngram_threshold",
        type=float,
        default=0.45,
        help="Reject scenario if prompt 5-gram Jaccard vs eval/fresh is >= this threshold.",
    )
    parser.add_argument(
        "--ast_threshold",
        type=float,
        default=0.70,
        help="Reject scenario if Sigma AST Jaccard vs eval/fresh is >= this threshold.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run dry-run topic audit or synthesize and validate defensive scenarios to JSONL."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser().parse_args(argv)

    topic_audit = audit_scenario_topics()
    if args.dry_run:
        slice_schemas = Counter(
            SCENARIO_TOPICS[idx % len(SCENARIO_TOPICS)][0]
            for idx in range(args.start_index, args.start_index + max(0, args.count))
        )
        variants_covered = sorted(
            {idx // len(SCENARIO_TOPICS) for idx in range(args.start_index, args.start_index + max(0, args.count))}
        )
        dry_report = {
            "dry_run": True,
            "provider": args.provider,
            "model": args.model,
            "start_index": args.start_index,
            "count": args.count,
            "planned_slice_schema_counts": {name: slice_schemas.get(name, 0) for name in SCHEMAS},
            "planned_variant_indices": variants_covered,
            "topic_audit": topic_audit,
        }
        sys.stdout.write(json.dumps(dry_report, indent=2) + "\n")
        return 0 if topic_audit["ok"] else 1

    if not topic_audit["ok"]:
        raise RuntimeError(f"SCENARIO_TOPICS failed disjointness/balance audit: {topic_audit}")
    if not args.output:
        raise ValueError("--output is required unless --dry_run is specified.")
    if args.count < 0 or args.start_index < 0:
        raise ValueError("--count and --start_index must be non-negative.")

    api_key = load_api_key(args.provider, args.env_file)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = _load_existing_ids(output_path)

    indices = list(range(args.start_index, args.start_index + args.count))
    pending_indices: list[int] = []
    for idx in indices:
        schema_name = SCENARIO_TOPICS[idx % len(SCENARIO_TOPICS)][0]
        variant_idx = idx // len(SCENARIO_TOPICS)
        sc_id = f"synth-{idx:05d}-{_SCHEMA_SHORT_NAMES[schema_name]}-v{variant_idx}"
        if sc_id not in existing_ids:
            pending_indices.append(idx)

    logger.info(
        "Synthesizing %d pending scenarios (total requested=%d, resumed=%d, provider=%s, model=%s).",
        len(pending_indices),
        len(indices),
        len(indices) - len(pending_indices),
        args.provider,
        args.model,
    )

    held_out_targets = build_held_out_index()
    logger.info("Loaded %d held-out eval/fresh contamination fingerprints.", len(held_out_targets))

    t0 = time.monotonic()
    accepted = 0
    rejected = 0
    rejection_reasons: Counter[str] = Counter()
    accepted_by_schema: Counter[str] = Counter()

    if pending_indices:
        with (
            open(output_path, "a", encoding="utf-8") as out_handle,
            concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool,
        ):
            future_map = {
                pool.submit(
                    synthesize_one_scenario,
                    global_idx=idx,
                    provider=args.provider,
                    model=args.model,
                    api_key=api_key,
                    seed=args.seed,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    timeout_s=args.timeout,
                    max_attempts=args.max_attempts,
                    held_out_targets=held_out_targets,
                    ngram_threshold=args.ngram_threshold,
                    ast_threshold=args.ast_threshold,
                ): idx
                for idx in pending_indices
            }
            done = 0
            for fut in concurrent.futures.as_completed(future_map):
                idx = future_map[fut]
                done += 1
                try:
                    record, reason = fut.result()
                except Exception as exc:
                    rejected += 1
                    reason_key = f"exception:{type(exc).__name__}"
                    rejection_reasons[reason_key] += 1
                    logger.error("Index %d failed with exception: %s", idx, exc)
                    continue

                if record is not None:
                    out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_handle.flush()
                    accepted += 1
                    accepted_by_schema[str(record["schema"])] += 1
                else:
                    rejected += 1
                    bucket = (reason or "unknown").split(":", 1)[0]
                    rejection_reasons[bucket] += 1
                    logger.debug("Index %d rejected: %s", idx, reason)

                if done % 25 == 0 or done == len(pending_indices):
                    logger.info(
                        "Progress: %d/%d finished (accepted=%d, rejected=%d).",
                        done,
                        len(pending_indices),
                        accepted,
                        rejected,
                    )

    summary = {
        "provider": args.provider,
        "model": args.model,
        "output": str(output_path),
        "start_index": args.start_index,
        "count": args.count,
        "resumed_skipped": len(indices) - len(pending_indices),
        "attempted": len(pending_indices),
        "accepted": accepted,
        "rejected": rejected,
        "accepted_by_schema": {name: accepted_by_schema.get(name, 0) for name in SCHEMAS},
        "rejection_reasons": dict(rejection_reasons.most_common(15)),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
