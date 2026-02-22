"""Infrastructure NLP task definitions and evaluation datasets.

Each task defines:
  - A structured prompt template
  - Expected output schema
  - Ground-truth samples for benchmarking
  - Scoring function (exact match, partial credit, or semantic similarity)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskType(Enum):
    """Categories of infrastructure NLP tasks."""

    CONFIG_PARSING = "config_parsing"
    LOG_CLASSIFICATION = "log_classification"
    CVE_ANALYSIS = "cve_analysis"
    INTENT_EXTRACTION = "intent_extraction"


@dataclass(frozen=True)
class Sample:
    """A single evaluation sample with input, expected output, and metadata."""

    task_type: TaskType
    input_text: str
    expected_output: dict[str, Any]
    difficulty: str = "medium"
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskDefinition:
    """Complete task specification including prompt template and samples."""

    task_type: TaskType
    name: str
    description: str
    prompt_template: str
    output_schema: dict[str, str]
    samples: tuple[Sample, ...] = ()


def score_exact_match(expected: dict[str, Any], predicted: dict[str, Any]) -> float:
    """Score by fraction of keys with exactly matching values.

    Args:
        expected: Ground-truth key-value pairs.
        predicted: Model-predicted key-value pairs.

    Returns:
        Float between 0.0 and 1.0 representing fraction of exact matches.
    """
    if not expected:
        return 1.0 if not predicted else 0.0
    matches = sum(1 for k in expected if predicted.get(k) == expected[k])
    return matches / len(expected)


def score_partial_credit(expected: dict[str, Any], predicted: dict[str, Any]) -> float:
    """Score with partial credit for list-valued fields.

    For list fields, credit = |intersection| / |union|.
    For scalar fields, credit = 1 if exact match else 0.

    Args:
        expected: Ground-truth key-value pairs.
        predicted: Model-predicted key-value pairs.

    Returns:
        Float between 0.0 and 1.0 representing partial credit score.
    """
    if not expected:
        return 1.0 if not predicted else 0.0

    total_credit = 0.0
    for key in expected:
        exp_val = expected[key]
        pred_val = predicted.get(key)
        if pred_val is None:
            continue
        if isinstance(exp_val, list) and isinstance(pred_val, list):
            exp_set = set(str(v) for v in exp_val)
            pred_set = set(str(v) for v in pred_val)
            union = exp_set | pred_set
            if union:
                total_credit += len(exp_set & pred_set) / len(union)
        elif exp_val == pred_val:
            total_credit += 1.0
    return total_credit / len(expected)


def parse_model_output(raw: str) -> dict[str, Any]:
    """Attempt to parse model output as JSON.

    Handles common model output quirks: markdown code fences, trailing text.

    Args:
        raw: Raw string output from a model.

    Returns:
        Parsed dictionary, or empty dict on failure.
    """
    text = raw.strip()
    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines)
    try:
        return dict(json.loads(text))
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}


# ---------------------------------------------------------------------------
# Pre-built evaluation datasets
# ---------------------------------------------------------------------------

CONFIG_PARSING_SAMPLES: tuple[Sample, ...] = (
    Sample(
        task_type=TaskType.CONFIG_PARSING,
        input_text=(
            "interface GigabitEthernet0/0\n"
            " ip address 10.0.1.1 255.255.255.0\n"
            " no shutdown\n"
            "!\n"
            "interface GigabitEthernet0/1\n"
            " ip address 192.168.1.1 255.255.255.252\n"
            " shutdown\n"
        ),
        expected_output={
            "interfaces": [
                {
                    "name": "GigabitEthernet0/0",
                    "ip": "10.0.1.1",
                    "mask": "255.255.255.0",
                    "admin_state": "up",
                },
                {
                    "name": "GigabitEthernet0/1",
                    "ip": "192.168.1.1",
                    "mask": "255.255.255.252",
                    "admin_state": "down",
                },
            ]
        },
        difficulty="easy",
        tags=("cisco", "interface"),
    ),
    Sample(
        task_type=TaskType.CONFIG_PARSING,
        input_text=(
            "ip access-list extended BLOCK_SSH\n"
            " deny tcp any any eq 22 log\n"
            " permit ip any any\n"
        ),
        expected_output={
            "acl_name": "BLOCK_SSH",
            "acl_type": "extended",
            "rules": [
                {
                    "action": "deny",
                    "protocol": "tcp",
                    "src": "any",
                    "dst": "any",
                    "dst_port": 22,
                    "log": True,
                },
                {
                    "action": "permit",
                    "protocol": "ip",
                    "src": "any",
                    "dst": "any",
                },
            ],
        },
        difficulty="medium",
        tags=("cisco", "acl"),
    ),
    Sample(
        task_type=TaskType.CONFIG_PARSING,
        input_text=(
            "router ospf 1\n"
            " network 10.0.0.0 0.0.0.255 area 0\n"
            " network 172.16.0.0 0.0.255.255 area 1\n"
            " passive-interface GigabitEthernet0/2\n"
        ),
        expected_output={
            "protocol": "ospf",
            "process_id": 1,
            "networks": [
                {"network": "10.0.0.0", "wildcard": "0.0.0.255", "area": 0},
                {"network": "172.16.0.0", "wildcard": "0.0.255.255", "area": 1},
            ],
            "passive_interfaces": ["GigabitEthernet0/2"],
        },
        difficulty="medium",
        tags=("cisco", "ospf", "routing"),
    ),
)

LOG_CLASSIFICATION_SAMPLES: tuple[Sample, ...] = (
    Sample(
        task_type=TaskType.LOG_CLASSIFICATION,
        input_text=(
            "Feb 14 03:22:11 fw01 kernel: [UFW BLOCK] IN=eth0 OUT= "
            "MAC=aa:bb:cc:dd:ee:ff SRC=203.0.113.45 DST=10.0.1.5 "
            "PROTO=TCP SPT=44231 DPT=22 WINDOW=65535 LEN=60"
        ),
        expected_output={
            "severity": "warning",
            "category": "firewall",
            "action": "block",
            "source_ip": "203.0.113.45",
            "dest_port": 22,
            "protocol": "TCP",
        },
        difficulty="easy",
        tags=("ufw", "firewall", "linux"),
    ),
    Sample(
        task_type=TaskType.LOG_CLASSIFICATION,
        input_text=(
            "Feb 14 08:15:33 web01 sshd[12045]: Failed password for "
            "invalid user admin from 198.51.100.23 port 55412 ssh2"
        ),
        expected_output={
            "severity": "critical",
            "category": "authentication",
            "action": "failed_login",
            "username": "admin",
            "source_ip": "198.51.100.23",
            "valid_user": False,
        },
        difficulty="medium",
        tags=("ssh", "brute_force", "linux"),
    ),
    Sample(
        task_type=TaskType.LOG_CLASSIFICATION,
        input_text=(
            "%LINK-3-UPDOWN: Interface GigabitEthernet0/1, changed state to down\n"
            "%LINEPROTO-5-UPDOWN: Line protocol on Interface GigabitEthernet0/1, "
            "changed state to down"
        ),
        expected_output={
            "severity": "error",
            "category": "interface",
            "action": "link_down",
            "interface": "GigabitEthernet0/1",
            "protocol_down": True,
        },
        difficulty="easy",
        tags=("cisco", "interface", "syslog"),
    ),
)

CVE_ANALYSIS_SAMPLES: tuple[Sample, ...] = (
    Sample(
        task_type=TaskType.CVE_ANALYSIS,
        input_text=(
            "CVE-2024-3400: PAN-OS GlobalProtect Gateway OS command injection. "
            "An unauthenticated attacker can execute arbitrary OS commands with "
            "root privileges on the firewall. Affected: PAN-OS 10.2, 11.0, 11.1. "
            "CVSS 3.1 Base Score: 10.0 CRITICAL. Attack vector: Network. "
            "No user interaction required."
        ),
        expected_output={
            "cve_id": "CVE-2024-3400",
            "severity": "critical",
            "cvss_score": 10.0,
            "attack_vector": "network",
            "auth_required": False,
            "user_interaction": False,
            "affected_systems": ["PAN-OS 10.2", "PAN-OS 11.0", "PAN-OS 11.1"],
            "impact": "remote_code_execution",
        },
        difficulty="medium",
        tags=("firewall", "palo_alto", "rce"),
    ),
    Sample(
        task_type=TaskType.CVE_ANALYSIS,
        input_text=(
            "CVE-2023-20198: Cisco IOS XE Web UI privilege escalation. "
            "An unauthenticated remote attacker can create an account with "
            "privilege level 15 access. Affected: IOS XE with HTTP/HTTPS "
            "server enabled. CVSS 3.1 Base Score: 10.0 CRITICAL."
        ),
        expected_output={
            "cve_id": "CVE-2023-20198",
            "severity": "critical",
            "cvss_score": 10.0,
            "attack_vector": "network",
            "auth_required": False,
            "affected_systems": ["IOS XE"],
            "impact": "privilege_escalation",
        },
        difficulty="medium",
        tags=("cisco", "ios_xe", "web_ui"),
    ),
    Sample(
        task_type=TaskType.CVE_ANALYSIS,
        input_text=(
            "CVE-2022-20699: Cisco Small Business RV Series routers SSL VPN "
            "buffer overflow. A remote unauthenticated attacker can execute "
            "arbitrary code. Affected: RV340, RV345. CVSS 3.1: 9.8 CRITICAL."
        ),
        expected_output={
            "cve_id": "CVE-2022-20699",
            "severity": "critical",
            "cvss_score": 9.8,
            "attack_vector": "network",
            "auth_required": False,
            "affected_systems": ["RV340", "RV345"],
            "impact": "remote_code_execution",
        },
        difficulty="easy",
        tags=("cisco", "vpn", "buffer_overflow"),
    ),
)

INTENT_EXTRACTION_SAMPLES: tuple[Sample, ...] = (
    Sample(
        task_type=TaskType.INTENT_EXTRACTION,
        input_text="Block all SSH traffic from the 10.0.0.0/8 subnet on the perimeter firewall",
        expected_output={
            "intent": "create_acl_rule",
            "action": "deny",
            "protocol": "tcp",
            "port": 22,
            "source": "10.0.0.0/8",
            "target_device": "perimeter_firewall",
        },
        difficulty="easy",
        tags=("acl", "firewall"),
    ),
    Sample(
        task_type=TaskType.INTENT_EXTRACTION,
        input_text=(
            "Set up OSPF area 0 on the core routers with all /30 transit "
            "links and make the server-facing interfaces passive"
        ),
        expected_output={
            "intent": "configure_routing",
            "protocol": "ospf",
            "area": 0,
            "network_type": "transit",
            "prefix_length": 30,
            "passive_mode": "server_facing",
        },
        difficulty="hard",
        tags=("ospf", "routing"),
    ),
    Sample(
        task_type=TaskType.INTENT_EXTRACTION,
        input_text="Show me all critical syslog messages from the past 24 hours on core-sw01",
        expected_output={
            "intent": "query_logs",
            "severity": "critical",
            "time_range": "24h",
            "device": "core-sw01",
        },
        difficulty="easy",
        tags=("syslog", "monitoring"),
    ),
)


def get_task_definition(task_type: TaskType) -> TaskDefinition:
    """Return the full task definition for a given task type.

    Args:
        task_type: The infrastructure NLP task category.

    Returns:
        TaskDefinition with prompt template, schema, and evaluation samples.
    """
    definitions: dict[TaskType, TaskDefinition] = {
        TaskType.CONFIG_PARSING: TaskDefinition(
            task_type=TaskType.CONFIG_PARSING,
            name="Config Parsing",
            description=(
                "Extract structured data from network device configurations. "
                "Parse interfaces, ACLs, routing protocols, and other stanzas "
                "into normalized JSON."
            ),
            prompt_template=(
                "Parse the following network configuration and extract all "
                "structured data as JSON.\n\nConfiguration:\n{input}\n\n"
                "Output valid JSON only."
            ),
            output_schema={
                "interfaces": "list of interface objects with name, ip, mask, admin_state",
                "acl_name": "access-list name if present",
                "rules": "list of ACL rule objects if present",
                "protocol": "routing protocol name if present",
                "networks": "list of network statement objects if present",
            },
            samples=CONFIG_PARSING_SAMPLES,
        ),
        TaskType.LOG_CLASSIFICATION: TaskDefinition(
            task_type=TaskType.LOG_CLASSIFICATION,
            name="Log Classification",
            description=(
                "Classify infrastructure log messages by severity, category, "
                "and extract structured fields (source IP, port, action, etc.)."
            ),
            prompt_template=(
                "Classify the following log message. Determine severity "
                "(info/warning/error/critical), category, and extract key fields.\n\n"
                "Log:\n{input}\n\nOutput valid JSON only."
            ),
            output_schema={
                "severity": "info | warning | error | critical",
                "category": "firewall | authentication | interface | system",
                "action": "specific action taken or detected",
                "source_ip": "source IP if present",
                "dest_port": "destination port if present",
            },
            samples=LOG_CLASSIFICATION_SAMPLES,
        ),
        TaskType.CVE_ANALYSIS: TaskDefinition(
            task_type=TaskType.CVE_ANALYSIS,
            name="CVE Analysis",
            description=(
                "Analyze CVE descriptions to extract severity scoring, "
                "affected systems, attack vectors, and impact classification."
            ),
            prompt_template=(
                "Analyze the following CVE description. Extract the CVE ID, "
                "severity, CVSS score, attack vector, authentication requirements, "
                "affected systems, and impact type.\n\n"
                "CVE Description:\n{input}\n\nOutput valid JSON only."
            ),
            output_schema={
                "cve_id": "CVE identifier",
                "severity": "low | medium | high | critical",
                "cvss_score": "numeric CVSS score",
                "attack_vector": "network | adjacent | local | physical",
                "auth_required": "boolean",
                "affected_systems": "list of affected products/versions",
                "impact": "impact classification",
            },
            samples=CVE_ANALYSIS_SAMPLES,
        ),
        TaskType.INTENT_EXTRACTION: TaskDefinition(
            task_type=TaskType.INTENT_EXTRACTION,
            name="Intent Extraction",
            description=(
                "Convert natural language infrastructure requests into "
                "structured intent objects with parameters."
            ),
            prompt_template=(
                "Convert the following natural language infrastructure request "
                "into a structured intent object with action parameters.\n\n"
                "Request: {input}\n\nOutput valid JSON only."
            ),
            output_schema={
                "intent": "action intent identifier",
                "action": "specific action if applicable",
                "protocol": "network protocol if applicable",
                "target_device": "target device if specified",
            },
            samples=INTENT_EXTRACTION_SAMPLES,
        ),
    }
    return definitions[task_type]


def get_all_task_definitions() -> list[TaskDefinition]:
    """Return task definitions for all supported task types."""
    return [get_task_definition(t) for t in TaskType]


@dataclass
class EvaluationDataset:
    """Collection of samples across all task types for benchmarking."""

    samples: list[Sample] = field(default_factory=list)

    @classmethod
    def build_full(cls) -> EvaluationDataset:
        """Build the complete evaluation dataset from all task definitions."""
        dataset = cls()
        for task_def in get_all_task_definitions():
            dataset.samples.extend(task_def.samples)
        return dataset

    def filter_by_task(self, task_type: TaskType) -> list[Sample]:
        """Return samples for a specific task type."""
        return [s for s in self.samples if s.task_type == task_type]

    def filter_by_difficulty(self, difficulty: str) -> list[Sample]:
        """Return samples matching a difficulty level."""
        return [s for s in self.samples if s.difficulty == difficulty]
