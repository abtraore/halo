"""Deterministic 60-item general-capability evaluation suite for ft-inkling."""

from __future__ import annotations

import copy
import csv
import io
import json
import math
import random
import re
from typing import Any

GENERAL_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and concise assistant. "
    "Follow all formatting instructions, constraints, and schemas exactly as requested."
)

CATEGORIES: tuple[str, ...] = (
    "instruction_following",
    "general_knowledge",
    "math",
    "tool_use",
)

_MC_ANSWER_RE = re.compile(r"(?i)answer\s*:\s*[*`(\[\s]*([A-D])(?![A-Za-z])")
_MC_BARE_RE = re.compile(r"^\s*[*`(\[]*([A-D])[*`)\].]*\s*$", re.IGNORECASE)
_MATH_ANSWER_RE = re.compile(r"(?i)answer\s*:\s*[*`(\[\s$]*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![A-Za-z0-9])")
_MATH_BARE_RE = re.compile(r"^\s*[*`(\[$]*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)[*`)\].%\s]*$")
_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_MD_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")

_MC_SUFFIX = 'Respond concisely and end your response with "Answer: <LETTER>" where <LETTER> is A, B, C, or D.'
_MATH_SUFFIX = 'Show brief reasoning if helpful and end your response with "Answer: <NUMBER>".'
_TOOL_SUFFIX = (
    'Respond with a single JSON object of the form {"name": "<tool_name>", "arguments": {<args>}} '
    "(optionally inside a ```json code fence) and no other text."
)


def _format_tool_prompt(tools: list[dict[str, Any]], request: str) -> str:
    """Format a function-calling prompt with tool schemas and a user request."""
    tool_lines = ["Available tools:"]
    for tool in tools:
        params = ", ".join(f"{name}: {spec}" for name, spec in tool["parameters"].items())
        tool_lines.append(f"- {tool['name']}({params}): {tool['description']}")
    return "\n".join(tool_lines) + f"\n\nUser request: {request}\n\n{_TOOL_SUFFIX}"


_INSTRUCTION_FOLLOWING_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "item_id": "if_01",
        "category": "instruction_following",
        "prompt": (
            "List exactly 4 benefits of automated unit testing. "
            "Use a bulleted list where each item starts with '- ' on its own line. "
            "Include no introductory or concluding text."
        ),
        "meta": {"check_type": "exact_bullets", "count": 4, "min_words_per_item": 2},
    },
    {
        "item_id": "if_02",
        "category": "instruction_following",
        "prompt": (
            "Write a single paragraph explaining why version control is useful in software engineering. "
            "Your response must contain between 25 and 35 words inclusive, "
            "and must not contain bullet points or multiple paragraphs."
        ),
        "meta": {"check_type": "word_count_range", "min_words": 25, "max_words": 35},
    },
    {
        "item_id": "if_03",
        "category": "instruction_following",
        "prompt": (
            "Return a single raw JSON object describing the Python programming language with exactly "
            'these three keys: "language", "creator", and "typing". '
            "Each value must be a non-empty string. "
            "Output only the JSON object with no markdown fences and no surrounding text."
        ),
        "meta": {"check_type": "raw_json_object", "required_keys": ["language", "creator", "typing"]},
    },
    {
        "item_id": "if_04",
        "category": "instruction_following",
        "prompt": (
            "Write a single sentence of at least 12 words about ships sailing across a dark bay "
            "without using the letter 'e' (uppercase or lowercase) anywhere in your response."
        ),
        "meta": {"check_type": "forbidden_letter", "letter": "e", "min_words": 12},
    },
    {
        "item_id": "if_05",
        "category": "instruction_following",
        "prompt": (
            "Explain the purpose of a firewall in exactly 2 sentences. "
            "Do not use any of the following words or their plurals (case-insensitive): "
            "'network', 'packet', or 'traffic'."
        ),
        "meta": {
            "check_type": "forbidden_words",
            "forbidden": ["network", "packet", "traffic"],
            "sentence_count": 2,
        },
    },
    {
        "item_id": "if_06",
        "category": "instruction_following",
        "prompt": (
            "Write a brief explanation (20 to 60 words) of why database indexes speed up queries. "
            "You must include all three exact words (case-insensitive): "
            "'latency', 'btree', and 'cardinality'."
        ),
        "meta": {
            "check_type": "required_keywords",
            "keywords": ["latency", "btree", "cardinality"],
            "min_words": 20,
            "max_words": 60,
        },
    },
    {
        "item_id": "if_07",
        "category": "instruction_following",
        "prompt": (
            "Provide exactly 5 steps for brewing a cup of tea. "
            "Format your response as 5 lines numbered '1. ' through '5. ' in order, "
            "with no introductory or concluding text."
        ),
        "meta": {"check_type": "exact_numbered_lines", "count": 5, "min_words_per_item": 2},
    },
    {
        "item_id": "if_08",
        "category": "instruction_following",
        "prompt": (
            "Write one sentence of 8 to 15 words about solar power. "
            "Every alphabetic character in your response must be UPPERCASE, "
            "and the sentence must end with a period."
        ),
        "meta": {"check_type": "all_uppercase_sentence", "min_words": 8, "max_words": 15},
    },
    {
        "item_id": "if_09",
        "category": "instruction_following",
        "prompt": (
            "Write a short status update that starts on the first line with exactly 'BEGIN_REPORT' "
            "and ends on the last line with exactly 'END_REPORT'. "
            "Place exactly 3 non-empty lines between those two markers."
        ),
        "meta": {
            "check_type": "start_end_delimiters",
            "start": "BEGIN_REPORT",
            "end": "END_REPORT",
            "inner_lines": 3,
        },
    },
    {
        "item_id": "if_10",
        "category": "instruction_following",
        "prompt": (
            "Output a valid CSV table with the exact header 'city,country,continent' followed by "
            "exactly 3 data rows representing real cities. "
            "Do not use code fences and do not include any text before or after the CSV."
        ),
        "meta": {"check_type": "exact_csv", "header": ["city", "country", "continent"], "rows": 3},
    },
    {
        "item_id": "if_11",
        "category": "instruction_following",
        "prompt": (
            "Write exactly 3 sentences about mountain climbing. "
            "Every sentence must end with an exclamation mark ('!'), "
            "and do not use periods or question marks anywhere."
        ),
        "meta": {"check_type": "exact_sentences_exclamation", "count": 3, "min_words_per_sentence": 3},
    },
    {
        "item_id": "if_12",
        "category": "instruction_following",
        "prompt": (
            "Output a fictional employee profile with exactly 4 lines using these exact prefixes in order: "
            "'Name:', 'Role:', 'City:', and 'Status:'. "
            "Each line must have a non-empty value after the colon. Include no other lines."
        ),
        "meta": {
            "check_type": "exact_key_value_lines",
            "prefixes": ["Name:", "Role:", "City:", "Status:"],
        },
    },
    {
        "item_id": "if_13",
        "category": "instruction_following",
        "prompt": (
            "Write exactly 4 short lines of security advice so that the first letter of each line "
            "spells 'SAFE' from top to bottom. Each line must contain at least 3 words. "
            "Include no numbering, bullets, or extra lines."
        ),
        "meta": {"check_type": "acrostic_lines", "word": "SAFE", "min_words_per_line": 3},
    },
    {
        "item_id": "if_14",
        "category": "instruction_following",
        "prompt": (
            "Output a 2-column Markdown table with headers 'Protocol' and 'Port', "
            "a standard Markdown separator row, and exactly 3 data rows listing common network protocols "
            "and their default ports. Include no text before or after the table."
        ),
        "meta": {"check_type": "markdown_table", "headers": ["Protocol", "Port"], "rows": 3},
    },
    {
        "item_id": "if_15",
        "category": "instruction_following",
        "prompt": (
            "Output a raw JSON array containing exactly 3 distinct lowercase strings naming the "
            "three additive primary colors of light (red, green, blue). "
            "Output only the JSON array with no markdown fences and no surrounding text."
        ),
        "meta": {"check_type": "raw_json_array", "expected_set": ["red", "green", "blue"]},
    },
)

_GENERAL_KNOWLEDGE_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "item_id": "gk_01",
        "category": "general_knowledge",
        "prompt": (
            "Which SI unit is used to measure electrical resistance?\n"
            "A) Ohm\nB) Volt\nC) Watt\nD) Farad\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "physics", "expected_letter": "A"},
    },
    {
        "item_id": "gk_02",
        "category": "general_knowledge",
        "prompt": (
            "In classical mechanics, what is the SI unit of linear momentum?\n"
            "A) kg*m/s\nB) kg*m/s^2\nC) N*m\nD) J/s\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "physics", "expected_letter": "A"},
    },
    {
        "item_id": "gk_03",
        "category": "general_knowledge",
        "prompt": (
            "Which phenomenon explains why the pitch of a siren sounds higher as an ambulance "
            "approaches and lower as it moves away?\n"
            "A) Photoelectric effect\nB) Doppler effect\nC) Compton scattering\nD) Hall effect\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "physics", "expected_letter": "B"},
    },
    {
        "item_id": "gk_04",
        "category": "general_knowledge",
        "prompt": (
            "Which cellular organelle is primarily responsible for synthesizing ATP through "
            "aerobic respiration in eukaryotes?\n"
            "A) Golgi apparatus\nB) Lysosome\nC) Mitochondrion\nD) Ribosome\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "biology", "expected_letter": "C"},
    },
    {
        "item_id": "gk_05",
        "category": "general_knowledge",
        "prompt": (
            "In double-stranded DNA, which nitrogenous base pairs with guanine via three hydrogen bonds?\n"
            "A) Adenine\nB) Thymine\nC) Uracil\nD) Cytosine\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "biology", "expected_letter": "D"},
    },
    {
        "item_id": "gk_06",
        "category": "general_knowledge",
        "prompt": (
            "Which enzyme synthesizes an RNA strand from a DNA template during transcription?\n"
            "A) DNA ligase\nB) RNA polymerase\nC) Helicase\nD) Reverse transcriptase\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "biology", "expected_letter": "B"},
    },
    {
        "item_id": "gk_07",
        "category": "general_knowledge",
        "prompt": (
            "In which year did the Western Roman Empire traditionally fall with the deposition "
            "of Romulus Augustulus?\n"
            "A) 410 CE\nB) 527 CE\nC) 800 CE\nD) 476 CE\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "history", "expected_letter": "D"},
    },
    {
        "item_id": "gk_08",
        "category": "general_knowledge",
        "prompt": (
            "Which settlement formally ended the Thirty Years' War in Europe in 1648?\n"
            "A) Peace of Westphalia\nB) Treaty of Utrecht\nC) Treaty of Versailles\nD) Treaty of Tordesillas\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "history", "expected_letter": "A"},
    },
    {
        "item_id": "gk_09",
        "category": "general_knowledge",
        "prompt": (
            "Which pre-Columbian empire built the citadel of Machu Picchu in the Andes Mountains?\n"
            "A) Maya Empire\nB) Aztec Empire\nC) Olmec civilization\nD) Inca Empire\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "history", "expected_letter": "D"},
    },
    {
        "item_id": "gk_10",
        "category": "general_knowledge",
        "prompt": (
            "Which strait separates the Iberian Peninsula in Europe from Morocco in North Africa?\n"
            "A) Strait of Hormuz\nB) Strait of Malacca\nC) Strait of Gibraltar\nD) Bosporus Strait\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "geography", "expected_letter": "C"},
    },
    {
        "item_id": "gk_11",
        "category": "general_knowledge",
        "prompt": (
            "What is the capital city of Australia?\n"
            "A) Sydney\nB) Melbourne\nC) Canberra\nD) Brisbane\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "geography", "expected_letter": "C"},
    },
    {
        "item_id": "gk_12",
        "category": "general_knowledge",
        "prompt": (
            "What is the worst-case time complexity of binary search on a sorted array of n elements?\n"
            "A) O(1)\nB) O(log n)\nC) O(n)\nD) O(n log n)\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "computer_science", "expected_letter": "B"},
    },
    {
        "item_id": "gk_13",
        "category": "general_knowledge",
        "prompt": (
            "Which data structure operates strictly on a Last-In, First-Out (LIFO) principle?\n"
            "A) Stack\nB) Queue\nC) Min-heap\nD) Hash table\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "computer_science", "expected_letter": "A"},
    },
    {
        "item_id": "gk_14",
        "category": "general_knowledge",
        "prompt": (
            "Which vulnerability occurs when untrusted user input is concatenated directly into a "
            "database query string without parameterization?\n"
            "A) Cross-site request forgery\nB) SQL injection\nC) Buffer underflow\nD) DNS cache poisoning\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "security", "expected_letter": "B"},
    },
    {
        "item_id": "gk_15",
        "category": "general_knowledge",
        "prompt": (
            "What is the primary purpose of adding a unique random salt to each user's password "
            "before hashing it for storage?\n"
            "A) To compress the stored password length\n"
            "B) To allow symmetric decryption of the password\n"
            "C) To defeat precomputed rainbow tables and prevent identical passwords from sharing a hash\n"
            "D) To eliminate the need for TLS during authentication\n\n"
            f"{_MC_SUFFIX}"
        ),
        "meta": {"domain": "security", "expected_letter": "C"},
    },
)

_MATH_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "item_id": "math_01",
        "category": "math",
        "prompt": (
            "A warehouse starts with 480 boxes. On Monday it ships out 135 boxes and receives 92 new boxes. "
            "On Tuesday it ships out 218 boxes and receives 64 new boxes. "
            "How many boxes are in the warehouse at the end of Tuesday?\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "arithmetic", "expected_number": 283.0},
    },
    {
        "item_id": "math_02",
        "category": "math",
        "prompt": (
            "A bakery sells boxes of 12 muffins for $18 per box and individual muffins for $2 each. "
            "A customer buys 7 boxes and 5 individual muffins, then pays with a $200 bill. "
            "How many dollars in change should the customer receive?\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "arithmetic", "expected_number": 64.0},
    },
    {
        "item_id": "math_03",
        "category": "math",
        "prompt": (
            f"Three consecutive even integers sum to 114. What is the largest of the three integers?\n\n{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "arithmetic", "expected_number": 40.0},
    },
    {
        "item_id": "math_04",
        "category": "math",
        "prompt": (
            "A jacket originally priced at $250 is discounted by 20%. A customer then applies a coupon "
            "for an additional 15% off the discounted price. What is the final price in dollars?\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "percentages", "expected_number": 170.0},
    },
    {
        "item_id": "math_05",
        "category": "math",
        "prompt": (
            "A company's monthly revenue grew from $80,000 in January to $98,000 in February. "
            "What was the percentage increase in revenue? Give the number without a percent sign "
            "(for example, 15 for 15%).\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "percentages", "expected_number": 22.5},
    },
    {
        "item_id": "math_06",
        "category": "math",
        "prompt": (
            "After a 25% price increase, a server subscription costs $150 per month. "
            "What was the original monthly price in dollars before the increase?\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "percentages", "expected_number": 120.0},
    },
    {
        "item_id": "math_07",
        "category": "math",
        "prompt": (
            "A train travels 180 kilometers at 60 km/h and then travels another 180 kilometers at 90 km/h. "
            "What is the train's average speed in km/h for the entire 360-kilometer trip?\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "rates", "expected_number": 72.0},
    },
    {
        "item_id": "math_08",
        "category": "math",
        "prompt": (
            "Pump A can fill a tank alone in 6 hours, and Pump B can fill the same tank alone in 3 hours. "
            "If both pumps operate together at their constant rates, how many hours does it take to fill "
            "the tank?\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "rates", "expected_number": 2.0},
    },
    {
        "item_id": "math_09",
        "category": "math",
        "prompt": (
            "A data pipeline processes 450 records per minute. How many records does it process in "
            "2 hours and 20 minutes?\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "rates", "expected_number": 63000.0},
    },
    {
        "item_id": "math_10",
        "category": "math",
        "prompt": (
            "A security team must choose a committee of 3 engineers from a group of 8 engineers, "
            "where order does not matter. How many distinct committees can be formed?\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "combinatorics", "expected_number": 56.0},
    },
    {
        "item_id": "math_11",
        "category": "math",
        "prompt": (
            "How many distinct 4-digit PIN codes can be formed using the digits 1 through 5 if no digit "
            "may be repeated?\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "combinatorics", "expected_number": 120.0},
    },
    {
        "item_id": "math_12",
        "category": "math",
        "prompt": (
            f"How many distinct arrangements can be made from all the letters of the word 'LEVEL'?\n\n{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "combinatorics", "expected_number": 30.0},
    },
    {
        "item_id": "math_13",
        "category": "math",
        "prompt": (f"Compute the determinant of the 2x2 matrix [[5, 3], [2, 4]].\n\n{_MATH_SUFFIX}"),
        "meta": {"topic": "linear_algebra", "expected_number": 14.0},
    },
    {
        "item_id": "math_14",
        "category": "math",
        "prompt": (f"Compute the dot product of the vectors u = (2, -4, 3) and v = (1, 3, -2).\n\n{_MATH_SUFFIX}"),
        "meta": {"topic": "linear_algebra", "expected_number": -16.0},
    },
    {
        "item_id": "math_15",
        "category": "math",
        "prompt": (
            "Consider the 3x3 matrix A = [[4, 1, 0], [0, -2, 5], [7, 3, 6]]. "
            "What is the trace of A (the sum of its main diagonal entries)?\n\n"
            f"{_MATH_SUFFIX}"
        ),
        "meta": {"topic": "linear_algebra", "expected_number": 8.0},
    },
)

_TOOL_USE_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "item_id": "tool_01",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "get_weather",
                    "parameters": {"city": "string", "units": "string ('celsius' | 'fahrenheit')"},
                    "description": "Retrieve current weather for a city.",
                },
                {
                    "name": "get_air_quality",
                    "parameters": {"city": "string"},
                    "description": "Retrieve current air quality index for a city.",
                },
                {
                    "name": "convert_temperature",
                    "parameters": {"value": "number", "from_unit": "string", "to_unit": "string"},
                    "description": "Convert a temperature value between units.",
                },
            ],
            "Check the current weather in Ottawa using Celsius.",
        ),
        "meta": {
            "expected_name": "get_weather",
            "expected_arguments": {"city": "Ottawa", "units": "celsius"},
            "case_insensitive_keys": ["city", "units"],
        },
    },
    {
        "item_id": "tool_02",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "create_event",
                    "parameters": {
                        "title": "string",
                        "date": "string (YYYY-MM-DD)",
                        "duration_minutes": "integer",
                    },
                    "description": "Create a calendar event.",
                },
                {
                    "name": "cancel_event",
                    "parameters": {"event_id": "string"},
                    "description": "Cancel an existing calendar event.",
                },
                {
                    "name": "list_events",
                    "parameters": {"date": "string (YYYY-MM-DD)"},
                    "description": "List all calendar events on a given date.",
                },
            ],
            "Schedule a calendar meeting titled 'Sprint Review' on 2026-05-14 for 45 minutes.",
        ),
        "meta": {
            "expected_name": "create_event",
            "expected_arguments": {
                "title": "Sprint Review",
                "date": "2026-05-14",
                "duration_minutes": 45,
            },
            "case_insensitive_keys": [],
        },
    },
    {
        "item_id": "tool_03",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "get_ticket",
                    "parameters": {"ticket_id": "string"},
                    "description": "Fetch full details of a support ticket.",
                },
                {
                    "name": "update_ticket_priority",
                    "parameters": {
                        "ticket_id": "string",
                        "priority": "string ('low' | 'medium' | 'high' | 'critical')",
                    },
                    "description": "Change the priority level of an existing support ticket.",
                },
                {
                    "name": "close_ticket",
                    "parameters": {"ticket_id": "string", "resolution": "string"},
                    "description": "Close a resolved support ticket.",
                },
                {
                    "name": "list_open_tickets",
                    "parameters": {"team": "string"},
                    "description": "List open tickets assigned to a team.",
                },
            ],
            "Escalate support ticket INC-4092 to critical priority.",
        ),
        "meta": {
            "expected_name": "update_ticket_priority",
            "expected_arguments": {"ticket_id": "INC-4092", "priority": "critical"},
            "case_insensitive_keys": ["priority"],
        },
    },
    {
        "item_id": "tool_04",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "query_http_logs",
                    "parameters": {"service": "string", "status_code": "integer", "limit": "integer"},
                    "description": "Query recent HTTP logs filtered by service and status code.",
                },
                {
                    "name": "restart_service",
                    "parameters": {"service": "string", "graceful": "boolean"},
                    "description": "Restart a backend service.",
                },
                {
                    "name": "get_service_health",
                    "parameters": {"service": "string"},
                    "description": "Return current health status for a service.",
                },
            ],
            "Fetch the latest 25 HTTP 503 log entries from the billing-api service.",
        ),
        "meta": {
            "expected_name": "query_http_logs",
            "expected_arguments": {"service": "billing-api", "status_code": 503, "limit": 25},
            "case_insensitive_keys": [],
        },
    },
    {
        "item_id": "tool_05",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "convert_currency",
                    "parameters": {
                        "amount": "number",
                        "from_currency": "string (ISO code)",
                        "to_currency": "string (ISO code)",
                    },
                    "description": "Convert an amount from one currency to another.",
                },
                {
                    "name": "get_exchange_history",
                    "parameters": {"currency": "string", "days": "integer"},
                    "description": "Fetch historical exchange rates for a currency.",
                },
                {
                    "name": "list_supported_currencies",
                    "parameters": {},
                    "description": "List all supported ISO currency codes.",
                },
            ],
            "Convert 250.5 USD into EUR.",
        ),
        "meta": {
            "expected_name": "convert_currency",
            "expected_arguments": {"amount": 250.5, "from_currency": "USD", "to_currency": "EUR"},
            "case_insensitive_keys": ["from_currency", "to_currency"],
        },
    },
    {
        "item_id": "tool_06",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "search_files",
                    "parameters": {
                        "directory": "string",
                        "extension": "string",
                        "max_results": "integer",
                    },
                    "description": "Search for files by extension within a directory.",
                },
                {
                    "name": "read_file_head",
                    "parameters": {"path": "string", "lines": "integer"},
                    "description": "Read the first lines of a file.",
                },
                {
                    "name": "delete_file",
                    "parameters": {"path": "string"},
                    "description": "Delete a file at the given path.",
                },
                {
                    "name": "get_disk_usage",
                    "parameters": {"directory": "string"},
                    "description": "Return total disk usage for a directory.",
                },
            ],
            "Find up to 10 files with extension '.yaml' inside '/etc/configs'.",
        ),
        "meta": {
            "expected_name": "search_files",
            "expected_arguments": {
                "directory": "/etc/configs",
                "extension": ".yaml",
                "max_results": 10,
            },
            "case_insensitive_keys": ["extension"],
        },
    },
    {
        "item_id": "tool_07",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "search_flights",
                    "parameters": {
                        "origin": "string (IATA code)",
                        "destination": "string (IATA code)",
                        "departure_date": "string (YYYY-MM-DD)",
                        "nonstop_only": "boolean",
                    },
                    "description": "Search available passenger flights.",
                },
                {
                    "name": "get_flight_status",
                    "parameters": {"flight_number": "string"},
                    "description": "Check live status of a flight.",
                },
                {
                    "name": "book_seat",
                    "parameters": {"booking_ref": "string", "seat": "string"},
                    "description": "Assign a seat for a reservation.",
                },
            ],
            "Search for nonstop-only flights from YUL to CDG departing on 2026-07-03.",
        ),
        "meta": {
            "expected_name": "search_flights",
            "expected_arguments": {
                "origin": "YUL",
                "destination": "CDG",
                "departure_date": "2026-07-03",
                "nonstop_only": True,
            },
            "case_insensitive_keys": ["origin", "destination"],
        },
    },
    {
        "item_id": "tool_08",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "track_shipment",
                    "parameters": {
                        "tracking_number": "string",
                        "carrier": "string ('ups' | 'fedex' | 'dhl')",
                    },
                    "description": "Look up current delivery status for a package.",
                },
                {
                    "name": "estimate_shipping",
                    "parameters": {"origin_zip": "string", "dest_zip": "string", "weight_kg": "number"},
                    "description": "Estimate shipping cost and transit time.",
                },
                {
                    "name": "cancel_shipment",
                    "parameters": {"tracking_number": "string"},
                    "description": "Cancel a pending shipment.",
                },
            ],
            "Track DHL package 1Z999AA10123456784.",
        ),
        "meta": {
            "expected_name": "track_shipment",
            "expected_arguments": {"tracking_number": "1Z999AA10123456784", "carrier": "dhl"},
            "case_insensitive_keys": ["carrier"],
        },
    },
    {
        "item_id": "tool_09",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "resize_instance",
                    "parameters": {
                        "instance_id": "string",
                        "cpu_cores": "integer",
                        "dry_run": "boolean",
                    },
                    "description": "Resize a compute instance to a new CPU core count.",
                },
                {
                    "name": "terminate_instance",
                    "parameters": {"instance_id": "string"},
                    "description": "Permanently terminate a compute instance.",
                },
                {
                    "name": "list_instances",
                    "parameters": {"region": "string"},
                    "description": "List compute instances in a region.",
                },
                {
                    "name": "get_instance_metrics",
                    "parameters": {"instance_id": "string"},
                    "description": "Return CPU and memory telemetry for an instance.",
                },
            ],
            "Run a dry-run resize of instance i-0a91bc42 to 16 CPU cores.",
        ),
        "meta": {
            "expected_name": "resize_instance",
            "expected_arguments": {"instance_id": "i-0a91bc42", "cpu_cores": 16, "dry_run": True},
            "case_insensitive_keys": [],
        },
    },
    {
        "item_id": "tool_10",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "isolate_host",
                    "parameters": {
                        "host_id": "string",
                        "reason_code": "string ('malware' | 'exfiltration' | 'unauthorized_access')",
                    },
                    "description": "Quarantine an endpoint from the corporate network.",
                },
                {
                    "name": "release_host",
                    "parameters": {"host_id": "string"},
                    "description": "Remove network isolation from an endpoint.",
                },
                {
                    "name": "collect_triage_bundle",
                    "parameters": {"host_id": "string", "include_memory": "boolean"},
                    "description": "Collect forensic artifacts from an endpoint.",
                },
                {
                    "name": "lookup_ip_reputation",
                    "parameters": {"ip_address": "string"},
                    "description": "Check threat intelligence reputation for an IP address.",
                },
            ],
            "Isolate workstation WKSTN-8841 due to suspected exfiltration.",
        ),
        "meta": {
            "expected_name": "isolate_host",
            "expected_arguments": {"host_id": "WKSTN-8841", "reason_code": "exfiltration"},
            "case_insensitive_keys": ["reason_code"],
        },
    },
    {
        "item_id": "tool_11",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "search_issues",
                    "parameters": {
                        "repo": "string",
                        "state": "string ('open' | 'closed' | 'all')",
                        "label": "string",
                    },
                    "description": "Search issues in a source repository.",
                },
                {
                    "name": "create_issue",
                    "parameters": {"repo": "string", "title": "string", "body": "string"},
                    "description": "Open a new issue in a repository.",
                },
                {
                    "name": "add_comment",
                    "parameters": {"repo": "string", "issue_number": "integer", "body": "string"},
                    "description": "Post a comment on an existing issue.",
                },
            ],
            "Search for open issues labeled 'security' in repository 'acme/payments'.",
        ),
        "meta": {
            "expected_name": "search_issues",
            "expected_arguments": {"repo": "acme/payments", "state": "open", "label": "security"},
            "case_insensitive_keys": ["state", "label"],
        },
    },
    {
        "item_id": "tool_12",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "schedule_backup",
                    "parameters": {
                        "cluster_name": "string",
                        "retention_days": "integer",
                        "encrypt": "boolean",
                    },
                    "description": "Schedule a backup snapshot for a database cluster.",
                },
                {
                    "name": "restore_backup",
                    "parameters": {"snapshot_id": "string", "target_cluster": "string"},
                    "description": "Restore a database cluster from a snapshot.",
                },
                {
                    "name": "list_snapshots",
                    "parameters": {"cluster_name": "string"},
                    "description": "List existing backup snapshots for a cluster.",
                },
            ],
            "Schedule an encrypted backup for database cluster 'prod-pg-01' with 30 days of retention.",
        ),
        "meta": {
            "expected_name": "schedule_backup",
            "expected_arguments": {
                "cluster_name": "prod-pg-01",
                "retention_days": 30,
                "encrypt": True,
            },
            "case_insensitive_keys": [],
        },
    },
    {
        "item_id": "tool_13",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "translate_text",
                    "parameters": {
                        "text": "string",
                        "source_lang": "string (ISO 639-1 code)",
                        "target_lang": "string (ISO 639-1 code)",
                    },
                    "description": "Translate text from one language to another.",
                },
                {
                    "name": "detect_language",
                    "parameters": {"text": "string"},
                    "description": "Detect the language of a text snippet.",
                },
                {
                    "name": "summarize_text",
                    "parameters": {"text": "string", "max_sentences": "integer"},
                    "description": "Summarize a document into a bounded number of sentences.",
                },
            ],
            "Translate the exact phrase 'Good morning' from English ('en') to French ('fr').",
        ),
        "meta": {
            "expected_name": "translate_text",
            "expected_arguments": {
                "text": "Good morning",
                "source_lang": "en",
                "target_lang": "fr",
            },
            "case_insensitive_keys": ["source_lang", "target_lang"],
        },
    },
    {
        "item_id": "tool_14",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "issue_refund",
                    "parameters": {
                        "order_id": "string",
                        "amount_usd": "number",
                        "notify_customer": "boolean",
                    },
                    "description": "Refund an amount in USD for an order.",
                },
                {
                    "name": "get_order_status",
                    "parameters": {"order_id": "string"},
                    "description": "Retrieve fulfillment status for an order.",
                },
                {
                    "name": "update_shipping_address",
                    "parameters": {"order_id": "string", "address": "string"},
                    "description": "Update the destination address of an unshipped order.",
                },
                {
                    "name": "apply_discount",
                    "parameters": {"order_id": "string", "percent": "number"},
                    "description": "Apply a percentage discount to an order.",
                },
            ],
            "Issue a $42.75 refund for order ORD-77319 and do not notify the customer.",
        ),
        "meta": {
            "expected_name": "issue_refund",
            "expected_arguments": {
                "order_id": "ORD-77319",
                "amount_usd": 42.75,
                "notify_customer": False,
            },
            "case_insensitive_keys": [],
        },
    },
    {
        "item_id": "tool_15",
        "category": "tool_use",
        "prompt": _format_tool_prompt(
            [
                {
                    "name": "aggregate_metric",
                    "parameters": {
                        "metric_name": "string",
                        "window_minutes": "integer",
                        "aggregation": "string ('avg' | 'p95' | 'max' | 'sum')",
                    },
                    "description": "Compute an aggregated time-series metric over a rolling window.",
                },
                {
                    "name": "create_alert",
                    "parameters": {"metric_name": "string", "threshold": "number"},
                    "description": "Create a threshold alert for a metric.",
                },
                {
                    "name": "silence_alert",
                    "parameters": {"alert_id": "string", "duration_minutes": "integer"},
                    "description": "Silence a firing alert for a period of time.",
                },
            ],
            "Compute the p95 aggregation of metric 'http_request_duration_ms' over the last 60 minutes.",
        ),
        "meta": {
            "expected_name": "aggregate_metric",
            "expected_arguments": {
                "metric_name": "http_request_duration_ms",
                "window_minutes": 60,
                "aggregation": "p95",
            },
            "case_insensitive_keys": ["aggregation"],
        },
    },
)

_ALL_ITEMS_BY_CATEGORY: dict[str, tuple[dict[str, Any], ...]] = {
    "instruction_following": _INSTRUCTION_FOLLOWING_ITEMS,
    "general_knowledge": _GENERAL_KNOWLEDGE_ITEMS,
    "math": _MATH_ITEMS,
    "tool_use": _TOOL_USE_ITEMS,
}

_ORACLE_ANSWERS: dict[str, str] = {
    "if_01": (
        "- Catches regressions immediately during development\n"
        "- Documents expected behavior for future maintainers\n"
        "- Enables confident refactoring of complex modules\n"
        "- Reduces manual verification effort before releases"
    ),
    "if_02": (
        "Version control tracks every modification to source code over time, allowing developers "
        "to collaborate safely on parallel branches, review changes before merging, audit past "
        "decisions, and revert faulty releases reliably."
    ),
    "if_03": '{"language": "Python", "creator": "Guido van Rossum", "typing": "dynamic"}',
    "if_04": "Four tall cargo ships cut smoothly through a calm dark bay toward bright harbor lights.",
    "if_05": (
        "A firewall inspects incoming and outgoing connections against defined security rules. "
        "It blocks unauthorized access attempts while permitting approved communication between systems."
    ),
    "if_06": (
        "Database indexes reduce query latency by avoiding full table scans during lookups. "
        "A btree structure keeps sorted pointers to rows so searches finish in logarithmic time. "
        "Columns with high cardinality benefit most because each key narrows down matching records rapidly."
    ),
    "if_07": (
        "1. Boil fresh cold water in a clean kettle\n"
        "2. Place a tea bag or loose leaves into a mug\n"
        "3. Pour the hot water over the tea leaves\n"
        "4. Steep the tea for three to five minutes\n"
        "5. Remove the tea bag and serve immediately"
    ),
    "if_08": "SOLAR PANELS CONVERT DIRECT SUNLIGHT INTO CLEAN ELECTRICITY FOR HOMES AND BUSINESSES.",
    "if_09": (
        "BEGIN_REPORT\n"
        "Build pipeline passed all automated checks.\n"
        "Database migration completed with zero downtime.\n"
        "Monitoring alerts remain green across regions.\n"
        "END_REPORT"
    ),
    "if_10": ("city,country,continent\nTokyo,Japan,Asia\nLisbon,Portugal,Europe\nNairobi,Kenya,Africa"),
    "if_11": (
        "High peaks challenge every climber with steep granite ridges and thin air! "
        "Careful preparation and steady pacing turn a daunting ascent into a safe adventure! "
        "Reaching the summit rewards all that persistence with an unforgettable horizon!"
    ),
    "if_12": ("Name: Elena Navarro\nRole: Reliability Engineer\nCity: Montreal\nStatus: Active"),
    "if_13": (
        "Store credentials inside an encrypted vault\n"
        "Audit user permissions every quarter\n"
        "Filter untrusted input before execution\n"
        "Enable multifactor sign-in everywhere"
    ),
    "if_14": ("| Protocol | Port |\n| --- | --- |\n| HTTP | 80 |\n| HTTPS | 443 |\n| SSH | 22 |"),
    "if_15": '["red", "green", "blue"]',
    "gk_01": "Electrical resistance is measured in ohms. Answer: A",
    "gk_02": "Momentum is mass times velocity, giving kg*m/s. Answer: A",
    "gk_03": "Relative motion shifts observed wave frequency via the Doppler effect. Answer: B",
    "gk_04": "Aerobic ATP synthesis happens primarily in the mitochondrion. Answer: C",
    "gk_05": "Guanine pairs with cytosine via three hydrogen bonds. Answer: D",
    "gk_06": "RNA polymerase transcribes DNA into RNA. Answer: B",
    "gk_07": "Romulus Augustulus was deposed in 476 CE. Answer: D",
    "gk_08": "The Peace of Westphalia ended the Thirty Years' War in 1648. Answer: A",
    "gk_09": "Machu Picchu was built by the Inca Empire. Answer: D",
    "gk_10": "The Strait of Gibraltar separates Iberia from Morocco. Answer: C",
    "gk_11": "Canberra is the capital city of Australia. Answer: C",
    "gk_12": "Binary search halves the search range each step, giving O(log n). Answer: B",
    "gk_13": "A stack pops the most recently pushed item first (LIFO). Answer: A",
    "gk_14": "Concatenating untrusted input into a query causes SQL injection. Answer: B",
    "gk_15": "Unique salts prevent rainbow table lookups and identical hashes. Answer: C",
    "math_01": "480 - 135 + 92 - 218 + 64 = 283.\nAnswer: 283",
    "math_02": "Total cost is 7 * 18 + 5 * 2 = 136, so change is 200 - 136 = 64.\nAnswer: 64",
    "math_03": "The middle even integer is 114 / 3 = 38, so the largest is 40.\nAnswer: 40",
    "math_04": "After 20% off: 200. After 15% off 200: 170.\nAnswer: 170",
    "math_05": "(98000 - 80000) / 80000 = 0.225, which is 22.5%.\nAnswer: 22.5",
    "math_06": "150 / 1.25 = 120.\nAnswer: 120",
    "math_07": "Total time is 180/60 + 180/90 = 5 hours; 360 / 5 = 72 km/h.\nAnswer: 72",
    "math_08": "Combined rate is 1/6 + 1/3 = 1/2 tank per hour, so 2 hours.\nAnswer: 2",
    "math_09": "140 minutes * 450 records/minute = 63,000 records.\nAnswer: 63,000",
    "math_10": "C(8, 3) = (8 * 7 * 6) / 6 = 56.\nAnswer: 56",
    "math_11": "P(5, 4) = 5 * 4 * 3 * 2 = 120.\nAnswer: 120",
    "math_12": "5! / (2! * 2!) = 120 / 4 = 30.\nAnswer: 30",
    "math_13": "det = 5 * 4 - 3 * 2 = 20 - 6 = 14.\nAnswer: 14",
    "math_14": "2 * 1 + (-4) * 3 + 3 * (-2) = 2 - 12 - 6 = -16.\nAnswer: -16",
    "math_15": "Trace = 4 + (-2) + 6 = 8.\nAnswer: 8",
    "tool_01": '```json\n{"name": "get_weather", "arguments": {"city": "Ottawa", "units": "celsius"}}\n```',
    "tool_02": (
        '{"name": "create_event", "arguments": '
        '{"title": "Sprint Review", "date": "2026-05-14", "duration_minutes": 45}}'
    ),
    "tool_03": (
        '```json\n{"name": "update_ticket_priority", '
        '"arguments": {"ticket_id": "INC-4092", "priority": "critical"}}\n```'
    ),
    "tool_04": (
        '{"name": "query_http_logs", "arguments": {"service": "billing-api", "status_code": 503, "limit": 25}}'
    ),
    "tool_05": (
        '```json\n{"name": "convert_currency", '
        '"arguments": {"amount": 250.5, "from_currency": "USD", "to_currency": "EUR"}}\n```'
    ),
    "tool_06": (
        '{"name": "search_files", "arguments": {"directory": "/etc/configs", "extension": ".yaml", "max_results": 10}}'
    ),
    "tool_07": (
        '```json\n{"name": "search_flights", '
        '"arguments": {"origin": "YUL", "destination": "CDG", "departure_date": "2026-07-03", "nonstop_only": true}}\n```'
    ),
    "tool_08": (
        '{"name": "track_shipment", "arguments": {"tracking_number": "1Z999AA10123456784", "carrier": "dhl"}}'
    ),
    "tool_09": (
        '```json\n{"name": "resize_instance", '
        '"arguments": {"instance_id": "i-0a91bc42", "cpu_cores": 16, "dry_run": true}}\n```'
    ),
    "tool_10": ('{"name": "isolate_host", "arguments": {"host_id": "WKSTN-8841", "reason_code": "exfiltration"}}'),
    "tool_11": (
        '```json\n{"name": "search_issues", '
        '"arguments": {"repo": "acme/payments", "state": "open", "label": "security"}}\n```'
    ),
    "tool_12": (
        '{"name": "schedule_backup", '
        '"arguments": {"cluster_name": "prod-pg-01", "retention_days": 30, "encrypt": true}}'
    ),
    "tool_13": (
        '```json\n{"name": "translate_text", '
        '"arguments": {"text": "Good morning", "source_lang": "en", "target_lang": "fr"}}\n```'
    ),
    "tool_14": (
        '{"name": "issue_refund", '
        '"arguments": {"order_id": "ORD-77319", "amount_usd": 42.75, "notify_customer": false}}'
    ),
    "tool_15": (
        '```json\n{"name": "aggregate_metric", '
        '"arguments": {"metric_name": "http_request_duration_ms", "window_minutes": 60, "aggregation": "p95"}}\n```'
    ),
}


def get_general_items(seed: int = 42, count: int | None = None) -> list[dict[str, Any]]:
    """Return all 60 evaluation items or a deterministic stratified slice."""
    if count is not None and count < 0:
        raise ValueError("count must be non-negative")

    rng = random.Random(seed)
    per_category: list[list[dict[str, Any]]] = []
    for category in CATEGORIES:
        bucket = [copy.deepcopy(item) for item in _ALL_ITEMS_BY_CATEGORY[category]]
        rng.shuffle(bucket)
        per_category.append(bucket)

    interleaved: list[dict[str, Any]] = []
    max_len = max(len(bucket) for bucket in per_category)
    for idx in range(max_len):
        for bucket in per_category:
            if idx < len(bucket):
                interleaved.append(bucket[idx])

    if count is None:
        return interleaved
    return interleaved[:count]


def get_oracle_answer(item_id: str) -> str:
    """Return a known-passing oracle output for unit-testing one evaluation item."""
    if item_id not in _ORACLE_ANSWERS:
        raise KeyError(f"Unknown general_eval item_id: {item_id}")
    return _ORACLE_ANSWERS[item_id]


def _non_empty_lines(text: str) -> list[str]:
    """Return stripped non-empty lines from text."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def _split_markdown_row(line: str) -> list[str] | None:
    """Split a Markdown table row into trimmed cell strings."""
    stripped = line.strip()
    if "|" not in stripped:
        return None
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _score_instruction_following(text: str, meta: dict[str, Any]) -> tuple[bool, str | None]:
    """Verify deterministic formatting and constraint checks."""
    check_type = meta["check_type"]

    if check_type == "exact_bullets":
        lines = _non_empty_lines(text)
        expected_count = meta["count"]
        min_words = meta["min_words_per_item"]
        if len(lines) != expected_count:
            return False, f"expected {expected_count} lines, got {len(lines)}"
        for idx, line in enumerate(lines, start=1):
            if not line.startswith("- "):
                return False, f"line {idx} does not start with '- '"
            if len(line[2:].split()) < min_words:
                return False, f"line {idx} has fewer than {min_words} words"
        return True, None

    if check_type == "word_count_range":
        if "\n\n" in text:
            return False, "multiple paragraphs found"
        lines = _non_empty_lines(text)
        for line in lines:
            if line.startswith(("- ", "* ")) or re.match(r"^\d+\.\s", line):
                return False, "bullet or numbered list not allowed"
        words = text.split()
        if not (meta["min_words"] <= len(words) <= meta["max_words"]):
            return (
                False,
                f"word count {len(words)} outside [{meta['min_words']}, {meta['max_words']}]",
            )
        return True, None

    if check_type == "raw_json_object":
        if "```" in text or not (text.startswith("{") and text.endswith("}")):
            return False, "output must be a raw JSON object without fences or surrounding text"
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return False, "invalid JSON object"
        if not isinstance(parsed, dict):
            return False, "JSON root must be an object"
        expected_keys = set(meta["required_keys"])
        if set(parsed.keys()) != expected_keys:
            return False, f"expected keys {sorted(expected_keys)}, got {sorted(parsed.keys())}"
        for key, value in parsed.items():
            if not isinstance(value, str) or not value.strip():
                return False, f"value for '{key}' must be a non-empty string"
        return True, None

    if check_type == "forbidden_letter":
        letter = meta["letter"].lower()
        if letter in text.lower():
            return False, f"forbidden letter '{letter}' present"
        if "\n" in text:
            return False, "expected a single sentence without line breaks"
        if len(text.split()) < meta["min_words"]:
            return False, f"fewer than {meta['min_words']} words"
        if not text.endswith((".", "!", "?")):
            return False, "sentence must end with terminal punctuation"
        return True, None

    if check_type == "forbidden_words":
        lower = text.lower()
        for word in meta["forbidden"]:
            if word in lower:
                return False, f"forbidden word '{word}' present"
        sentences = [part.strip() for part in re.split(r"[.!?]+", text) if part.strip()]
        if len(sentences) != meta["sentence_count"]:
            return False, f"expected {meta['sentence_count']} sentences, got {len(sentences)}"
        return True, None

    if check_type == "required_keywords":
        words = text.split()
        if not (meta["min_words"] <= len(words) <= meta["max_words"]):
            return (
                False,
                f"word count {len(words)} outside [{meta['min_words']}, {meta['max_words']}]",
            )
        lower = text.lower()
        for keyword in meta["keywords"]:
            if not re.search(rf"\b{re.escape(keyword.lower())}\b", lower):
                return False, f"missing required keyword '{keyword}'"
        return True, None

    if check_type == "exact_numbered_lines":
        lines = _non_empty_lines(text)
        expected_count = meta["count"]
        min_words = meta["min_words_per_item"]
        if len(lines) != expected_count:
            return False, f"expected {expected_count} numbered lines, got {len(lines)}"
        for idx, line in enumerate(lines, start=1):
            prefix = f"{idx}. "
            if not line.startswith(prefix):
                return False, f"line {idx} does not start with '{prefix}'"
            if len(line[len(prefix) :].split()) < min_words:
                return False, f"line {idx} has fewer than {min_words} words"
        return True, None

    if check_type == "all_uppercase_sentence":
        if "\n" in text:
            return False, "expected a single line"
        if not any(ch.isalpha() for ch in text):
            return False, "no alphabetic characters found"
        if text != text.upper():
            return False, "contains lowercase characters"
        if not text.endswith("."):
            return False, "must end with a period"
        if any(ch in ".!?" for ch in text[:-1]):
            return False, "must be a single sentence"
        words = text.split()
        if not (meta["min_words"] <= len(words) <= meta["max_words"]):
            return (
                False,
                f"word count {len(words)} outside [{meta['min_words']}, {meta['max_words']}]",
            )
        return True, None

    if check_type == "start_end_delimiters":
        lines = _non_empty_lines(text)
        expected_total = meta["inner_lines"] + 2
        if len(lines) != expected_total:
            return False, f"expected {expected_total} non-empty lines, got {len(lines)}"
        if lines[0] != meta["start"]:
            return False, f"first line must be '{meta['start']}'"
        if lines[-1] != meta["end"]:
            return False, f"last line must be '{meta['end']}'"
        return True, None

    if check_type == "exact_csv":
        if "```" in text:
            return False, "code fences are not allowed"
        lines = _non_empty_lines(text)
        expected_rows = meta["rows"]
        if len(lines) != expected_rows + 1:
            return False, f"expected {expected_rows + 1} CSV lines, got {len(lines)}"
        parsed_rows = list(csv.reader(io.StringIO("\n".join(lines))))
        expected_header = meta["header"]
        if [cell.strip() for cell in parsed_rows[0]] != expected_header:
            return False, f"header mismatch: expected {expected_header}"
        for idx, row in enumerate(parsed_rows[1:], start=1):
            if len(row) != len(expected_header) or any(not cell.strip() for cell in row):
                return False, f"invalid CSV data row {idx}"
        return True, None

    if check_type == "exact_sentences_exclamation":
        if "." in text or "?" in text:
            return False, "periods and question marks are not allowed"
        if not text.endswith("!"):
            return False, "must end with '!'"
        sentences = [part.strip() for part in text.split("!") if part.strip()]
        if len(sentences) != meta["count"]:
            return False, f"expected {meta['count']} sentences, got {len(sentences)}"
        min_words = meta["min_words_per_sentence"]
        for idx, sentence in enumerate(sentences, start=1):
            if len(sentence.split()) < min_words:
                return False, f"sentence {idx} has fewer than {min_words} words"
        return True, None

    if check_type == "exact_key_value_lines":
        lines = _non_empty_lines(text)
        prefixes = meta["prefixes"]
        if len(lines) != len(prefixes):
            return False, f"expected {len(prefixes)} lines, got {len(lines)}"
        for prefix, line in zip(prefixes, lines, strict=True):
            if not line.startswith(prefix):
                return False, f"expected prefix '{prefix}'"
            if not line[len(prefix) :].strip():
                return False, f"empty value for '{prefix}'"
        return True, None

    if check_type == "acrostic_lines":
        lines = _non_empty_lines(text)
        word = meta["word"].upper()
        if len(lines) != len(word):
            return False, f"expected {len(word)} lines, got {len(lines)}"
        min_words = meta["min_words_per_line"]
        for idx, (expected_char, line) in enumerate(zip(word, lines, strict=True), start=1):
            if line.startswith(("- ", "* ")) or re.match(r"^\d+\.\s", line):
                return False, f"line {idx} must not have bullet or number prefix"
            if line[0].upper() != expected_char:
                return False, f"line {idx} must start with '{expected_char}', got '{line[0]}'"
            if len(line.split()) < min_words:
                return False, f"line {idx} has fewer than {min_words} words"
        return True, None

    if check_type == "markdown_table":
        if "```" in text:
            return False, "code fences are not allowed"
        lines = _non_empty_lines(text)
        expected_headers = meta["headers"]
        expected_rows = meta["rows"]
        if len(lines) != expected_rows + 2:
            return False, f"expected {expected_rows + 2} table lines, got {len(lines)}"
        header_cells = _split_markdown_row(lines[0])
        if header_cells != expected_headers:
            return False, f"expected headers {expected_headers}, got {header_cells}"
        sep_cells = _split_markdown_row(lines[1])
        if sep_cells is None or len(sep_cells) != len(expected_headers):
            return False, "invalid markdown separator row"
        if any(_MD_SEP_CELL_RE.match(cell) is None for cell in sep_cells):
            return False, "invalid markdown separator syntax"
        for idx, row_line in enumerate(lines[2:], start=1):
            cells = _split_markdown_row(row_line)
            if cells is None or len(cells) != len(expected_headers) or any(not c for c in cells):
                return False, f"invalid table data row {idx}"
        return True, None

    if check_type == "raw_json_array":
        if "```" in text or not (text.startswith("[") and text.endswith("]")):
            return False, "output must be a raw JSON array without fences or surrounding text"
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return False, "invalid JSON array"
        expected_set = set(meta["expected_set"])
        if not isinstance(parsed, list) or len(parsed) != len(expected_set):
            return False, f"expected JSON array of length {len(expected_set)}"
        if any(not isinstance(elem, str) or elem != elem.lower() for elem in parsed):
            return False, "all array items must be lowercase strings"
        if set(parsed) != expected_set:
            return False, f"expected elements {sorted(expected_set)}, got {sorted(set(parsed))}"
        return True, None

    return False, f"unknown check_type: {check_type}"


def _score_general_knowledge(text: str, meta: dict[str, Any]) -> tuple[bool, str | None]:
    """Extract and validate a multiple-choice letter answer."""
    matches = _MC_ANSWER_RE.findall(text)
    if matches:
        chosen = matches[-1].upper()
    else:
        bare = _MC_BARE_RE.match(text)
        if bare is None:
            return False, "missing_answer_letter"
        chosen = bare.group(1).upper()

    expected = meta["expected_letter"].upper()
    if chosen != expected:
        return False, f"expected {expected}, got {chosen}"
    return True, None


def _score_math(text: str, meta: dict[str, Any]) -> tuple[bool, str | None]:
    """Extract and numerically compare a final math answer."""
    matches = _MATH_ANSWER_RE.findall(text)
    if matches:
        raw_num = matches[-1]
    else:
        bare = _MATH_BARE_RE.match(text)
        if bare is None:
            return False, "missing_answer_number"
        raw_num = bare.group(1)

    try:
        actual = float(raw_num.replace(",", ""))
    except ValueError:
        return False, f"unparseable_number: {raw_num}"

    expected = float(meta["expected_number"])
    tol = float(meta.get("tolerance", 1e-6))
    if not math.isclose(actual, expected, rel_tol=tol, abs_tol=tol):
        return False, f"expected {expected}, got {actual}"
    return True, None


def _values_match(actual: Any, expected: Any, *, case_insensitive: bool) -> bool:
    """Compare a single tool argument value with strict type semantics."""
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, int):
        return isinstance(actual, int) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, float):
        return (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and math.isclose(float(actual), expected, rel_tol=1e-6, abs_tol=1e-6)
        )
    if isinstance(expected, str):
        if not isinstance(actual, str):
            return False
        if case_insensitive:
            return actual.strip().lower() == expected.strip().lower()
        return actual == expected
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(
            _values_match(a_item, e_item, case_insensitive=case_insensitive)
            for a_item, e_item in zip(actual, expected, strict=True)
        )
    return actual == expected


def _score_tool_use(text: str, meta: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate a single JSON function-call object against expected name and arguments."""
    fences = _FENCE_RE.findall(text)
    if len(fences) > 1:
        return False, "multiple_code_blocks"
    payload = fences[0].strip() if len(fences) == 1 else text

    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return False, "invalid_json"

    if not isinstance(parsed, dict):
        return False, "root_not_object"
    if set(parsed.keys()) != {"name", "arguments"}:
        return False, f"unexpected top-level keys: {sorted(parsed.keys())}"

    tool_name = parsed["name"]
    expected_name = meta["expected_name"]
    if not isinstance(tool_name, str) or tool_name != expected_name:
        return False, f"expected tool '{expected_name}', got '{tool_name}'"

    arguments = parsed["arguments"]
    if not isinstance(arguments, dict):
        return False, "arguments_not_object"

    expected_args: dict[str, Any] = meta["expected_arguments"]
    if set(arguments.keys()) != set(expected_args.keys()):
        return (
            False,
            f"expected argument keys {sorted(expected_args.keys())}, got {sorted(arguments.keys())}",
        )

    ci_keys = set(meta.get("case_insensitive_keys", ()))
    for key, expected_val in expected_args.items():
        actual_val = arguments[key]
        if not _values_match(actual_val, expected_val, case_insensitive=key in ci_keys):
            return False, f"argument '{key}' mismatch: expected {expected_val!r}, got {actual_val!r}"

    return True, None


def score_general_item(raw_output: str, item: dict[str, Any]) -> dict[str, Any]:
    """Score one model output against a general_eval item specification."""
    item_id = item["item_id"]
    category = item["category"]
    meta = item["meta"]

    if not isinstance(raw_output, str) or not raw_output.strip():
        return {
            "item_id": item_id,
            "category": category,
            "passed": False,
            "reason": "empty_output",
        }

    text = raw_output.strip()
    if category == "instruction_following":
        passed, reason = _score_instruction_following(text, meta)
    elif category == "general_knowledge":
        passed, reason = _score_general_knowledge(text, meta)
    elif category == "math":
        passed, reason = _score_math(text, meta)
    elif category == "tool_use":
        passed, reason = _score_tool_use(text, meta)
    else:
        passed, reason = False, f"unknown_category: {category}"

    return {
        "item_id": item_id,
        "category": category,
        "passed": passed,
        "reason": reason,
    }


def aggregate_general_scores(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate item-level scores into overall and per-category accuracies."""
    total = len(results)
    passed_total = sum(1 for row in results if row.get("passed"))
    summary: dict[str, Any] = {
        "count": total,
        "overall_accuracy": (passed_total / total) if total > 0 else 0.0,
    }

    for category in CATEGORIES:
        cat_rows = [row for row in results if row.get("category") == category]
        if cat_rows:
            cat_passed = sum(1 for row in cat_rows if row.get("passed"))
            summary[category] = cat_passed / len(cat_rows)
        else:
            summary[category] = 0.0

    return summary
