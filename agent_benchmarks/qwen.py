"""
Qwen 3.7 Max provider with read-only access to the full raw dataset.

Qwen's OpenAI-compatible API cannot attach local CSV files to its hosted Code
Interpreter.  Instead, this runner loads every raw CSV/JSON file into a local SQLite
database and exposes a read-only ``query_sql`` tool to the model.  This gives Qwen access
to every row without pasting or sampling the dataset, while avoiding execution of
model-generated Python or shell code on the host.

Required environment variables::

    DASHSCOPE_API_KEY=sk-ws-...
    QWEN_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1

``QWEN_BASE_URL`` is optional and defaults to the QwenCloud pay-as-you-go endpoint above.

Run standalone: python qwen.py doc_reasoning
"""

import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI

import common
from common import (
    get_data_file_paths,
    get_output_instruction,
    run_all_scenarios,
    save_upload_seconds,
    total_real_row_count,
)

MODEL_KEY = "qwen"
MODEL_NAME = "qwen3.7-max"
DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

# USD / 1M tokens, supplied with the benchmark request. Explicit caching is not
# enabled by this runner; its prices remain recorded here so the model's complete price
# card is represented in one place.
PRICING = {
    "input": 2.50,
    "implicit_cache_input": 0.50,
    "explicit_cache_creation": 3.125,
    "explicit_cache_read": 0.25,
    "output": 7.50,
}

MAX_TOOL_ROUNDS = 20
MAX_QUERY_ROWS = 200
QUERY_TIMEOUT_SECONDS = 120

INSTRUCTIONS = """Respond in English and solve the user's data-analysis question using
the complete dataset available through the query_sql tool. Never estimate from a sample.
Use SQLite queries for calculations and joins. You may call the tool repeatedly to inspect
or correct your work. Context documents supplied below contain rules that are not present
in the tables; apply them exactly. Follow the requested final answer format."""

SQL_TOOL = {
    "type": "function",
    "function": {
        "name": "query_sql",
        "description": (
            "Run one read-only SQLite SELECT/WITH query against the complete benchmark "
            "dataset. Returns at most 200 rows as JSON. Aggregate large results in SQL."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "A single read-only SQLite SELECT or WITH query.",
                }
            },
            "required": ["sql"],
            "additionalProperties": False,
        },
    },
}


class QwenAttemptError(RuntimeError):
    """Failure after one or more billable inner model calls.

    The shared benchmark logger reads these attributes so a failed agent/tool loop still
    records every token and its cost instead of incorrectly writing zero usage.
    """

    def __init__(
        self,
        message: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        actual_model: str,
    ):
        super().__init__(message)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cost_usd = cost_usd
        self.actual_model = actual_model


def compute_cost(input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
    """Calculate token cost, charging reported implicit-cache hits at their own rate."""
    cached = min(max(int(cached_input_tokens or 0), 0), int(input_tokens or 0))
    uncached = max(int(input_tokens or 0) - cached, 0)
    cost = (
        (uncached / 1_000_000) * PRICING["input"]
        + (cached / 1_000_000) * PRICING["implicit_cache_input"]
        + (int(output_tokens or 0) / 1_000_000) * PRICING["output"]
    )
    return round(cost, 4)


def _safe_table_name(filename: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_]+", "_", Path(filename).stem).strip("_").lower()
    if not name or name[0].isdigit():
        name = f"data_{name}"
    return name


def _normalise_json_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return int(value)
    return value


def build_database(file_paths: dict | None = None) -> sqlite3.Connection:
    """Load all current-track tabular inputs into a query-only in-memory database."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row

    for filename, path in (file_paths or get_data_file_paths()).items():
        table = _safe_table_name(filename)
        print(f"  Loading into read-only database: {filename} -> {table}")
        pd.read_csv(path, low_memory=False).to_sql(table, conn, index=False, if_exists="replace")

    # JSON context files in DABstep are structured tables (fee rules and merchant
    # metadata). Loading them relationally is both lossless and much cheaper than
    # repeating ~500 KB of JSON in every prompt.
    for filename, path in common.get_track_context_files().items():
        if path.suffix.lower() != ".json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else [payload]
        normalised = [
            {key: _normalise_json_value(value) for key, value in record.items()}
            for record in records
        ]
        table = _safe_table_name(filename)
        print(f"  Loading into read-only database: {filename} -> {table}")
        pd.DataFrame(normalised).to_sql(table, conn, index=False, if_exists="replace")

    conn.execute("PRAGMA query_only = ON")
    return conn


def build_scenario_databases(scenarios: list[dict]) -> dict:
    """Build one minimal read-only DB per DAEval CSV used by this run.

    A full benchmark invocation can reuse a database for several questions on the same
    CSV, while each model prompt sees only that CSV's schema and rows.
    """
    databases = {}
    for filename, path in get_data_file_paths(scenarios).items():
        conn = build_database({filename: path})
        databases[filename] = (conn, database_schema(conn))
    return databases


def database_schema(conn: sqlite3.Connection) -> str:
    parts = []
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    for row in tables:
        table = row[0]
        columns = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        column_text = ", ".join(f'"{col[1]}" {col[2] or "TEXT"}' for col in columns)
        count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        parts.append(f"- {table} ({count} rows): {column_text}")
    return "\n".join(parts)


def context_documents() -> str:
    documents = []
    for filename, path in common.get_track_context_files().items():
        if path.suffix.lower() == ".json":
            continue
        documents.append(f"\n===== {filename} =====\n{path.read_text(encoding='utf-8')}")
    return "\n".join(documents)


def execute_query(conn: sqlite3.Connection, sql: str) -> str:
    """Execute a single read-only query with row and wall-time bounds."""
    query = (sql or "").strip()
    if not re.match(r"^(select|with|explain)\b", query, flags=re.IGNORECASE):
        return json.dumps({"error": "Only SELECT, WITH, or EXPLAIN queries are allowed."})

    deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cursor = conn.execute(query)
        columns = [item[0] for item in (cursor.description or [])]
        rows = cursor.fetchmany(MAX_QUERY_ROWS + 1)
        truncated = len(rows) > MAX_QUERY_ROWS
        serialised = [dict(row) for row in rows[:MAX_QUERY_ROWS]]
        return json.dumps(
            {"columns": columns, "rows": serialised, "truncated": truncated},
            ensure_ascii=False,
            default=str,
        )
    except (sqlite3.Error, ValueError) as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)
    finally:
        conn.set_progress_handler(None, 0)


def _usage_values(response) -> tuple[int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    return input_tokens, output_tokens, cached_tokens


def make_do_attempt_factory(client: OpenAI, conn: sqlite3.Connection, schema: str, documents: str):
    system_message = (
        INSTRUCTIONS
        + "\n\nAVAILABLE SQLITE TABLES (JSON list/dict fields are stored as JSON text; "
          "use SQLite json_each/json_extract when needed):\n"
        + schema
        + "\n\nCONTEXT DOCUMENTS:"
        + documents
    )

    def factory(scenario: dict):
        prompt = scenario["prompt"] + get_output_instruction() + common.get_row_count_instruction()

        def do_attempt():
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ]
            total_input = 0
            total_output = 0
            total_cost = 0.0
            actual_model = MODEL_NAME
            truncated = False

            for _ in range(MAX_TOOL_ROUNDS):
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=messages,
                    tools=[SQL_TOOL],
                    tool_choice="auto",
                    # For reasoning models this bounds thinking + final-answer tokens;
                    # QwenCloud recommends it instead of max_tokens.
                    max_completion_tokens=32_000,
                    extra_body={"enable_thinking": True},
                )
                in_tok, out_tok, cached_tok = _usage_values(response)
                total_input += in_tok
                total_output += out_tok
                total_cost += compute_cost(in_tok, out_tok, cached_tok)
                actual_model = getattr(response, "model", actual_model) or actual_model

                choice = response.choices[0]
                message = choice.message
                messages.append(message.model_dump(exclude_none=True))
                tool_calls = message.tool_calls or []

                if not tool_calls:
                    truncated = choice.finish_reason == "length"
                    return (
                        message.content or "",
                        total_input,
                        total_output,
                        round(total_cost, 4),
                        actual_model,
                        truncated,
                    )

                for tool_call in tool_calls:
                    if tool_call.function.name != "query_sql":
                        result = json.dumps({"error": f"Unknown tool: {tool_call.function.name}"})
                    else:
                        try:
                            arguments = json.loads(tool_call.function.arguments)
                            result = execute_query(conn, arguments.get("sql", ""))
                        except (json.JSONDecodeError, TypeError) as exc:
                            result = json.dumps({"error": f"Invalid tool arguments: {exc}"})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })

            raise QwenAttemptError(
                f"Qwen exceeded the {MAX_TOOL_ROUNDS}-round SQL tool limit",
                input_tokens=total_input,
                output_tokens=total_output,
                cost_usd=round(total_cost, 4),
                actual_model=actual_model,
            )

        return do_attempt

    return factory


def run(scenarios):
    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY")
    if not api_key:
        raise ValueError("DASHSCOPE_API_KEY bulunamadı. benchmarks/.env dosyasını güncelleyin.")

    base_url = os.getenv("QWEN_BASE_URL", DEFAULT_BASE_URL)

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        timeout=300.0,
    )

    if common.CURRENT_TRACK == "infiagent_dabench":
        start = time.time()
        databases = build_scenario_databases(scenarios)
        save_upload_seconds(MODEL_KEY, time.time() - start)
        factories = {
            filename: make_do_attempt_factory(client, conn, schema, "")
            for filename, (conn, schema) in databases.items()
        }
        factory = lambda scenario: factories[scenario["file_name"]](scenario)
        connections = [conn for conn, _ in databases.values()]
    else:
        start = time.time()
        conn = build_database()
        schema = database_schema(conn)
        documents = context_documents()
        save_upload_seconds(MODEL_KEY, time.time() - start)
        factory = make_do_attempt_factory(client, conn, schema, documents)
        connections = [conn]

    try:
        run_all_scenarios(
            MODEL_KEY,
            scenarios,
            factory,
            actual_row_count=total_real_row_count(),
        )
    finally:
        for connection in connections:
            connection.close()


def main():
    import sys

    if len(sys.argv) > 1:
        common.set_track(sys.argv[1])
    run(common.load_scenarios())


if __name__ == "__main__":
    main()
