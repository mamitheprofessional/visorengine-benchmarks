"""Kimi K3 provider with read-only access to the complete benchmark dataset.

Kimi's OpenAI-compatible API cannot access local benchmark files directly. Like the
Qwen and DeepSeek runners, this adapter loads every CSV/JSON row into an in-memory,
read-only SQLite database and exposes only the ``query_sql`` tool to the model.

Required environment variable::

    MOONSHOT_API_KEY=...

``KIMI_BASE_URL`` is optional and defaults to Kimi's international API endpoint.

Run standalone: python kimi.py dabstep
"""

import json
import os
import time

from openai import OpenAI

import common
from common import (
    get_output_instruction,
    run_all_scenarios,
    save_upload_seconds,
    total_real_row_count,
)
from qwen import (
    SQL_TOOL,
    build_database,
    build_scenario_databases,
    context_documents,
    database_schema,
    execute_query,
)

MODEL_KEY = "kimi"
MODEL_NAME = "kimi-k3"
DEFAULT_BASE_URL = "https://api.moonshot.ai/v1"

# Official Kimi international API list prices in USD per 1M tokens. Context caching
# is automatic; no cache identifier or additional request parameter is required.
PRICING = {
    "cache_hit_input": 0.30,
    "cache_miss_input": 3.00,
    "output": 15.00,
}

# Equal agent/tool budget with Qwen and DeepSeek. Kimi K3 supports a much larger
# maximum output, but 32K is deliberately used so the benchmark conditions stay equal.
MAX_TOOL_ROUNDS = 20
MAX_OUTPUT_TOKENS = 32_000

INSTRUCTIONS = """Respond in English and solve the user's data-analysis question using
the complete dataset available through the query_sql tool. Never estimate from a sample.
Use SQLite queries for calculations and joins. You may call the tool repeatedly to inspect
or correct your work. Context documents supplied below contain rules that are not present
in the tables; apply them exactly. Follow the requested final answer format."""


class KimiAttemptError(RuntimeError):
    """Failure after one or more billable inner calls, including accumulated usage."""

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


def compute_cost(
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> float:
    """Calculate Kimi K3 cost using the API-reported automatic cache hits."""
    input_total = max(int(input_tokens or 0), 0)
    cache_hit = min(max(int(cached_input_tokens or 0), 0), input_total)
    cache_miss = max(input_total - cache_hit, 0)
    cost = (
        (cache_hit / 1_000_000) * PRICING["cache_hit_input"]
        + (cache_miss / 1_000_000) * PRICING["cache_miss_input"]
        + (max(int(output_tokens or 0), 0) / 1_000_000) * PRICING["output"]
    )
    return round(cost, 4)


def _usage_values(response) -> tuple[int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0

    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    return input_tokens, output_tokens, min(cached_tokens, input_tokens)


def _billable_error(
    exc: Exception,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int,
    actual_model: str,
) -> KimiAttemptError:
    return KimiAttemptError(
        str(exc),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=compute_cost(input_tokens, output_tokens, cached_input_tokens),
        actual_model=actual_model,
    )


def make_do_attempt_factory(client: OpenAI, conn, schema: str, documents: str):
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
            total_cached_input = 0
            actual_model = MODEL_NAME

            for _ in range(MAX_TOOL_ROUNDS):
                try:
                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=messages,
                        tools=[SQL_TOOL],
                        max_completion_tokens=MAX_OUTPUT_TOKENS,
                        reasoning_effort="max",
                    )
                except Exception as exc:
                    if total_input or total_output:
                        raise _billable_error(
                            exc,
                            total_input,
                            total_output,
                            total_cached_input,
                            actual_model,
                        ) from exc
                    raise

                input_tokens, output_tokens, cached_tokens = _usage_values(response)
                total_input += input_tokens
                total_output += output_tokens
                total_cached_input += cached_tokens
                actual_model = getattr(response, "model", actual_model) or actual_model

                choice = response.choices[0]
                message = choice.message
                # Kimi requires the complete assistant tool-call message, including
                # reasoning_content, to be replayed in the following request.
                assistant_message = message.model_dump(exclude_none=True)
                assistant_message["content"] = message.content or ""
                reasoning_content = getattr(message, "reasoning_content", None)
                if reasoning_content is not None:
                    assistant_message["reasoning_content"] = reasoning_content
                messages.append(assistant_message)

                tool_calls = message.tool_calls or []
                if not tool_calls:
                    return (
                        message.content or "",
                        total_input,
                        total_output,
                        compute_cost(total_input, total_output, total_cached_input),
                        actual_model,
                        choice.finish_reason == "length",
                    )

                for tool_call in tool_calls:
                    if tool_call.function.name != "query_sql":
                        result = json.dumps(
                            {"error": f"Unknown tool: {tool_call.function.name}"}
                        )
                    else:
                        try:
                            arguments = json.loads(tool_call.function.arguments)
                            result = execute_query(conn, arguments.get("sql", ""))
                        except (json.JSONDecodeError, TypeError) as exc:
                            result = json.dumps({"error": f"Invalid tool arguments: {exc}"})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.function.name,
                        "content": result,
                    })

            raise KimiAttemptError(
                f"Kimi exceeded the {MAX_TOOL_ROUNDS}-round SQL tool limit",
                input_tokens=total_input,
                output_tokens=total_output,
                cost_usd=compute_cost(total_input, total_output, total_cached_input),
                actual_model=actual_model,
            )

        return do_attempt

    return factory


def run(scenarios):
    api_key = os.getenv("MOONSHOT_API_KEY") or os.getenv("KIMI_API_KEY")
    if not api_key:
        raise ValueError(
            "MOONSHOT_API_KEY bulunamadı. benchmarks/.env dosyasını güncelleyin."
        )

    base_url = os.getenv("KIMI_BASE_URL") or DEFAULT_BASE_URL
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
