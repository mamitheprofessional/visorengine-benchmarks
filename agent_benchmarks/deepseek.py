"""DeepSeek V4 Pro on QwenCloud, with read-only access to the full raw dataset.

DeepSeek uses the same local, read-only SQLite tool harness as Qwen.  Every raw CSV/JSON
row is loaded into SQLite and the model can inspect it through ``query_sql``; no sampling
or model-generated host code is involved.

The same QwenCloud key and endpoint used by qwen.py are used here::

    DASHSCOPE_API_KEY=sk-ws-...
    QWEN_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1

``DEEPSEEK_BASE_URL`` can optionally override ``QWEN_BASE_URL`` for this runner only.

Run standalone: python deepseek.py dabstep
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

MODEL_KEY = "deepseek"
MODEL_NAME = "deepseek-v4-pro"
DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

# USD / 1M tokens on QwenCloud (not DeepSeek's first-party API prices). QwenCloud's
# automatic implicit cache reports cached tokens separately, so both rates are recorded.
PRICING = {
    "cache_hit_input": 0.20,
    "cache_miss_input": 2.40,
    "output": 4.80,
}

# Reference-only estimate for the same token usage if it had been sent through
# DeepSeek's first-party API. This is not the amount billed by QwenCloud.
DIRECT_PRICING = {
    "cache_hit_input": 0.003625,
    "cache_miss_input": 0.435,
    "output": 0.87,
}

# Keep the same agent/tool budget used by Qwen so the comparison is consistent.
MAX_TOOL_ROUNDS = 20
MAX_OUTPUT_TOKENS = 32_000

INSTRUCTIONS = """Respond in English and solve the user's data-analysis question using
the complete dataset available through the query_sql tool. Never estimate from a sample.
Use SQLite queries for calculations and joins. You may call the tool repeatedly to inspect
or correct your work. Context documents supplied below contain rules that are not present
in the tables; apply them exactly. Follow the requested final answer format."""


class DeepSeekAttemptError(RuntimeError):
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
    cache_hit_tokens: int = 0,
    cache_miss_tokens: int | None = None,
) -> float:
    """Calculate cost from QwenCloud's reported implicit-cache token split."""
    return _compute_cost_with_prices(
        input_tokens,
        output_tokens,
        cache_hit_tokens,
        cache_miss_tokens,
        PRICING,
    )


def compute_direct_reference_cost(
    input_tokens: int,
    output_tokens: int,
    cache_hit_tokens: int = 0,
    cache_miss_tokens: int | None = None,
) -> float:
    """Estimate the same usage at DeepSeek's first-party V4 Pro list prices."""
    return _compute_cost_with_prices(
        input_tokens,
        output_tokens,
        cache_hit_tokens,
        cache_miss_tokens,
        DIRECT_PRICING,
    )


def _compute_cost_with_prices(
    input_tokens: int,
    output_tokens: int,
    cache_hit_tokens: int,
    cache_miss_tokens: int | None,
    prices: dict,
) -> float:
    input_total = max(int(input_tokens or 0), 0)
    cache_hit = min(max(int(cache_hit_tokens or 0), 0), input_total)
    if cache_miss_tokens is None:
        cache_miss = max(input_total - cache_hit, 0)
    else:
        cache_miss = max(int(cache_miss_tokens or 0), 0)
        # Older/partial API responses may expose the fields but leave both at zero.
        if cache_hit + cache_miss == 0 and input_total:
            cache_miss = input_total

    cost = (
        (cache_hit / 1_000_000) * prices["cache_hit_input"]
        + (cache_miss / 1_000_000) * prices["cache_miss_input"]
        + (max(int(output_tokens or 0), 0) / 1_000_000) * prices["output"]
    )
    return round(cost, 4)


def _usage_values(response) -> tuple[int, int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0, 0

    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    hit_raw = getattr(usage, "prompt_cache_hit_tokens", None)
    miss_raw = getattr(usage, "prompt_cache_miss_tokens", None)
    if hit_raw is None:
        details = getattr(usage, "prompt_tokens_details", None)
        hit_raw = getattr(details, "cached_tokens", 0) if details else 0
    cache_hit = int(hit_raw or 0)
    cache_miss = (
        max(input_tokens - cache_hit, 0)
        if miss_raw is None
        else int(miss_raw or 0)
    )
    if cache_hit + cache_miss == 0 and input_tokens:
        cache_miss = input_tokens
    return input_tokens, output_tokens, cache_hit, cache_miss


def _billable_error(
    exc: Exception,
    input_tokens: int,
    output_tokens: int,
    cache_hit_tokens: int,
    cache_miss_tokens: int,
    actual_model: str,
) -> DeepSeekAttemptError:
    return DeepSeekAttemptError(
        str(exc),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=compute_cost(
            input_tokens, output_tokens, cache_hit_tokens, cache_miss_tokens
        ),
        actual_model=actual_model,
    )


def _save_cost_breakdown(
    run_id: str | None,
    scenario_id: str,
    attempt_number: int,
    success: bool,
    input_tokens: int,
    output_tokens: int,
    cache_hit_tokens: int,
    cache_miss_tokens: int,
):
    if run_id is None:
        return
    common.append_row_csv(
        common.RESULTS_DIR / "deepseek_costs.csv",
        {
            "run_id": run_id,
            "scenario_id": scenario_id,
            "attempt_number": attempt_number,
            "success": success,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_hit_tokens": cache_hit_tokens,
            "cache_miss_tokens": cache_miss_tokens,
            "qwencloud_cost_usd": compute_cost(
                input_tokens, output_tokens, cache_hit_tokens, cache_miss_tokens
            ),
            "deepseek_direct_cost_usd": compute_direct_reference_cost(
                input_tokens, output_tokens, cache_hit_tokens, cache_miss_tokens
            ),
        },
    )


def make_do_attempt_factory(
    client: OpenAI,
    conn,
    schema: str,
    documents: str,
    run_id: str | None = None,
):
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
        attempt_number = 0

        def do_attempt():
            nonlocal attempt_number
            attempt_number += 1
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ]
            total_input = 0
            total_output = 0
            total_cache_hit = 0
            total_cache_miss = 0
            actual_model = MODEL_NAME

            for _ in range(MAX_TOOL_ROUNDS):
                try:
                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=messages,
                        tools=[SQL_TOOL],
                        max_completion_tokens=MAX_OUTPUT_TOKENS,
                        extra_body={
                            "enable_thinking": True,
                            "reasoning_effort": "max",
                        },
                    )
                except Exception as exc:
                    if total_input or total_output:
                        _save_cost_breakdown(
                            run_id,
                            scenario["id"],
                            attempt_number,
                            False,
                            total_input,
                            total_output,
                            total_cache_hit,
                            total_cache_miss,
                        )
                        raise _billable_error(
                            exc,
                            total_input,
                            total_output,
                            total_cache_hit,
                            total_cache_miss,
                            actual_model,
                        ) from exc
                    raise

                in_tok, out_tok, cache_hit, cache_miss = _usage_values(response)
                total_input += in_tok
                total_output += out_tok
                total_cache_hit += cache_hit
                total_cache_miss += cache_miss
                actual_model = getattr(response, "model", actual_model) or actual_model

                choice = response.choices[0]
                message = choice.message
                # DeepSeek thinking-mode tool conversations require reasoning_content to
                # be replayed, and require assistant content to be present even if empty.
                assistant_message = message.model_dump(exclude_none=True)
                assistant_message["content"] = message.content or ""
                reasoning_content = getattr(message, "reasoning_content", None)
                if reasoning_content is not None:
                    assistant_message["reasoning_content"] = reasoning_content
                messages.append(assistant_message)

                tool_calls = message.tool_calls or []
                if not tool_calls:
                    _save_cost_breakdown(
                        run_id,
                        scenario["id"],
                        attempt_number,
                        True,
                        total_input,
                        total_output,
                        total_cache_hit,
                        total_cache_miss,
                    )
                    cost = compute_cost(
                        total_input,
                        total_output,
                        total_cache_hit,
                        total_cache_miss,
                    )
                    return (
                        message.content or "",
                        total_input,
                        total_output,
                        cost,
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
                        "content": result,
                    })

            _save_cost_breakdown(
                run_id,
                scenario["id"],
                attempt_number,
                False,
                total_input,
                total_output,
                total_cache_hit,
                total_cache_miss,
            )
            raise DeepSeekAttemptError(
                f"DeepSeek exceeded the {MAX_TOOL_ROUNDS}-round SQL tool limit",
                input_tokens=total_input,
                output_tokens=total_output,
                cost_usd=compute_cost(
                    total_input,
                    total_output,
                    total_cache_hit,
                    total_cache_miss,
                ),
                actual_model=actual_model,
            )

        return do_attempt

    return factory


def run(scenarios):
    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DASHSCOPE_API_KEY bulunamadı. benchmarks/.env dosyasını güncelleyin.")

    base_url = (
        os.getenv("DEEPSEEK_BASE_URL")
        or os.getenv("QWEN_BASE_URL")
        or DEFAULT_BASE_URL
    )

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        timeout=300.0,
    )

    run_id = str(time.time_ns())
    if common.CURRENT_TRACK == "infiagent_dabench":
        start = time.time()
        databases = build_scenario_databases(scenarios)
        save_upload_seconds(MODEL_KEY, time.time() - start)
        factories = {
            filename: make_do_attempt_factory(client, conn, schema, "", run_id=run_id)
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
        factory = make_do_attempt_factory(
            client, conn, schema, documents, run_id=run_id
        )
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
