"""
Claude provider - full raw dataset upload, code execution enabled.

All raw Olist CSV files are uploaded individually (not pre-merged) via the Files API, and
referenced with container_upload blocks. Code execution is enabled, matching the default
web UI behavior.

Run standalone: python claude.py
"""

import os
import time

import anthropic

import common
from common import (
    load_scenarios, get_data_file_paths, total_real_row_count,
    run_all_scenarios, save_upload_seconds, get_output_instruction,
)

MODEL_KEY = "claude"
MODEL_NAME = "claude-fable-5"

# $ / 1M tokens - confirm against current pricing before a real run. Prompt caching is
# NOT used here - every request sends a fresh file reference.
PRICING = {"input": 10.00, "output": 50.00}

# claude-fable-5 can be expensive enough that the API silently falls back to a cheaper
# or more available model; if that happens the actual model is logged and a warning is
# printed (see do_attempt below) since PRICING would then be approximate.
FALLBACK_PRICING_NOTE = "actual response model differs from the requested one - cost is an approximation"


def compute_cost(input_tokens: int, output_tokens: int) -> float:
    return round((input_tokens / 1_000_000) * PRICING["input"]
                 + (output_tokens / 1_000_000) * PRICING["output"], 4)


def upload_all_files(client, file_paths: dict) -> dict:
    file_ids = {}
    for name, path in file_paths.items():
        print(f"  Uploading: {name}")
        with open(path, "rb") as f:
            file_obj = client.beta.files.upload(
                file=(name, f, common.guess_mime_type(name)),
                betas=["files-api-2025-04-14"],
            )
        file_ids[name] = file_obj.id
    return file_ids


def make_do_attempt_factory(client, file_ids):
    def factory(scenario: dict):
        prompt = scenario["prompt"] + get_output_instruction() + common.get_row_count_instruction()
        scenario_file_ids = common.select_scenario_resources(file_ids, scenario)
        content_blocks = [{"type": "text", "text": prompt}] + [
            {"type": "container_upload", "file_id": fid} for fid in scenario_file_ids
        ]

        def do_attempt():
            with client.beta.messages.stream(
                model=MODEL_NAME,
                max_tokens=32000,
                tools=[{"type": "code_execution_20260521", "name": "code_execution"}],
                betas=["code-execution-2025-05-22", "files-api-2025-04-14"],
                messages=[{"role": "user", "content": content_blocks}],
            ) as stream:
                resp = stream.get_final_message()

            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            in_tok = resp.usage.input_tokens
            out_tok = resp.usage.output_tokens
            cost = compute_cost(in_tok, out_tok)
            actual_model = getattr(resp, "model", MODEL_NAME)
            if actual_model != MODEL_NAME:
                print(f"    [WARNING] requested '{MODEL_NAME}' but got '{actual_model}' - {FALLBACK_PRICING_NOTE}")
            truncated = resp.stop_reason == "max_tokens"
            return text, in_tok, out_tok, cost, actual_model, truncated

        return do_attempt
    return factory


def run(scenarios):
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=0, timeout=300.0)
    file_paths = {**get_data_file_paths(scenarios), **common.get_track_context_files()}

    start = time.time()
    file_ids = upload_all_files(client, file_paths)
    save_upload_seconds(MODEL_KEY, time.time() - start)

    factory = make_do_attempt_factory(client, file_ids)
    run_all_scenarios(MODEL_KEY, scenarios, factory, actual_row_count=total_real_row_count())


def main():
    import sys
    if len(sys.argv) > 1:
        common.set_track(sys.argv[1])
    run(common.load_scenarios())


if __name__ == "__main__":
    main()
