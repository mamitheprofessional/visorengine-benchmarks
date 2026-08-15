"""
GPT provider - full raw dataset upload, code execution enabled.

All raw Olist CSV files are uploaded individually (not pre-merged), matching how a user
would attach every file to a chat and ask a question in natural language. The code
interpreter tool is left enabled, matching the default web UI behavior.

Run standalone: python gpt.py
"""

import os
import time

from openai import OpenAI

import common
from common import (
    load_scenarios, get_data_file_paths, total_real_row_count,
    run_all_scenarios, save_upload_seconds, get_output_instruction,
)

MODEL_KEY = "gpt"
MODEL_NAME = "gpt-5.6-sol"

# $ / 1M tokens - confirm against current pricing before a real run.
PRICING = {"input": 2.00, "output": 8.00}

INSTRUCTIONS = "Respond in English. Use the attached files to answer the question."


def compute_cost(input_tokens: int, output_tokens: int) -> float:
    return round((input_tokens / 1_000_000) * PRICING["input"]
                 + (output_tokens / 1_000_000) * PRICING["output"], 4)


def upload_all_files(client, file_paths: dict) -> dict:
    file_ids = {}
    for name, path in file_paths.items():
        print(f"  Uploading: {name}")
        with open(path, "rb") as f:
            file_obj = client.files.create(file=(name, f), purpose="user_data")
        file_ids[name] = file_obj.id
    return file_ids


def make_do_attempt_factory(client, file_ids):
    def factory(scenario: dict):
        prompt = scenario["prompt"] + get_output_instruction() + common.get_row_count_instruction()
        scenario_file_ids = common.select_scenario_resources(file_ids, scenario)

        def do_attempt():
            resp = client.responses.create(
                model=MODEL_NAME,
                instructions=INSTRUCTIONS,
                input=prompt,
                tools=[{
                    "type": "code_interpreter",
                    "container": {"type": "auto", "file_ids": scenario_file_ids},
                }],
            )
            text = resp.output_text
            in_tok = resp.usage.input_tokens
            out_tok = resp.usage.output_tokens
            cost = compute_cost(in_tok, out_tok)
            actual_model = getattr(resp, "model", MODEL_NAME)
            truncated = (
                getattr(resp, "status", "") == "incomplete"
                and getattr(getattr(resp, "incomplete_details", None), "reason", "") == "max_output_tokens"
            )
            return text, in_tok, out_tok, cost, actual_model, truncated

        return do_attempt
    return factory


def run(scenarios):
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=0, timeout=300.0)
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
