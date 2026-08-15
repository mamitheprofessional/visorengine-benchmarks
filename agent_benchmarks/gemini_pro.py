"""
Gemini Pro provider - full raw dataset upload, code execution enabled.

KNOWN LIMITATION: uploading the complete raw dataset this way causes Gemini's own file +
code-execution pipeline to inline the file content into the prompt token budget (visible
as a large tool_use_prompt_token_count), which can exceed the model's context window on
the full dataset. This is not run by default in run_benchmark.py's "all" - run it directly
(python gemini_pro.py) if you want to try it anyway.

Run standalone: python gemini_pro.py
"""

import io
import os
import time

from google import genai
from google.genai import types

import common
from common import (
    load_scenarios, get_data_file_paths, total_real_row_count,
    run_all_scenarios, save_upload_seconds, get_output_instruction,
)

MODEL_KEY = "gemini_pro"
MODEL_NAME = "gemini-3.1-pro-preview"

# $ / 1M tokens - confirm against current pricing before a real run.
PRICING = {"input": 2.00, "output": 12.00}

DABSTEP_CAPABILITY_FAILURE = (
    "Gemini file-upload/context capability limit: the complete DABstep bundle exceeds "
    "Gemini 3.1 Pro's 1,048,576-token input window, and application/json inputs are "
    "unsupported by Gemini Code Execution."
)


class GeminiCapabilityError(RuntimeError):
    """A deterministic Files API/Code Execution limit shared by every scenario."""

    stop_remaining = True


def compute_cost(input_tokens: int, output_tokens: int) -> float:
    return round((input_tokens / 1_000_000) * PRICING["input"]
                 + (output_tokens / 1_000_000) * PRICING["output"], 4)


def upload_all_files(client, file_paths: dict) -> dict:
    file_objs = {}
    for name, path in file_paths.items():
        print(f"  Uploading: {name}")
        with open(path, "rb") as f:
            file_obj = client.files.upload(
                file=io.BytesIO(f.read()),
                config=types.UploadFileConfig(mime_type=common.guess_mime_type(name), display_name=name),
            )
        file_objs[name] = file_obj
    return file_objs


def make_do_attempt_factory(client, file_objs):
    def factory(scenario: dict):
        prompt = scenario["prompt"] + get_output_instruction() + common.get_row_count_instruction()
        scenario_file_objs = common.select_scenario_resources(file_objs, scenario)

        def do_attempt():
            try:
                resp = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=[*scenario_file_objs, prompt],
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(code_execution=types.ToolCodeExecution())]
                    ),
                )
            except Exception as exc:
                message = str(exc).lower()
                known_file_limit = (
                    "input token count exceeds the maximum number of tokens" in message
                    or "application/json is not supported for code execution" in message
                )
                if common.CURRENT_TRACK == "dabstep" and known_file_limit:
                    raise GeminiCapabilityError(DABSTEP_CAPABILITY_FAILURE) from exc
                raise
            usage = resp.usage_metadata
            text = resp.text or ""
            # tool_use_prompt_token_count and thoughts_token_count must be included or
            # cost is significantly understated (see module docstring).
            in_tok = usage.prompt_token_count + (getattr(usage, "tool_use_prompt_token_count", None) or 0)
            out_tok = usage.candidates_token_count + (getattr(usage, "thoughts_token_count", None) or 0)
            cost = compute_cost(in_tok, out_tok)
            actual_model = getattr(resp, "model_version", MODEL_NAME)
            finish_reason = getattr(resp.candidates[0], "finish_reason", None) if resp.candidates else None
            truncated = str(finish_reason) in ("FinishReason.MAX_TOKENS", "MAX_TOKENS")
            return text, in_tok, out_tok, cost, actual_model, truncated

        return do_attempt
    return factory


def run(scenarios):
    client = genai.Client(
        api_key=os.environ["GOOGLE_API_KEY"],
        http_options=types.HttpOptions(timeout=300_000),
    )
    file_paths = {**get_data_file_paths(scenarios), **common.get_track_context_files()}

    start = time.time()
    file_objs = upload_all_files(client, file_paths)
    save_upload_seconds(MODEL_KEY, time.time() - start)

    factory = make_do_attempt_factory(client, file_objs)
    run_all_scenarios(MODEL_KEY, scenarios, factory, actual_row_count=total_real_row_count())


def main():
    import sys
    if len(sys.argv) > 1:
        common.set_track(sys.argv[1])
    run(common.load_scenarios())


if __name__ == "__main__":
    main()
