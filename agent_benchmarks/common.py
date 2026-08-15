"""
Shared helpers for the benchmark runner scripts.

None of the functions here make an API call directly - each provider's own module
(gpt.py / claude.py / gemini_pro.py / qwen.py / deepseek.py / kimi.py)
handles its own file upload and
API mechanics. This module only handles scenario loading, error classification, and
result logging.

DESIGN NOTE - EVERY ATTEMPT IS LOGGED, SUCCESSFUL OR NOT
A request that times out can still have been fully processed (and billed) on the
provider's server even though the client never receives a usable response. To keep the
script's cost/time accounting honest, every attempt (not just the final successful one)
is appended to attempts.csv, so a long-running failed attempt is still visible and can be
cross-checked against the provider's own billing dashboard.

DESIGN NOTE - ONE SHARED RESULTS FILE
All providers write into the same results.csv / attempts.csv (distinguished by the
model_key column) rather than one file per provider, so the full comparison lives in a
single place.

DESIGN NOTE - TRACKS
This public harness exposes only the two pinned agent tracks described in the package
README: DABstep-20-development and InfiAgent-DABench-ML20. The proprietary VisorEngine
adapter is deliberately not part of this package.
call set_track(name) before loading scenarios or running a provider.
"""

import json
import re
import csv
import time
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Callable, Tuple

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Identifies every attempts.csv/results.csv row written by THIS process invocation, so a
# later run of the same track (results are append-only, see append_row_csv below) can be
# told apart from all previous runs instead of blending into one undated history.
RUN_ID = uuid.uuid4().hex[:12]
RUN_STARTED_AT = datetime.now(timezone.utc).isoformat(timespec="seconds")

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DABSTEP_DATA_DIR = PACKAGE_ROOT / "dabstep"
INFIAGENT_DIR = PACKAGE_ROOT / "infiagent_ml20"
INFIAGENT_DATA_DIR = INFIAGENT_DIR / "data"
INFIAGENT_TABLES_DIR = INFIAGENT_DATA_DIR / "da-dev-tables"
INFIAGENT_QUESTIONS_FILE = INFIAGENT_DATA_DIR / "da-dev-questions.jsonl"
INFIAGENT_LABELS_FILE = INFIAGENT_DATA_DIR / "da-dev-labels.jsonl"
INFIAGENT_ML_DIR = ROOT / "infiagent_dabench_ml"
INFIAGENT_ML_DATA_DIR = INFIAGENT_ML_DIR / "data"
INFIAGENT_ML_QUESTIONS_FILE = INFIAGENT_ML_DATA_DIR / "da-dev-questions.jsonl"
INFIAGENT_ML_LABELS_FILE = INFIAGENT_ML_DATA_DIR / "da-dev-labels.jsonl"
INFIAGENT_ML_10_DIR = ROOT / "infiagent_dabench_ml_10"
INFIAGENT_ML_10_DATA_DIR = INFIAGENT_ML_10_DIR / "data"
INFIAGENT_ML_10_QUESTIONS_FILE = INFIAGENT_ML_10_DATA_DIR / "da-dev-questions.jsonl"
INFIAGENT_ML_10_LABELS_FILE = INFIAGENT_ML_10_DATA_DIR / "da-dev-labels.jsonl"
INFIAGENT_ML_20_DIR = PACKAGE_ROOT / "infiagent_ml20"
INFIAGENT_ML_20_DATA_DIR = INFIAGENT_ML_20_DIR / "data"
INFIAGENT_ML_20_QUESTIONS_FILE = INFIAGENT_ML_20_DATA_DIR / "da-dev-questions.jsonl"
INFIAGENT_ML_20_LABELS_FILE = INFIAGENT_ML_20_DATA_DIR / "da-dev-labels.jsonl"
DAEVAL_VERIFIED_DIR = ROOT / "daeval_verified"
DAEVAL_VERIFIED_DATA_DIR = DAEVAL_VERIFIED_DIR / "data"
DAEVAL_VERIFIED_TABLES_DIR = DAEVAL_VERIFIED_DATA_DIR / "tables"
DAEVAL_VERIFIED_QUESTIONS_FILE = DAEVAL_VERIFIED_DATA_DIR / "questions.jsonl"
DAEVAL_VERIFIED_LABELS_FILE = DAEVAL_VERIFIED_DATA_DIR / "labels.jsonl"
SHARED_SCENARIOS_FILE = ROOT / "scenarios.txt"

TRACKS = ["dabstep", "infiagent_dabench_ml_20"]
CURRENT_TRACK = None
SCENARIOS_FILE = None
RESULTS_DIR = None

# Extra, non-tabular reference documents specific to one track (e.g. a policy manual that
# must be read to know a threshold/rate) - kept separate from DATA_FILES/
# get_data_file_paths() below.
TRACK_CONTEXT_FILES = {
    "dabstep": ["fees.json", "manual.md", "merchant_data.json", "payments-readme.md"],
}

# Where a track's context files live, if not the track's own folder (default).
TRACK_CONTEXT_DIR_OVERRIDE = {
    "dabstep": DABSTEP_DATA_DIR / "context",
}

# dabstep uses its own real dataset (not Olist) - these two overrides point
# get_data_file_paths()/total_real_row_count() at it instead.
TRACK_DATA_DIR_OVERRIDE = {
    "dabstep": DABSTEP_DATA_DIR / "context",
}
TRACK_DATA_FILES_OVERRIDE = {
    "dabstep": ["payments.csv", "merchant_category_codes.csv", "acquirer_countries.csv"],
}


_RESULTS_TAG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


def set_track(track: str, results_tag: str | None = None):
    """Points SCENARIOS_FILE (the shared scenarios.txt) / RESULTS_DIR (the track's own
    subfolder) at the given track. Must be called before load_scenarios() or any
    provider's run()/main()."""
    global CURRENT_TRACK, SCENARIOS_FILE, RESULTS_DIR
    if track not in TRACKS:
        raise ValueError(f"Unknown track '{track}', expected one of {TRACKS}")
    CURRENT_TRACK = track
    SCENARIOS_FILE = SHARED_SCENARIOS_FILE
    if results_tag:
        if not _RESULTS_TAG_PATTERN.fullmatch(results_tag):
            raise ValueError(
                "results_tag must be 1-80 characters using letters, numbers, '.', '_' or '-'"
            )
        RESULTS_DIR = PACKAGE_ROOT / "results" / track / "result_sets" / results_tag
    else:
        RESULTS_DIR = PACKAGE_ROOT / "results" / track
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


set_track("dabstep")  # default active track; callers still select explicitly in normal use


def is_daeval_track() -> bool:
    """Both DAEval releases share the same one-CSV/tagged-answer mechanics."""
    return CURRENT_TRACK == "infiagent_dabench_ml_20"


def get_daeval_assets() -> tuple[Path, Path, Path]:
    if CURRENT_TRACK == "daeval_verified":
        return (
            DAEVAL_VERIFIED_QUESTIONS_FILE,
            DAEVAL_VERIFIED_LABELS_FILE,
            DAEVAL_VERIFIED_TABLES_DIR,
        )
    if CURRENT_TRACK == "infiagent_dabench_ml":
        return (
            INFIAGENT_ML_QUESTIONS_FILE,
            INFIAGENT_ML_LABELS_FILE,
            INFIAGENT_TABLES_DIR,
        )
    if CURRENT_TRACK == "infiagent_dabench_ml_10":
        return (
            INFIAGENT_ML_10_QUESTIONS_FILE,
            INFIAGENT_ML_10_LABELS_FILE,
            INFIAGENT_TABLES_DIR,
        )
    if CURRENT_TRACK == "infiagent_dabench_ml_20":
        return (
            INFIAGENT_ML_20_QUESTIONS_FILE,
            INFIAGENT_ML_20_LABELS_FILE,
            INFIAGENT_TABLES_DIR,
        )
    return INFIAGENT_QUESTIONS_FILE, INFIAGENT_LABELS_FILE, INFIAGENT_TABLES_DIR

# Raw source files, kept UNMERGED - each is uploaded as its own file, matching how a real
# user would drag-and-drop every file individually into a chat UI rather than pre-joining
# them into a single CSV.
DATA_FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
]


_SECTION_HEADER_PATTERN = re.compile(r"^#\s*=+\s*([A-Za-z_]\w*)\s*=+\s*$")


def load_scenarios() -> List[Dict[str, str]]:
    """Reads the shared scenarios.txt and returns only the CURRENT track's section as
    [{'id': 'D01', 'prompt': '...'}, ...]. Each track's questions live under their own
    '# ============ <track> ============' header; lines before the first such header (or
    the whole file, if it has none) are treated as belonging to every track. Blank lines
    and other '#' comments are skipped."""
    if is_daeval_track():
        questions_file, _, _ = get_daeval_assets()
        scenarios = []
        with open(questions_file, encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                prompt = (
                    f"DATASET FILE: {item['file_name']}\n\n"
                    f"QUESTION:\n{item['question']}\n\n"
                    f"CONSTRAINTS:\n{item['constraints']}\n\n"
                    f"REQUIRED OUTPUT FORMAT:\n{item['format']}"
                )
                scenarios.append({
                    "id": str(item["id"]),
                    "prompt": prompt,
                    "question": item["question"],
                    "constraints": item["constraints"],
                    "format": item["format"],
                    "file_name": item["file_name"],
                    "concepts": item.get("concepts", []),
                    "level": item.get("level", ""),
                })
        return scenarios

    if CURRENT_TRACK == "dabstep":
        task_dir = DABSTEP_DATA_DIR / "tasks"
        guideline_path = task_dir / "local_guidelines.json"
        local_guidelines = (
            json.loads(guideline_path.read_text(encoding="utf-8"))
            if guideline_path.is_file()
            else {}
        )
        scenarios = []
        for filename in ("dev.jsonl", "extended_local.jsonl"):
            path = task_dir / filename
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    task_id = str(item["task_id"])
                    guideline = item.get("guidelines") or local_guidelines.get(task_id, "")
                    prompt = str(item["question"]).strip()
                    if guideline:
                        prompt += f" (Answer format: {guideline})"
                    scenarios.append({"id": task_id, "prompt": prompt})
        return scenarios

    scenarios = []
    in_section = True
    with open(SCENARIOS_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            header = _SECTION_HEADER_PATTERN.match(line)
            if header:
                in_section = (header.group(1) == CURRENT_TRACK)
                continue
            if not line or line.startswith("#") or not in_section:
                continue
            if ":" not in line:
                continue
            sid, prompt = line.split(":", 1)
            scenarios.append({"id": sid.strip(), "prompt": prompt.strip()})
    return scenarios


def get_data_file_paths(scenarios: Optional[List[Dict[str, str]]] = None) -> Dict[str, Path]:
    """Returns the real paths to the raw tabular data files (filename -> Path) for the
    CURRENT track. Defaults to the shared Olist files in data/; a track in
    TRACK_DATA_DIR_OVERRIDE/TRACK_DATA_FILES_OVERRIDE (e.g. dabstep) gets its own dataset
    instead."""
    if is_daeval_track():
        _, _, tables_dir = get_daeval_assets()
        if scenarios is None:
            files = sorted(path.name for path in tables_dir.glob("*.csv"))
        else:
            files = sorted({scenario["file_name"] for scenario in scenarios})
        paths = {
            name: tables_dir / name
            for name in files
            if (tables_dir / name).exists()
        }
        missing = [name for name in files if name not in paths]
        if missing:
            raise FileNotFoundError(
                f"DAEval question files are missing from {tables_dir}: {missing}"
            )
        return paths

    data_dir = TRACK_DATA_DIR_OVERRIDE.get(CURRENT_TRACK, DATA_DIR)
    files = TRACK_DATA_FILES_OVERRIDE.get(CURRENT_TRACK, DATA_FILES)
    paths = {name: data_dir / name for name in files if (data_dir / name).exists()}
    missing = [name for name in files if not (data_dir / name).exists()]
    if missing:
        print(f"[WARNING] Missing files in {data_dir}, skipping: {missing}")
    return paths


def select_scenario_file_paths(
    file_paths: Dict[str, Path], scenario: Dict[str, str]
) -> Dict[str, Path]:
    """Return only the file(s) an individual scenario is allowed to see.

    DAEval pairs each question with one CSV. Selecting here prevents accidental leakage
    or needless context/cost from attaching all public validation tables to every
    request. Other tracks intentionally use their complete multi-file bundle.
    """
    if not is_daeval_track():
        return dict(file_paths)
    filename = scenario.get("file_name", "")
    if filename not in file_paths:
        raise FileNotFoundError(f"No uploaded/local resource found for DAEval file {filename!r}")
    return {filename: file_paths[filename]}


def select_scenario_resources(resources, scenario: Dict[str, str]) -> list:
    """Provider-agnostic counterpart of select_scenario_file_paths().

    Upload-capable providers keep resources in a ``filename -> remote object/id`` map.
    Tests and legacy callers may still pass a list, which remains unchanged.
    """
    if not isinstance(resources, dict):
        return list(resources)
    if not is_daeval_track():
        return list(resources.values())
    filename = scenario.get("file_name", "")
    if filename not in resources:
        raise FileNotFoundError(f"No provider resource found for DAEval file {filename!r}")
    return [resources[filename]]


def get_track_context_files() -> Dict[str, Path]:
    """Extra non-tabular reference documents (e.g. policy_manual.md, or dabstep's
    fees.json/manual.md) for the CURRENT track, if any - empty for tracks that don't
    define any in TRACK_CONTEXT_FILES."""
    context_dir = TRACK_CONTEXT_DIR_OVERRIDE.get(CURRENT_TRACK, ROOT / CURRENT_TRACK)
    paths = {}
    for name in TRACK_CONTEXT_FILES.get(CURRENT_TRACK, []):
        p = context_dir / name
        if p.exists():
            paths[name] = p
        else:
            print(f"[WARNING] Missing track context file {p}, skipping")
    return paths


def guess_mime_type(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".md"):
        return "text/markdown"
    if lower.endswith(".json"):
        return "application/json"
    return "text/csv"


def total_real_row_count() -> int:
    """The TRUE row count of the current track's primary data file (olist_orders_dataset.csv
    for the Olist-based tracks, payments.csv for dabstep), used to cross-check a model's
    self-reported 'how many rows did you process' claim."""
    if is_daeval_track():
        # DAEval has a different source CSV per question and does not use the Olist
        # self-reported row-count diagnostic.
        return -1
    data_dir = TRACK_DATA_DIR_OVERRIDE.get(CURRENT_TRACK, DATA_DIR)
    files = TRACK_DATA_FILES_OVERRIDE.get(CURRENT_TRACK, DATA_FILES)
    path = data_dir / files[0]
    if not path.exists():
        return -1
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1  # exclude header


def load_results_deduped(path: Path) -> pd.DataFrame:
    """Reads results.csv and drops duplicate (model_key, scenario_id) rows, keeping the
    last one. Result files are append-only, so re-running a script for a model that
    already has data for a given scenario would otherwise create duplicate rows."""
    df = pd.read_csv(path)
    return df.drop_duplicates(subset=["model_key", "scenario_id"], keep="last").reset_index(drop=True)


def load_latest_run(path: Path) -> pd.DataFrame:
    """Reads results.csv/attempts.csv and returns only the rows written by the most
    recent invocation of the script (the highest ``run_started_at``), instead of the
    whole append-only history. Older files without a ``run_id`` column (predating this
    field) return unfiltered, since there is nothing to distinguish runs by."""
    df = pd.read_csv(path)
    if "run_id" not in df.columns or df["run_id"].isna().all():
        return df
    latest_id = df.loc[df["run_started_at"].idxmax(), "run_id"]
    return df[df["run_id"] == latest_id].reset_index(drop=True)


# ---------------------------------------------------------------------------
# ERROR CLASSIFICATION
# ---------------------------------------------------------------------------

_TRANSIENT_MARKERS = ["rate limit", "rate_limit", "429", "timeout", "timed out",
                      "overloaded", "503", "502", "connection", "temporarily unavailable",
                      "network is unreachable", "network unreachable"]
_PERMANENT_MARKERS = ["context_length_exceeded", "context length", "maximum context",
                      "too many tokens", "token limit", "invalid_request_error",
                      "string too long", "payload too large", "tool limit", "413"]
_BUDGET_EXHAUSTED_MARKERS = [
    "insufficient_quota", "insufficient quota", "exceeded your current quota",
    "billing", "credit balance", "credit balance is too low", "payment required",
    "402", "resource_exhausted", "permission_denied", "denied access",
    "project has been denied", "dunning",
]


def classify_error(exc_or_msg) -> str:
    """Returns 'transient' (worth retrying), 'permanent' (specific to this request, won't
    change on retry), or 'unknown'. Budget exhaustion is checked separately since it
    concerns the whole account, not a single request."""
    msg = str(exc_or_msg).lower()
    if any(m in msg for m in _PERMANENT_MARKERS):
        return "permanent"
    if any(m in msg for m in _TRANSIENT_MARKERS):
        return "transient"
    return "unknown"


def is_budget_exhausted(exc_or_msg) -> bool:
    return any(m in str(exc_or_msg).lower() for m in _BUDGET_EXHAUSTED_MARKERS)


# ---------------------------------------------------------------------------
# SELF-REPORTED ROW COUNT
# ---------------------------------------------------------------------------

ROW_COUNT_INSTRUCTION = (
    "\n\n---\n(Note: at the very END of your answer, add the exact total number of order "
    "rows you actually inspected/processed, in this exact format: 'ROWS_PROCESSED: <number>' "
    "- if you did not see the full data or used sampling, report that honestly, do not guess.)"
)

_ROW_COUNT_PATTERN = re.compile(r"ROWS_PROCESSED:\s*([\d.,]+)")


def extract_claimed_row_count(text: str) -> Optional[int]:
    if not text:
        return None
    m = _ROW_COUNT_PATTERN.search(text)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", "").replace(".", ""))
    except ValueError:
        return None


TABLE_OUTPUT_INSTRUCTION = (
    "\n\nIMPORTANT - OUTPUT FORMAT: Do not write your answer as long prose or bullet "
    "points. Instead, give the requested number(s) ONLY as a markdown table, in this "
    "format:\n\n| Metric | Value |\n|---|---|\n| <metric name> | <number> |\n\nA brief "
    "methodology note may be added, but the RESULT must always be in a table like above."
)

# dabstep questions each carry their OWN official answer-format guideline (already embedded
# in scenarios.txt, e.g. "in this format: {card_scheme}:{fee}") - a generic markdown-table
# instruction would fight that. This only asks for a clean, gradable final-answer line; the
# actual format is whatever that question's own guideline says.
DABSTEP_FINAL_ANSWER_INSTRUCTION = (
    "\n\nIMPORTANT - OUTPUT FORMAT: work through the problem, then end your response with a "
    "single line in EXACTLY this form (nothing else on that line):\nFINAL ANSWER: <answer>\n"
    "<answer> must follow the answer-format guideline given in the question above."
)

INFIAGENT_FINAL_ANSWER_INSTRUCTION = (
    "\n\nIMPORTANT: Return every @answer_name[value] tag requested in REQUIRED OUTPUT "
    "FORMAT, with the exact tag names and required rounding. You may explain your work, "
    "but do not replace, rename, or omit those machine-graded tags."
)


def get_output_instruction() -> str:
    if CURRENT_TRACK == "dabstep":
        return DABSTEP_FINAL_ANSWER_INSTRUCTION
    if is_daeval_track():
        return INFIAGENT_FINAL_ANSWER_INSTRUCTION
    return TABLE_OUTPUT_INSTRUCTION


def get_row_count_instruction() -> str:
    """ROW_COUNT_INSTRUCTION is specific to the Olist order-count honesty check - meaningless
    (and just noise) for dabstep's own dataset, so it's suppressed for that track."""
    return ROW_COUNT_INSTRUCTION if CURRENT_TRACK == "doc_reasoning" else ""


# ---------------------------------------------------------------------------
# RESULT / ATTEMPT RECORD STRUCTURES
# ---------------------------------------------------------------------------

@dataclass
class Attempt:
    """A single API call attempt - logged to attempts.csv whether it succeeded or not."""
    model_key: str
    scenario_id: str
    attempt_number: int
    success: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    elapsed_seconds: float
    error: str = ""
    error_type: str = ""


@dataclass
class ScenarioResult:
    model_key: str
    scenario_id: str
    prompt: str
    response_text: str
    total_attempts: int
    successful: bool
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    total_elapsed_seconds: float
    final_error: str = ""
    final_error_type: str = ""
    claimed_row_count: Optional[int] = None
    actual_row_count: int = -1
    actual_model: str = ""
    truncated: bool = False


def _csv_path(kind: str) -> Path:
    return RESULTS_DIR / f"{kind}.csv"


def append_row_csv(path: Path, row: dict):
    """Appends the row to the CSV, creating it with headers if it doesn't exist yet -
    called right after each scenario, so a run interrupted partway through does not lose
    the data collected so far.

    If ``row`` carries columns an existing file's header doesn't have yet (e.g. an older
    results.csv predating run_id/run_started_at), the file is widened in place first:
    existing rows keep their values and simply get blank cells for the new columns. This
    keeps one CSV per track readable as a single table instead of silently shifting
    columns out of alignment with the header.
    """
    fieldnames = list(row.keys())
    file_exists = path.exists() and path.stat().st_size > 0
    if file_exists:
        with open(path, newline="", encoding="utf-8") as f:
            existing_header = next(csv.reader(f), [])
        missing = [name for name in fieldnames if name not in existing_header]
        if missing:
            with open(path, newline="", encoding="utf-8") as f:
                existing_rows = list(csv.DictReader(f))
            fieldnames = existing_header + missing
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(existing_rows)
        else:
            fieldnames = existing_header

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_attempt(attempt: Attempt):
    append_row_csv(
        _csv_path("attempts"), {"run_id": RUN_ID, "run_started_at": RUN_STARTED_AT, **asdict(attempt)}
    )


def save_result(result: ScenarioResult):
    append_row_csv(
        _csv_path("results"), {"run_id": RUN_ID, "run_started_at": RUN_STARTED_AT, **asdict(result)}
    )


def save_upload_seconds(model_key: str, seconds: float):
    """Merges into a single results/upload_seconds.json ({model_key: seconds, ...})
    rather than one file per model."""
    import json
    path = RESULTS_DIR / "upload_seconds.json"
    data = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    data[model_key] = round(seconds, 2)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"    [UPLOAD TIME] {model_key}: {seconds:.2f}s -> {path}")


# ---------------------------------------------------------------------------
# SHARED "RUN SCENARIO + LOG EVERY ATTEMPT" LOOP
# ---------------------------------------------------------------------------
# do_attempt(): a no-argument function that returns
#   (response_text, input_tokens, output_tokens, cost_usd, actual_model, truncated)
# on success, or raises an Exception on failure.

def run_scenario_with_logging(
    model_key: str,
    scenario: Dict[str, str],
    do_attempt: Callable[[], Tuple[str, int, int, float, str, bool]],
    actual_row_count: int,
    max_retries: int = 3,
) -> Tuple[ScenarioResult, str]:
    """Always returns ``(result, stop_remaining_reason)``.

    The second value is empty for an ordinary success/failure. It is populated when
    every remaining scenario would deterministically fail too, for example after account
    budget exhaustion or a provider-wide file/context capability rejection.
    """
    attempts: List[Attempt] = []
    failure_actual_model = ""
    stop_remaining_reason = ""

    for attempt_num in range(1, max_retries + 2):
        start = time.time()
        try:
            text, in_tok, out_tok, cost, actual_model, truncated = do_attempt()
            elapsed = round(time.time() - start, 2)
            attempt = Attempt(model_key, scenario["id"], attempt_num, True, in_tok, out_tok, cost, elapsed)
            attempts.append(attempt)
            save_attempt(attempt)

            total_cost = round(sum(a.cost_usd for a in attempts), 4)
            total_in = sum(a.input_tokens for a in attempts)
            total_out = sum(a.output_tokens for a in attempts)
            total_time = round(sum(a.elapsed_seconds for a in attempts), 2)

            result = ScenarioResult(
                model_key=model_key, scenario_id=scenario["id"], prompt=scenario["prompt"],
                response_text=text, total_attempts=attempt_num, successful=True,
                total_input_tokens=total_in, total_output_tokens=total_out,
                total_cost_usd=total_cost, total_elapsed_seconds=total_time,
                claimed_row_count=extract_claimed_row_count(text),
                actual_row_count=actual_row_count,
                actual_model=actual_model, truncated=truncated,
            )
            save_result(result)
            return result, ""

        except Exception as e:
            elapsed = round(time.time() - start, 2)
            err_msg = str(e)
            err_type = classify_error(err_msg)
            budget_gone = is_budget_exhausted(err_msg)
            provider_unavailable = bool(getattr(e, "stop_remaining", False))
            # Agent providers can make multiple successful, billable API calls inside a
            # single benchmark attempt before failing (for example at a tool-round cap).
            # Preserve usage carried by their exception instead of logging a false zero.
            failed_in = int(getattr(e, "input_tokens", 0) or 0)
            failed_out = int(getattr(e, "output_tokens", 0) or 0)
            failed_cost = round(float(getattr(e, "cost_usd", 0.0) or 0.0), 4)
            failure_actual_model = getattr(e, "actual_model", "") or failure_actual_model
            attempt = Attempt(
                model_key, scenario["id"], attempt_num, False,
                failed_in, failed_out, failed_cost, elapsed, err_msg, err_type,
            )
            attempts.append(attempt)
            save_attempt(attempt)

            if budget_gone:
                print(f"    [BUDGET EXHAUSTED] {model_key} can no longer be called: {err_msg[:200]}")
                stop_remaining_reason = "BUDGET EXHAUSTED - ran out on a previous scenario"
                break
            if provider_unavailable:
                print(f"    [PROVIDER CAPABILITY LIMIT] remaining scenarios will be skipped: {err_msg[:200]}")
                stop_remaining_reason = err_msg
                break
            if err_type == "permanent":
                print(f"    [PERMANENT ERROR] will not retry: {err_msg[:200]}")
                break
            if attempt_num <= max_retries:
                sleep_time = (10 * (2 ** (attempt_num - 1))) + random.uniform(0, 2)
                print(f"    [{err_type or 'unknown'} error] attempt {attempt_num} failed, "
                      f"retrying in {sleep_time:.0f}s: {err_msg[:150]}")
                time.sleep(sleep_time)
                continue
            print(f"    [FAILED] giving up after {max_retries} retries: {err_msg[:200]}")
            break

    total_cost = round(sum(a.cost_usd for a in attempts), 4)
    total_in = sum(a.input_tokens for a in attempts)
    total_out = sum(a.output_tokens for a in attempts)
    total_time = round(sum(a.elapsed_seconds for a in attempts), 2)
    last = attempts[-1]
    budget_gone = is_budget_exhausted(last.error)
    provider_unavailable = bool(stop_remaining_reason and not budget_gone)

    result = ScenarioResult(
        model_key=model_key, scenario_id=scenario["id"], prompt=scenario["prompt"],
        response_text="", total_attempts=len(attempts), successful=False,
        total_input_tokens=total_in, total_output_tokens=total_out,
        total_cost_usd=total_cost, total_elapsed_seconds=total_time,
        final_error=("BUDGET EXHAUSTED - " if budget_gone else "") + last.error,
        final_error_type=(
            "budget_exhausted" if budget_gone
            else "provider_capability" if provider_unavailable
            else last.error_type
        ),
        actual_row_count=actual_row_count,
        actual_model=failure_actual_model,
    )
    save_result(result)
    return result, stop_remaining_reason


def run_all_scenarios(model_key: str, scenarios: List[Dict[str, str]],
                       make_do_attempt: Callable[[Dict[str, str]], Callable],
                       actual_row_count: int, sleep_between: float = 2.0):
    """Runs all scenarios in order for one model. make_do_attempt(scenario) is a factory
    returning a do_attempt function (each scenario needs a different prompt/file
    reference). If the budget runs out, remaining scenarios are logged as skipped and the
    loop ends cleanly (the script does not crash - everything collected so far stays in
    results/)."""
    stop_remaining_reason = ""
    for i, scenario in enumerate(scenarios):
        print(f"\n=== [{i+1}/{len(scenarios)}] {scenario['id']}: {scenario['prompt'][:70]}... ===")
        if stop_remaining_reason:
            print(f"    SKIPPED - {stop_remaining_reason}")
            budget_exhausted = stop_remaining_reason.startswith("BUDGET EXHAUSTED")
            result = ScenarioResult(
                model_key=model_key, scenario_id=scenario["id"], prompt=scenario["prompt"],
                response_text="", total_attempts=0, successful=False,
                total_input_tokens=0, total_output_tokens=0, total_cost_usd=0.0,
                total_elapsed_seconds=0.0, final_error=stop_remaining_reason,
                final_error_type=(
                    "budget_exhausted" if budget_exhausted else "provider_capability"
                ),
                actual_row_count=actual_row_count,
            )
            save_result(result)
            continue

        do_attempt = make_do_attempt(scenario)
        result, stop_remaining_reason = run_scenario_with_logging(
            model_key, scenario, do_attempt, actual_row_count)

        status = "SUCCESS" if result.successful else "FAILED"
        print(f"    -> {status} | attempts={result.total_attempts} | "
              f"tokens(in/out)={result.total_input_tokens}/{result.total_output_tokens} | "
              f"cost=${result.total_cost_usd} | time={result.total_elapsed_seconds}s")

        if not stop_remaining_reason:
            time.sleep(sleep_between)

    print(f"\nAll scenarios done. Results: {_csv_path('results')}")
    print(f"Per-attempt detail: {_csv_path('attempts')}")
