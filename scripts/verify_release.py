#!/usr/bin/env python3
"""Fail closed when the public benchmark package contains unsafe or inconsistent files."""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True


ROOT = Path(__file__).resolve().parents[1]
PROHIBITED_BASENAMES = {
    ".env",
    "visorengine.py",
    "selector_trace.json",
    "task_contract.json",
}
PROHIBITED_PARTS = {
    "visorengine_sessions",
    "result_sets",
    "__pycache__",
    ".pytest_cache",
    ".cache",
    "cache",
}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".example", ".gitignore"}
SOURCE_SUFFIXES = {".py", ".md", ".txt", ".json", ".example", ".gitignore"}
SECRET_PATTERNS = {
    "OpenAI-style secret": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "Google API secret": re.compile(r"\bAIza[A-Za-z0-9_-]{30,}\b"),
    "Anthropic secret": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
}
ABSOLUTE_HOME = re.compile(r"/home/[A-Za-z0-9._-]+/")
PROPRIETARY_IMPORT = re.compile(r"\b(?:from|import)\s+visorai_engine\b")


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def scan_tree(errors: list[str]) -> None:
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if path.name in PROHIBITED_BASENAMES:
            fail(errors, f"prohibited filename: {relative}")
        if any(part in PROHIBITED_PARTS for part in relative.parts):
            fail(errors, f"prohibited path component: {relative}")
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if path.suffix.lower() not in SOURCE_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if ABSOLUTE_HOME.search(text):
            fail(errors, f"absolute home path in {relative}")
        if PROPRIETARY_IMPORT.search(text):
            fail(errors, f"proprietary engine import in {relative}")
        for label, pattern in SECRET_PATTERNS.items():
            match = pattern.search(text)
            if match:
                fail(errors, f"{label} pattern in {relative}: {match.group()[:8]}…")


def verify_dabstep(errors: list[str]) -> None:
    dev = ROOT / "dabstep/tasks/dev.jsonl"
    extension = ROOT / "dabstep/tasks/extended_local.jsonl"
    if not dev.is_file() or not extension.is_file():
        fail(errors, "DABstep task files are missing")
        return
    dev_count = sum(bool(line) for line in dev.read_text(encoding="utf-8").splitlines())
    extension_count = sum(bool(line) for line in extension.read_text(encoding="utf-8").splitlines())
    if (dev_count, extension_count) != (10, 10):
        fail(errors, f"DABstep split counts must be 10+10, got {dev_count}+{extension_count}")
    required_context = {
        "payments.csv", "fees.json", "manual.md", "merchant_data.json",
        "merchant_category_codes.csv", "acquirer_countries.csv", "payments-readme.md",
    }
    actual = {path.name for path in (ROOT / "dabstep/context").iterdir() if path.is_file()}
    missing = required_context - actual
    if missing:
        fail(errors, "missing DABstep context: " + ", ".join(sorted(missing)))


def verify_infiagent(errors: list[str]) -> None:
    manifest = json.loads((ROOT / "infiagent_ml20/selection_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("scenario_count") != 20 or len(set(manifest.get("scenario_ids", []))) != 20:
        fail(errors, "InfiAgent manifest must pin 20 unique scenarios")
    if len(set(manifest.get("source_csv_files", []))) != 20:
        fail(errors, "InfiAgent manifest must pin 20 distinct CSV files")
    if (ROOT / "infiagent_ml20/data").exists():
        fail(errors, "licensed InfiAgent data directory is present; do not redistribute it")


def verify_openml(errors: list[str]) -> None:
    namespace: dict = {}
    manifest_path = ROOT / "openml_cc18_30/manifests.py"
    tree = ast.parse(manifest_path.read_text(encoding="utf-8"))
    # Importing the manifest is safe, but parsing first catches accidental code corruption.
    compile(tree, str(manifest_path), "exec")
    sys.path.insert(0, str(manifest_path.parent))
    try:
        from manifests import get_manifest  # type: ignore

        manifest = get_manifest("openml_cc18_30")
    finally:
        sys.path.pop(0)
    if len(manifest.task_ids) != 30 or len(set(manifest.task_ids)) != 30:
        fail(errors, "OpenML manifest must pin 30 unique task IDs")


def verify_public_results(errors: list[str]) -> None:
    specs = {
        "dabstep/public_per_task.csv": (140, {"model_key", "scenario_id", "track_split", "accuracy_score"}),
        "infiagent_ml20/public_per_task.csv": (20, {"model_key", "scenario_id", "accuracy_score", "answer_count"}),
        "openml_cc18_30/public_per_task.csv": (90, {"system", "task_id", "fold", "repeat", "benchmark_score"}),
    }
    forbidden_columns = {
        "prompt", "response_text", "note", "error", "final_error", "details_json",
        "code", "reasoning_trace", "target_csv",
    }
    for relative, (expected_rows, required) in specs.items():
        path = ROOT / "results" / relative
        if not path.is_file():
            fail(errors, f"missing public result: results/{relative}")
            continue
        frame = pd.read_csv(path)
        if len(frame) != expected_rows:
            fail(errors, f"results/{relative} expected {expected_rows} rows, got {len(frame)}")
        missing = required - set(frame.columns)
        if missing:
            fail(errors, f"results/{relative} missing columns: {sorted(missing)}")
        leaked = forbidden_columns & set(frame.columns)
        if leaked:
            fail(errors, f"results/{relative} contains prohibited columns: {sorted(leaked)}")
        rendered = frame.to_csv(index=False)
        if ABSOLUTE_HOME.search(rendered):
            fail(errors, f"absolute local path in results/{relative}")
    openml = pd.read_csv(ROOT / "results/openml_cc18_30/public_per_task.csv")
    private_models = openml.loc[openml.system.astype(str).str.startswith("visorengine"), "selected_model"]
    if not private_models.eq("redacted").all():
        fail(errors, "VisorEngine selected models are not fully redacted")
    for relative in ("dabstep/public_per_task.csv", "infiagent_ml20/public_per_task.csv"):
        frame = pd.read_csv(ROOT / "results" / relative)
        private_models = frame.loc[frame.model_key.eq("visorengine"), "actual_model"]
        if not private_models.eq("redacted").all():
            fail(errors, f"VisorEngine internal model identifiers are not redacted in {relative}")

    # Human-readable headline claims must move with regenerated CSV snapshots. Otherwise a
    # valid newer result could be published beside stale README/VALIDITY numbers.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    validity = (ROOT / "VALIDITY.md").read_text(encoding="utf-8")
    infi = pd.read_csv(ROOT / "results/infiagent_ml20/public_per_task.csv")
    infi = infi[infi.model_key.eq("visorengine")]
    infi_passes = int(infi.accuracy_score.eq(100).sum())
    infi_atoms_correct = int(infi.correct_answer_count.sum())
    infi_atoms = int(infi.answer_count.sum())
    expected_infi_readme = (
        f"{infi_passes}/{len(infi)} questions and "
        f"{infi_atoms_correct}/{infi_atoms} released answer atoms"
    )
    expected_infi_validity = (
        f"{infi_passes}/{len(infi)} exact question passes; "
        f"{infi_atoms_correct}/{infi_atoms} released answer atoms correct"
    )
    if expected_infi_readme not in readme:
        fail(errors, "README InfiAgent headline is stale; rebuild public snapshots")
    if expected_infi_validity not in validity:
        fail(errors, "VALIDITY InfiAgent headline is stale; rebuild public snapshots")

    openml_summary = pd.read_csv(ROOT / "results/openml_cc18_30/public_summary.csv")
    visor_openml = openml_summary[
        openml_summary.system.astype(str).str.startswith("visorengine")
    ]
    if len(visor_openml) == 1:
        row = visor_openml.iloc[0]
        expected_openml = (
            f"{int(row.unique_win)} unique wins, mean rank {float(row.mean_rank):.2f}"
        )
        if expected_openml not in readme:
            fail(errors, "README OpenML headline is stale; rebuild public snapshots")


def verify_checksums(errors: list[str]) -> None:
    manifest_path = ROOT / "SHA256SUMS"
    if not manifest_path.is_file():
        fail(errors, "SHA256SUMS is missing; run scripts/generate_checksums.py")
        return
    for line_number, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            expected, relative = line.split("  ", 1)
        except ValueError:
            fail(errors, f"invalid SHA256SUMS line {line_number}")
            continue
        path = ROOT / relative
        if not path.is_file() or not path.resolve().is_relative_to(ROOT.resolve()):
            fail(errors, f"checksum target is missing or unsafe: {relative}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            fail(errors, f"checksum mismatch: {relative}")


def main() -> None:
    errors: list[str] = []
    scan_tree(errors)
    verify_dabstep(errors)
    verify_infiagent(errors)
    verify_openml(errors)
    verify_public_results(errors)
    verify_checksums(errors)
    required_docs = {"README.md", "VALIDITY.md", "SECURITY.md", "THIRD_PARTY_NOTICES.md"}
    missing_docs = [name for name in required_docs if not (ROOT / name).is_file()]
    if missing_docs:
        fail(errors, "missing publication documents: " + ", ".join(sorted(missing_docs)))
    if errors:
        print("PUBLIC RELEASE VERIFICATION FAILED")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("PUBLIC RELEASE VERIFICATION PASSED")
    print("No prohibited engine files, raw responses, local paths or credential patterns found.")


if __name__ == "__main__":
    main()
