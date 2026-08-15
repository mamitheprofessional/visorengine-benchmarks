#!/usr/bin/env python3
"""Prepare the pinned ML20 subset from a separately obtained InfiAgent-DABench copy.

The upstream data is CC BY-NC 4.0, so this release does not redistribute it. Obtain the
dataset from the official project, review that license for your use, then point this tool
at the directory containing da-dev-questions.jsonl, da-dev-labels.jsonl and
da-dev-tables/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PACKAGE_ROOT / "infiagent_ml20" / "selection_manifest.json"
OUTPUT_DIR = PACKAGE_ROOT / "infiagent_ml20" / "data"
EXPECTED_SOURCE_HASHES = {
    "da-dev-questions.jsonl": "49ae783b20ecb60449ce1443c524e89f8ca8353a04e05e4d14a055b7a6f06126",
    "da-dev-labels.jsonl": "83b8fb8133c1794fcb6b42435e9cce124d22f68b71e2eedb37c973e40b5a18c2",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to the official InfiAgent DAEval data directory",
    )
    parser.add_argument(
        "--accept-noncommercial-license",
        action="store_true",
        help="Confirm that you reviewed and accept the upstream CC BY-NC 4.0 data license",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify the source, hashes and 20-scenario selection without copying data",
    )
    args = parser.parse_args()
    if not args.accept_noncommercial_license:
        raise SystemExit("Refusing to copy data without --accept-noncommercial-license")

    source = args.source.resolve()
    for filename, expected in EXPECTED_SOURCE_HASHES.items():
        path = source / filename
        if not path.is_file():
            raise SystemExit(f"Missing upstream file: {path}")
        actual = sha256(path)
        if actual != expected:
            raise SystemExit(
                f"Pinned upstream hash mismatch for {filename}: expected {expected}, got {actual}"
            )

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    selected_ids = set(map(str, manifest["scenario_ids"]))
    questions = [row for row in read_jsonl(source / "da-dev-questions.jsonl") if str(row["id"]) in selected_ids]
    labels = [row for row in read_jsonl(source / "da-dev-labels.jsonl") if str(row["id"]) in selected_ids]
    if len(questions) != 20 or len(labels) != 20:
        raise SystemExit(f"Expected 20 questions and labels, got {len(questions)} and {len(labels)}")

    missing_tables = [
        filename
        for filename in manifest["source_csv_files"]
        if not (source / "da-dev-tables" / filename).is_file()
    ]
    if missing_tables:
        raise SystemExit("Missing selected CSVs: " + ", ".join(missing_tables))
    if args.dry_run:
        print("Verified pinned upstream hashes, 20 questions, 20 labels and 20 CSV files")
        return

    write_jsonl(OUTPUT_DIR / "da-dev-questions.jsonl", questions)
    write_jsonl(OUTPUT_DIR / "da-dev-labels.jsonl", labels)
    tables_out = OUTPUT_DIR / "da-dev-tables"
    tables_out.mkdir(parents=True, exist_ok=True)
    for filename in manifest["source_csv_files"]:
        source_file = source / "da-dev-tables" / filename
        shutil.copy2(source_file, tables_out / filename)
    print(f"Prepared 20 licensed scenarios under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
