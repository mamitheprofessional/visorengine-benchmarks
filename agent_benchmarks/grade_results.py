"""
Automatic scoring of results/results.csv. The method depends on the track:

doc_reasoning: every scenario has an exact, independently computed numeric answer, so
comparing the numbers found in each response against the reference values gives an
objective accuracy score. Every number-looking substring in response_text is parsed
under both a US-style (comma=thousands, period=decimal) and an alternate
(period=thousands, comma=decimal) interpretation; for each reference value, the closest
candidate's relative error is used: score = max(0, 100 - relative_error_percent). A
scenario's score is the average across its reference values.

dabstep: public-dev answers plus a clearly separated local extension (see
``../dabstep/reference_answers.py``)
that are NOT all plain numbers - some are country codes, multiple-choice letters, comma-
separated ID lists, or "Not Applicable". Scored with score_dabstep_answer(), our own
implementation inspired by (but not a byte-for-byte reimplementation of) the DABstep
paper's "Hybrid Scoring Algorithm" (arXiv:2506.23719, Appendix A.2, Algorithm 1): numeric
answers compared with a rounding/relative tolerance, comma-separated lists compared as
unordered sets, everything else compared as a cleaned exact match, a True/Yes-False/No
equivalence, or a high-similarity fuzzy match. Unlike doc_reasoning this is a binary
correct/incorrect (100 or 0), matching the paper's own protocol - there is no partial
credit.

infiagent_dabench: the ICML 2024 DAEval closed-form protocol. ``@name[value]`` tags are
parsed from each response and compared with the official public labels by exact string
match or 1e-6 numeric tolerance. The output also reports the paper's question-level,
sub-question-level, proportional, concept, and difficulty metrics.

Usage
-----
python grade_results.py doc_reasoning
python grade_results.py dabstep

Output: <track>/results/accuracy_scores.csv - read directly by plot_results.py.
"""

import re
import sys
import difflib
import json
from pathlib import Path

import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

import common

_NUMBER_PATTERN = re.compile(r"(?<![a-zA-Z0-9])-?\d[\d.,]*\d(?![a-zA-Z0-9])|(?<![a-zA-Z0-9])-?\d(?![a-zA-Z0-9])")


def extract_candidate_numbers(text: str) -> list:
    candidates = []
    for match in _NUMBER_PATTERN.finditer(text or ""):
        raw = match.group()
        try:
            candidates.append(float(raw.replace(".", "").replace(",", ".")))  # EU-style
        except ValueError:
            pass
        try:
            candidates.append(float(raw.replace(",", "")))  # US-style
        except ValueError:
            pass
    return candidates


def score_value(expected: float, candidates: list) -> float:
    if not candidates:
        return 0.0
    if expected == 0:
        best_abs_err = min(abs(c) for c in candidates)
        return 100.0 if best_abs_err < 0.5 else 0.0
    best_rel_err = min(abs(c - expected) / abs(expected) for c in candidates)
    return max(0.0, 100.0 - best_rel_err * 100.0)


def grade_detailed(scenario_id: str, response_text: str, reference_answers: dict):
    expected_list = reference_answers.get(scenario_id)
    if not expected_list:
        return None
    candidates = extract_candidate_numbers(response_text)
    sub_scores = [score_value(expected, candidates) for _, expected in expected_list]
    return round(sum(sub_scores) / len(sub_scores), 1)


_FINAL_ANSWER_PATTERN = re.compile(r"final answer:\s*(.+)", re.IGNORECASE)


def extract_final_answer(text: str) -> str:
    """dabstep responses are asked to end with 'FINAL ANSWER: <answer>' (see
    common.DABSTEP_FINAL_ANSWER_INSTRUCTION) - takes the LAST such line if present, so a
    marker echoed earlier while the model reasons doesn't get picked up instead. Falls back
    to the full response text if the model didn't include the marker."""
    matches = _FINAL_ANSWER_PATTERN.findall(text or "")
    return matches[-1].strip() if matches else (text or "").strip()


def _dabstep_is_numeric(s: str) -> bool:
    try:
        float(s.replace(",", "").replace("$", "").replace("€", "").replace("%", "").strip())
        return True
    except ValueError:
        return False


def _dabstep_to_float(s: str) -> float:
    return float(s.replace(",", "").replace("$", "").replace("€", "").replace("%", "").strip())


def _dabstep_is_list(s: str) -> bool:
    return "," in s and not _dabstep_is_numeric(s)


def _decimal_places(s: str) -> int:
    return len(s.split(".")[-1]) if "." in s else 0


_TRUTHY_TOKENS = {"true", "yes"}
_FALSY_TOKENS = {"false", "no"}


def score_dabstep_answer(predicted: str, expected: str) -> bool:
    """Local approximation of the DABstep paper's hybrid scorer (Algorithm 1): numeric ->
    tolerance-based comparison, comma-separated list -> unordered element-wise match,
    otherwise -> cleaned exact match or a high-similarity (>0.95) fuzzy match. Returns a
    plain True/False, matching the paper's own binary-correct protocol (no partial credit)."""
    pred = (predicted or "").strip().lower()
    exp = (expected or "").strip().lower()
    if not pred:
        return False

    if _dabstep_is_numeric(pred) and _dabstep_is_numeric(exp):
        try:
            pred_n, exp_n = _dabstep_to_float(pred), _dabstep_to_float(exp)
        except ValueError:
            return False
        # The expected value is often already rounded to N decimals (per that question's own
        # format guideline) while a model may legitimately return the same number unrounded
        # (e.g. 0.41483... vs an expected 0.41) - a formatting difference, not a wrong answer.
        # Tolerance is the largest of: a small absolute floor, 1% relative error, or half a
        # unit in the expected value's own last decimal place (so rounding to fewer digits
        # than asked still counts as correct).
        rounding_tolerance = 0.5 * (10 ** -_decimal_places(exp))
        tolerance = max(1e-4, abs(exp_n) * 0.01, rounding_tolerance)
        return abs(pred_n - exp_n) <= tolerance

    if _dabstep_is_list(pred) and _dabstep_is_list(exp):
        pred_items = sorted(x.strip() for x in pred.split(",") if x.strip())
        exp_items = sorted(x.strip() for x in exp.split(",") if x.strip())
        return pred_items == exp_items

    if _dabstep_is_list(pred) and not _dabstep_is_list(exp):
        # A single-value expected answer padded with extra supporting values in the
        # prediction (e.g. "NL, 29622" when the real answer is just the country "NL", with
        # a transaction count tagging along) - correct if the expected value matches ANY one
        # of the comma-separated segments, not just the whole joined string.
        exp_clean = re.sub(r"[^\w\s:.]", "", exp).strip()
        pred_segments = [re.sub(r"[^\w\s:.]", "", seg).strip() for seg in pred.split(",")]
        if exp_clean in pred_segments:
            return True

    pred_clean = re.sub(r"[^\w\s:.]", "", pred).strip()
    exp_clean = re.sub(r"[^\w\s:.]", "", exp).strip()
    if pred_clean == exp_clean:
        return True
    # "True"/"Yes" and "False"/"No" are equivalent affirmatives/negatives across boolean-style
    # questions - a common, general convention worth normalizing (unlike guessing at
    # domain-specific phrasing like "not normally distributed", which stays a plain mismatch).
    if pred_clean in _TRUTHY_TOKENS and exp_clean in _TRUTHY_TOKENS:
        return True
    if pred_clean in _FALSY_TOKENS and exp_clean in _FALSY_TOKENS:
        return True
    return difflib.SequenceMatcher(None, pred_clean, exp_clean).ratio() > 0.95


def partial_dabstep_score(predicted: str, expected: str) -> float:
    """DABstep'in kendi protokolü ikili (100/0, kısmi puan yok) - ama bu, 'tamamen alakasız'
    ile 'neredeyse doğru, birkaç fazla/eksik öğe var' arasındaki farkı GÖRÜNMEZ kılıyor (ör.
    1681'de 10/10 doğru ID bulunup sadece 2 fazladan eklenmesi, tamamen rastgele bir cevapla
    AYNI 0 puanı alıyor). Bu fonksiyon, grafiklerde bu farkı görünür kılmak için EK bir
    (resmi olmayan) 0.0-1.0 arası kısmi skor üretir - accuracy_score sütununu DEĞİŞTİRMEZ,
    sadece yanına eklenir:
    - Liste cevapları: Jaccard benzerliği (|kesişim| / |birleşim|) - kısmi eşleşmeyi ödüllendirir.
    - Sayısal cevaplar: göreli hataya dayalı yumuşak skor (100 - %hata, 0'a kırpılmış).
    - Diğerleri: ikili (score_dabstep_answer ile aynı sonuç, 1.0 ya da 0.0)."""
    pred = (predicted or "").strip().lower()
    exp = (expected or "").strip().lower()
    if not pred:
        return 0.0

    if _dabstep_is_list(pred) and _dabstep_is_list(exp):
        exp_items = set(x.strip() for x in exp.split(",") if x.strip())
        pred_items = set(x.strip() for x in pred.split(",") if x.strip())
        union = exp_items | pred_items
        return len(exp_items & pred_items) / len(union) if union else 1.0

    if _dabstep_is_numeric(pred) and _dabstep_is_numeric(exp):
        try:
            pred_n, exp_n = _dabstep_to_float(pred), _dabstep_to_float(exp)
        except ValueError:
            return 0.0
        if exp_n == 0:
            return 1.0 if abs(pred_n) < 0.5 else 0.0
        rel_err = abs(pred_n - exp_n) / abs(exp_n)
        return max(0.0, 1.0 - rel_err)

    return 1.0 if score_dabstep_answer(predicted, expected) else 0.0


def grade_dabstep(scenario_id, response_text: str, reference_answers: dict):
    expected = reference_answers.get(str(scenario_id))
    if expected is None:
        return None, "", None
    predicted = extract_final_answer(response_text)
    correct = score_dabstep_answer(predicted, expected)
    partial = round(partial_dabstep_score(predicted, expected), 3)
    note = "" if correct else f"predicted: {predicted[:80]!r} | expected: {expected[:80]!r}"
    return (100.0 if correct else 0.0), note, partial


_INFIAGENT_TAG_PATTERN = re.compile(r"@(\w+)\[(.*?)\]")


def extract_infiagent_answers(response_text: str) -> dict:
    """Match the official evaluator: duplicate tags keep their last occurrence."""
    return dict(_INFIAGENT_TAG_PATTERN.findall(response_text or ""))


def _infiagent_equal(predicted, expected) -> bool:
    if predicted == expected:
        return True
    if predicted is None:
        return False
    try:
        return abs(float(predicted) - float(expected)) < 1e-6
    except (TypeError, ValueError):
        return False


def grade_infiagent(response_text: str, common_answers: list) -> tuple:
    """Return official all-or-nothing question score plus sub-answer diagnostics."""
    expected = {name: value for name, value in common_answers}
    predicted = extract_infiagent_answers(response_text)
    correctness = {
        name: _infiagent_equal(predicted.get(name), value)
        for name, value in expected.items()
    }
    correct_count = sum(correctness.values())
    all_correct = bool(correctness) and all(correctness.values())
    mismatches = [
        f"{name}: predicted={predicted.get(name)!r}, expected={expected_value!r}"
        for name, expected_value in expected.items()
        if not correctness[name]
    ]
    return (
        100.0 if all_correct else 0.0,
        correct_count,
        len(correctness),
        " | ".join(mismatches)[:500],
    )


def write_infiagent_summary(rows: list[dict], question_metadata: dict):
    """Write the paper-compatible aggregate metrics without an LLM judge."""
    frame = pd.DataFrame(rows)
    summary = {"models": {}}
    for model_key, model_rows in frame.groupby("model_key"):
        fractions = model_rows["correct_answer_count"] / model_rows["answer_count"].clip(lower=1)
        model_summary = {
            "questions_evaluated": int(len(model_rows)),
            "accuracy_by_question_abq": round(float((model_rows["accuracy_score"] > 0).mean()), 4),
            "proportional_score_by_question_psaq": round(float(fractions.mean()), 4),
            "unweighted_accuracy_by_subquestion_uasq": round(
                float(model_rows["correct_answer_count"].sum() / model_rows["answer_count"].sum()), 4
            ),
            "by_level": {},
            "by_concept": {},
        }
        for level, level_rows in model_rows.groupby("level"):
            model_summary["by_level"][str(level)] = round(
                float((level_rows["accuracy_score"] > 0).mean()), 4
            )
        concept_totals = {}
        for _, row in model_rows.iterrows():
            metadata = question_metadata.get(str(row["scenario_id"]), {})
            for concept in metadata.get("concepts", []):
                bucket = concept_totals.setdefault(concept, {"correct": 0, "total": 0})
                bucket["total"] += 1
                bucket["correct"] += int(row["accuracy_score"] > 0)
        model_summary["by_concept"] = {
            concept: round(values["correct"] / values["total"], 4)
            for concept, values in sorted(concept_totals.items())
        }
        summary["models"][model_key] = model_summary

    filename = (
        "daeval_verified_evaluation.json"
        if common.CURRENT_TRACK == "daeval_verified"
        else "infiagent_evaluation.json"
    )
    path = common.RESULTS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return path, summary


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in common.TRACKS:
        print(
            f"Usage: python grade_results.py <{'|'.join(common.TRACKS)}> "
            "[--results-tag NAME]"
        )
        return
    try:
        results_tag = None
        if "--results-tag" in sys.argv:
            index = sys.argv.index("--results-tag")
            if index + 1 >= len(sys.argv):
                raise ValueError("--results-tag requires a value")
            results_tag = sys.argv[index + 1]
        common.set_track(sys.argv[1], results_tag=results_tag)
    except ValueError as error:
        print(f"Error: {error}")
        return

    path = common.RESULTS_DIR / "results.csv"
    if not path.exists():
        print(f"No results found yet. Run: python run_benchmark.py {common.CURRENT_TRACK} <model>")
        return

    df = common.load_results_deduped(path)
    rows = []

    infiagent_metadata = {}
    if common.CURRENT_TRACK == "doc_reasoning":
        from doc_reasoning.reference_answers import REFERENCE_ANSWERS
        for _, r in df.iterrows():
            if not r["successful"]:
                rows.append({"model_key": r["model_key"], "scenario_id": r["scenario_id"],
                            "accuracy_score": 0.0, "note": "failed (no response)"})
                continue
            score = grade_detailed(r["scenario_id"], str(r["response_text"]), REFERENCE_ANSWERS)
            rows.append({"model_key": r["model_key"], "scenario_id": r["scenario_id"],
                        "accuracy_score": score, "note": ""})
    elif common.CURRENT_TRACK == "dabstep":
        from dabstep.reference_answers import REFERENCE_ANSWERS
        for _, r in df.iterrows():
            if not r["successful"]:
                rows.append({"model_key": r["model_key"], "scenario_id": r["scenario_id"],
                            "accuracy_score": 0.0, "partial_score": 0.0, "note": "failed (no response)"})
                continue
            score, note, partial = grade_dabstep(r["scenario_id"], str(r["response_text"]), REFERENCE_ANSWERS)
            rows.append({"model_key": r["model_key"], "scenario_id": r["scenario_id"],
                        "accuracy_score": score, "partial_score": partial, "note": note})
    else:
        _, labels_file, _ = common.get_daeval_assets()
        with open(labels_file, encoding="utf-8") as f:
            labels = {str(item["id"]): item["common_answers"] for item in map(json.loads, f)}
        infiagent_metadata = {scenario["id"]: scenario for scenario in common.load_scenarios()}
        for _, r in df.iterrows():
            scenario_id = str(r["scenario_id"])
            metadata = infiagent_metadata.get(scenario_id, {})
            common_answers = labels.get(scenario_id, [])
            if not r["successful"]:
                rows.append({
                    "model_key": r["model_key"], "scenario_id": scenario_id,
                    "accuracy_score": 0.0, "correct_answer_count": 0,
                    "answer_count": len({name for name, _ in common_answers}),
                    "level": metadata.get("level", ""), "note": "failed (no response)",
                })
                continue
            score, correct_count, answer_count, note = grade_infiagent(
                str(r["response_text"]), common_answers
            )
            rows.append({
                "model_key": r["model_key"], "scenario_id": scenario_id,
                "accuracy_score": score, "correct_answer_count": correct_count,
                "answer_count": answer_count, "level": metadata.get("level", ""),
                "note": note,
            })

    if not rows:
        print(f"No results found yet. Run: python run_benchmark.py {common.CURRENT_TRACK} <model>")
        return

    out = pd.DataFrame(rows).sort_values(["scenario_id", "model_key"])
    out_path = common.RESULTS_DIR / "accuracy_scores.csv"
    out.to_csv(out_path, index=False)
    print(f"Written: {out_path}\n")

    print(out.to_string(index=False))
    print()
    print("Average accuracy score by model:")
    print(out.groupby("model_key")["accuracy_score"].mean().round(1).to_string())
    if common.CURRENT_TRACK == "dabstep":
        print("\nNote: binary correct/incorrect scoring (100 or 0), no partial credit. "
              "This local scorer is not an official leaderboard score. Submit the public "
              "dev answers to DABstep's official evaluator for a leaderboard claim.")
        print("\nAverage PARTIAL score by model (resmi olmayan ek metrik - liste cevaplarında "
              "Jaccard benzerliği, sayısal cevaplarda göreli yakınlık - 'tamamen yanlış' ile "
              "'neredeyse doğru' arasındaki farkı gösterir, accuracy_score'u DEĞİŞTİRMEZ):")
        print((out.groupby("model_key")["partial_score"].mean() * 100).round(1).to_string())
    elif common.is_daeval_track():
        summary_path, summary = write_infiagent_summary(rows, infiagent_metadata)
        print(f"\nPaper-compatible aggregate metrics written: {summary_path}")
        for model_key, metrics in summary["models"].items():
            print(
                f"{model_key}: ABQ={metrics['accuracy_by_question_abq']:.2%}, "
                f"PSAQ={metrics['proportional_score_by_question_psaq']:.2%}, "
                f"UASQ={metrics['unweighted_accuracy_by_subquestion_uasq']:.2%}"
            )


if __name__ == "__main__":
    main()
