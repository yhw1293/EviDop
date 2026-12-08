"""Recompute selected EviDop summaries from the Supporting Information tables."""

import csv
import statistics
from collections import Counter, defaultdict
from decimal import Decimal

from .formulation import decimal
from .ranking import fuse, unit_score


def read_rows(directory, name, rows_expected, id_field=None):
    with (directory / name).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"{name}: duplicate column names")
        rows = list(reader)
    if len(rows) != rows_expected:
        raise ValueError(f"{name}: expected {rows_expected} rows, found {len(rows)}")
    for index, row in enumerate(rows, start=1):
        if None in row or None in row.values():
            raise ValueError(f"{name}: wrong number of fields in data row {index}")
    if id_field is not None:
        identifiers = [row[id_field].strip() for row in rows]
        if not all(identifiers):
            raise ValueError(f"{name}: empty ID in {id_field}")
        if len(set(identifiers)) != len(rows):
            raise ValueError(f"{name}: duplicate IDs in {id_field}")
    return rows


def flag(value):
    value = value.strip().lower()
    if value in ("1", "true", "yes", "是"):
        return True
    if value in ("0", "false", "no", "否"):
        return False
    raise ValueError(f"Unrecognized yes/no value: {value!r}")


def nlma30(directory):
    rows = read_rows(directory, "NLMA30_task_scores.csv", 30, "task_id")
    base_col, tuned_col = (
        ("base_score", "finetuned_score") if "base_score" in rows[0] else ("base", "tuned")
    )
    base = [unit_score(row[base_col], f"{row['task_id']} {base_col}") for row in rows]
    tuned = [unit_score(row[tuned_col], f"{row['task_id']} {tuned_col}") for row in rows]
    differences = [after - before for before, after in zip(base, tuned)]
    return {
        "tasks": len(rows),
        "base_mean": round(float(statistics.mean(base)), 6),
        "fine_tuned_mean": round(float(statistics.mean(tuned)), 6),
        "mean_paired_difference": round(float(statistics.mean(differences)), 6),
    }


def qa71(directory):
    rows = read_rows(directory, "QA71_item_results.csv", 71, "question_id")
    models = ("finetuned_qwen3_32b", "base_qwen3_32b", "qwen_plus", "deepseek_v3_2")
    references = []
    for row in rows:
        choice = row["reference_choice"].strip().upper()
        if len(choice) != 1 or not "A" <= choice <= "Z":
            raise ValueError(f"Invalid reference choice for {row['question_id']}")
        references.append(choice)
    result = {}
    for model in models:
        hits = [
            row[f"{model}_choice"].strip().upper() == reference
            for row, reference in zip(rows, references)
        ]
        if hits != [flag(row[f"{model}_correct"]) for row in rows]:
            raise ValueError(f"QA71 recorded flags disagree with choices: {model}")
        result[model] = {"correct": sum(hits), "percent": round(100 * sum(hits) / len(rows), 1)}
    return {"questions": len(rows), "results": result}


def ranking72(directory):
    rows = read_rows(directory, "Ranking72_paired_scores.csv", 72, "pair_id")
    prefixes = ("scorer", "no_nlma_mean_fused", "with_nlma_mean_fused")
    decisions = {prefix: [] for prefix in prefixes}
    for row in rows:
        a, b = row["a_id"], row["b_id"]
        if row["gold"] not in (a, b):
            raise ValueError(f"Invalid reference direction in {row['pair_id']}")
        numerical = {a: row["scorer_a"], b: row["scorer_b"]}
        results = [
            fuse({
                "a": a,
                "b": b,
                "numerical": numerical,
                "language_ab": {a: row[f"{mode}_ab_a"], b: row[f"{mode}_ab_b"]},
                "language_ba": {a: row[f"{mode}_ba_a"], b: row[f"{mode}_ba_b"]},
            })
            for mode in ("no_nlma", "with_nlma")
        ]
        predictions = [
            results[0]["numerical_preference"], results[0]["fused_preference"],
            results[1]["fused_preference"],
        ]
        for prefix, predicted in zip(prefixes, predictions):
            correct = predicted == row["gold"]
            if correct != flag(row[f"{prefix}_correct"]):
                raise ValueError(f"Stored {prefix} flag disagrees in {row['pair_id']}")
            decisions[prefix].append(correct)
    baseline, without, with_report = (decisions[prefix] for prefix in prefixes)
    return {
        "pairs": len(rows),
        "numerical_only_correct": sum(baseline),
        "fused_without_nlma_correct": sum(without),
        "fused_with_nlma_correct": sum(with_report),
        "numerical_to_with_nlma_corrected": sum(not a and b for a, b in zip(baseline, with_report)),
        "numerical_to_with_nlma_reversed": sum(a and not b for a, b in zip(baseline, with_report)),
        "scorers_labelled_in_input": sorted({row["language_scorer"] for row in rows}),
        "generators_labelled_in_input": sorted({row["fixed_nlma_generator"] for row in rows}),
    }


def jacs30(directory):
    rows = read_rows(directory, "JACS_display180_outputs.csv", 180)
    names = (
        ("start_id", "sample", "valid", "start_distance", "distance", "exact")
        if "start_id" in rows[0]
        else ("起点", "次序", "合规", "起点 d", "输出 d", "精确")
    )
    start_col, trial_col, valid_col, before_col, after_col, exact_col = names
    attempts = defaultdict(dict)
    start_distances = {}
    threshold = Decimal("0.015")
    for row in rows:
        start, trial = row[start_col].strip(), int(row[trial_col])
        if not start:
            raise ValueError("JACS start ID must be nonempty")
        if trial in attempts[start]:
            raise ValueError(f"Duplicate attempt {trial} for {start}")
        valid = flag(row[valid_col])
        before = decimal(row[before_col], before_col)
        after = decimal(row[after_col], after_col) if valid else None
        if before < 0 or (after is not None and after < 0):
            raise ValueError(f"Distances must be nonnegative for {start}, attempt {trial}")
        if start_distances.setdefault(start, before) != before:
            raise ValueError(f"Inconsistent starting distances for {start}")
        exact = flag(row[exact_col])
        if exact != (after == 0):
            raise ValueError(f"Exact-match flag conflicts with the recorded distance for {start}, attempt {trial}")
        attempts[start][trial] = (after, exact)
    if len(attempts) != 30 or any(set(group) != set(range(1, 7)) for group in attempts.values()):
        raise ValueError("JACS replay requires 30 distinct starts with attempts 1–6")

    first_counts = Counter()
    for start, group in attempts.items():
        after, _ = group[1]
        first_counts[
            "invalid" if after is None else "closer" if after < start_distances[start] else "not_closer"
        ] += 1
    return {
        "starts": len(attempts),
        "outputs": len(rows),
        "valid_outputs": sum(after is not None for group in attempts.values() for after, _ in group.values()),
        "first_attempts": {key: first_counts[key] for key in ("closer", "not_closer", "invalid")},
        "exact_matches": [
            {"start_id": start, "attempt": trial}
            for start, group in attempts.items()
            for trial, (_, exact) in group.items() if exact
        ],
        "starts_crossing_d_0p015": sum(
            start_distances[start] >= threshold
            and any(after is not None and after < threshold for after, _ in group.values())
            for start, group in attempts.items()
        ),
    }


CHECKS = {"nlma30": nlma30, "qa71": qa71, "ranking72": ranking72, "jacs30": jacs30}


def replay(directory, section=None):
    chosen = [section] if section else CHECKS
    return {name: CHECKS[name](directory) for name in chosen}
