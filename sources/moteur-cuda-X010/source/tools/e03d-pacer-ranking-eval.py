#!/usr/bin/env python3
"""Exact row-level holdout evaluator for PACER pre-Euler ranking features."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


TRAIN_END = 320
VALIDATION_END = 416
HOLDOUT_END = 512


def row_metrics(frame: pd.DataFrame, scores: np.ndarray) -> dict[str, float]:
    tests: list[int] = []
    positives_at_8 = 0
    positives_at_16 = 0
    empty_rows = 0
    for _, row in frame.assign(_score=scores).groupby("row", sort=True):
        ordered = row.sort_values(["_score", "rank"], ascending=[False, True])
        labels = ordered["positive"].to_numpy(dtype=np.uint8)
        hits = np.flatnonzero(labels)
        if hits.size:
            tested = int(hits[0]) + 1
            positives_at_8 += int(tested <= 8)
            positives_at_16 += int(tested <= 16)
        else:
            tested = len(ordered)
            empty_rows += 1
        tests.append(tested)
    values = np.asarray(tests, dtype=np.float64)
    return {
        "rows": int(values.size),
        "empty_rows": int(empty_rows),
        "mean_tests": float(values.mean()),
        "median_tests": float(np.median(values)),
        "p90_tests": float(np.quantile(values, 0.90, method="higher")),
        "max_tests": int(values.max()),
        "hit_at_8": float(positives_at_8 / values.size),
        "hit_at_16": float(positives_at_16 / values.size),
    }


def add_pre_euler_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["rank_bin16"] = result["rank"] // 16
    result["offset_bin128"] = result["offset"] // 128
    result["near8_bin2"] = result["near8"] // 2
    result["near32_bin4"] = result["near32"] // 4
    result["near128_bin8"] = result["near128"] // 8
    result["left_density_bin"] = (
        (result["near32"] * 16) // result["row_survivors"].clip(lower=1)
    )
    return result


def target_encoding_score(
    train: pd.DataFrame,
    target: pd.DataFrame,
    columns: list[str],
    smoothing: float,
) -> np.ndarray:
    global_rate = float(train["positive"].mean())
    global_logit = math.log(global_rate / (1.0 - global_rate))
    score = np.zeros(len(target), dtype=np.float64)
    for column in columns:
        stats = train.groupby(column)["positive"].agg(["sum", "count"])
        probability = (
            stats["sum"] + smoothing * global_rate
        ) / (stats["count"] + smoothing)
        encoded = np.log(probability / (1.0 - probability)) - global_logit
        score += target[column].map(encoded).fillna(0.0).to_numpy()
    return score


def evaluate_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    holdout: pd.DataFrame,
    columns: list[str],
    smoothing: float,
) -> tuple[dict[str, float], dict[str, float]]:
    validation_score = target_encoding_score(
        train, validation, columns, smoothing
    )
    holdout_score = target_encoding_score(
        pd.concat([train, validation], ignore_index=True),
        holdout,
        columns,
        smoothing,
    )
    return (
        row_metrics(validation, validation_score),
        row_metrics(holdout, holdout_score),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    frame = add_pre_euler_features(pd.read_csv(args.csv))
    expected_rows = set(range(HOLDOUT_END))
    actual_rows = set(int(value) for value in frame["row"].unique())
    if actual_rows != expected_rows:
        raise RuntimeError("ranking corpus must contain exactly rows 0..511")
    if frame.duplicated(["row", "rank"]).any():
        raise RuntimeError("duplicate row/rank in ranking corpus")
    if not frame["positive"].isin([0, 1]).all():
        raise RuntimeError("invalid positive label")

    train = frame[frame["row"] < TRAIN_END].copy()
    validation = frame[
        (frame["row"] >= TRAIN_END) & (frame["row"] < VALIDATION_END)
    ].copy()
    holdout = frame[
        (frame["row"] >= VALIDATION_END) & (frame["row"] < HOLDOUT_END)
    ].copy()

    families = {
        "residue": [
            "candidate_mod8",
            "candidate_mod16",
            "candidate_mod64",
            "candidate_mod383",
            "candidate_mod389",
            "candidate_mod397",
        ],
        "local": [
            "rank_bin16",
            "offset_bin128",
            "near8_bin2",
            "near32_bin4",
            "near128_bin8",
            "left_density_bin",
        ],
        "all": [
            "candidate_mod8",
            "candidate_mod16",
            "candidate_mod64",
            "candidate_mod383",
            "candidate_mod389",
            "candidate_mod397",
            "rank_bin16",
            "offset_bin128",
            "near8_bin2",
            "near32_bin4",
            "near128_bin8",
            "left_density_bin",
        ],
    }
    candidates: list[dict[str, object]] = []
    for family, columns in families.items():
        for smoothing in (10.0, 50.0, 200.0, 1000.0):
            validation_metrics, _ = evaluate_model(
                train, validation, holdout, columns, smoothing
            )
            candidates.append(
                {
                    "family": family,
                    "columns": columns,
                    "smoothing": smoothing,
                    "validation": validation_metrics,
                }
            )
    chosen = min(
        candidates,
        key=lambda item: (
            float(item["validation"]["mean_tests"]),
            -float(item["validation"]["hit_at_8"]),
            str(item["family"]),
            float(item["smoothing"]),
        ),
    )
    validation_metrics, holdout_metrics = evaluate_model(
        train,
        validation,
        holdout,
        list(chosen["columns"]),
        float(chosen["smoothing"]),
    )

    result = {
        "contract": {
            "train_rows": [0, TRAIN_END - 1],
            "validation_rows": [TRAIN_END, VALIDATION_END - 1],
            "holdout_rows": [VALIDATION_END, HOLDOUT_END - 1],
            "holdout_used_for_selection": False,
            "empty_rows_included": True,
            "tie_break": "rank_ascending",
        },
        "corpus": {
            "records": int(len(frame)),
            "positive_records": int(frame["positive"].sum()),
            "rows": int(frame["row"].nunique()),
        },
        "current_order": {
            "validation": row_metrics(
                validation, -validation["rank"].to_numpy(dtype=np.float64)
            ),
            "holdout": row_metrics(
                holdout, -holdout["rank"].to_numpy(dtype=np.float64)
            ),
        },
        "reverse_order": {
            "validation": row_metrics(
                validation, validation["rank"].to_numpy(dtype=np.float64)
            ),
            "holdout": row_metrics(
                holdout, holdout["rank"].to_numpy(dtype=np.float64)
            ),
        },
        "chosen_model": {
            "family": chosen["family"],
            "columns": chosen["columns"],
            "smoothing": chosen["smoothing"],
            "validation": validation_metrics,
            "holdout": holdout_metrics,
        },
        "promotion_threshold": {
            "holdout_mean_tests_at_most": 8.0,
            "passed": holdout_metrics["mean_tests"] <= 8.0,
        },
        "validation_candidates": candidates,
    }
    output = json.dumps(result, indent=2, sort_keys=True)
    print(output)
    if args.json:
        args.json.write_text(output + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
