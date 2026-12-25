"""Paired bootstrap over query writers, conditional on a fixed enrollment gallery."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(reports):
    old, control, short = reports
    for other in (control, short):
        if old["manifest"] != other["manifest"] or {
            k: v["sha256"] for k, v in old["books"].items()
        } != {k: v["sha256"] for k, v in other["books"].items()}:
            raise ValueError("Snapshot mismatch")
    out = {"checkpoints": [r["weights"] for r in reports], "synthetic": {}, "books": {}}
    for name, baseline in control["synthetic"].items():
        target = short["synthetic"][name]
        delta = (
            (
                np.array(target["correct_by_writer"])
                - np.array(baseline["correct_by_writer"])
            )
            * 100
            / 8
        )
        rng = np.random.default_rng(42)
        draws = rng.choice(delta, (10000, len(delta))).mean(axis=1)
        out["synthetic"][name] = {
            "top1": [r["synthetic"][name]["top1"] for r in reports],
            "delta_pp": round(float(delta.mean()), 2),
            "ci95": np.round(np.percentile(draws, [2.5, 97.5]), 2).tolist(),
        }
    for key in control["books"]:
        books = [r["books"][key] for r in reports]
        out["books"][key] = {
            "auc": [(b["cross_page"] or {}).get("auc") for b in books],
            "pair_auc": [(b["hard_pair"] or {}).get("auc") for b in books],
            "short_correct": [b["short"].get("correct", 0) for b in books],
            "short_total": [b["short"]["enrolled"] for b in books],
            "routing_acc": [b["routing"]["hungarian_acc"] for b in books],
            "k_pred": [b["routing"]["k_pred"] for b in books],
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    reports = [
        json.loads((root / f"{group}.json").read_text())
        for group in ("deployed", "control", "short")
    ]
    summary = summarize(reports)
    (root / "comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary["synthetic"]["64"]))


if __name__ == "__main__":
    main()
