"""Listening-study numbers for the paper, from the anonymised exports.

Runs the preregistered analysis (analyze_results.py: exclusion on both trap
types) and the sensitivity analysis that drops the degraded-clip trap, whose
"natural vs telephone-band" contrast conflicts with the naturalness
instruction to ignore recording quality. Same models: per system and axis,
score ~ 1 with crossed random intercepts for listener and pair, Holm over the
four tests; and score ~ system on the speaker-match axis.

Usage (from the repository root):
    python listening_study/paper_analysis.py > results/listening/analysis.txt
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore")


def fit(data: pd.DataFrame, formula: str):
    data = data.assign(group=1)
    return smf.mixedlm(formula, data, groups="group",
                       vc_formula={"listener": "0 + C(listener)", "pair": "0 + C(item)"}).fit(reml=True)


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def report(label: str, listeners: list[str], ratings: pd.DataFrame, pairs: dict) -> None:
    data = ratings[ratings.listener.isin(listeners) & (ratings.kind == "pair")].copy()
    # Positive = prompt-free (x-vector only) version preferred.
    data["score"] = np.where(data.b == "xvec", data.score, -data.score)
    data["system"] = data["item"].map(lambda item: pairs[item]["system"])
    data["arm"] = data["item"].map(lambda item: pairs[item]["arm"])
    print(f"== {label}: {len(listeners)} listeners, {len(data)} ratings")
    rows = []
    for (axis, system), subset in data.groupby(["axis", "system"]):
        model = fit(subset, "score ~ 1")
        low, high = model.conf_int().loc["Intercept"]
        rows.append([axis, system, model.params["Intercept"], low, high, model.pvalues["Intercept"]])
    for row, p_holm in zip(rows, holm([row[5] for row in rows])):
        print(f"{row[0]:11s} {row[1]:10s} {row[2]:+.2f} [{row[3]:+.2f}, {row[4]:+.2f}]  p={row[5]:.2g}  Holm p={p_holm:.2g}")
    model = fit(data[data.axis == "similarity"], "score ~ C(system)")
    term = [name for name in model.params.index if name.startswith("C(system)")][0]
    low, high = model.conf_int().loc[term]
    print(f"speaker match, Qwen3-TTS minus CosyVoice 3: {model.params[term]:+.2f} [{low:+.2f}, {high:+.2f}]  p={model.pvalues[term]:.2g}")
    print("cell means (system x test set):")
    print(data.groupby(["axis", "system", "arm"]).score.agg(["mean", "count"]).round(2).to_string())
    print()


def main() -> int:
    pairs = json.loads((ROOT / "listening_study/configs/study.json").read_text())["pairs"]
    participants = pd.read_csv(ROOT / "results/listening/participants.csv")
    ratings = pd.read_csv(ROOT / "results/listening/ratings.csv")
    done = participants[~participants.screened_out]
    print(f"sessions {len(participants)}; screened out {participants.screened_out.sum()} "
          f"({participants.screen_reason.value_counts().to_dict()}); completed {len(done)}, "
          f"median {done.duration_min.median():.1f} min (range {done.duration_min.min():.1f} to {done.duration_min.max():.1f})\n")
    for label, failures in (("preregistered exclusions (both traps)", done.degraded_trap_failures + done.identical_trap_failures),
                            ("sensitivity (identical-clip trap only)", done.identical_trap_failures)):
        kept = done[failures <= 1]
        kept = kept[kept.duration_min >= kept.duration_min.median() / 3]
        report(label, kept.listener.tolist(), ratings, pairs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
