"""Export the main study's results with Prolific IDs replaced by listener codes.

Writes results/listening/participants.csv (one row per session, including
screen-outs) and results/listening/ratings.csv (one row per trial). Pilot
sessions and test rows are excluded by test ID.

Usage (from the repository root):
    python listening_study/export_anonymised.py --raw results_raw.csv
"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def trap_failures(responses: list[dict]) -> tuple[int, int]:
    degraded = identical = 0
    for response in responses:
        if response["kind"] == "trap_degraded":
            towards_natural = -response["score"] if response["a"] == "natural" else response["score"]
            degraded += towards_natural < 1
        elif response["kind"] == "trap_identical":
            identical += abs(response["score"]) >= 2
    return degraded, identical


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", required=True, type=Path, help="Raw sheet CSV (column json)")
    parser.add_argument("--config", type=Path, default=ROOT / "listening_study/configs/study.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/listening")
    args = parser.parse_args()
    test_id = json.loads(args.config.read_text())["testId"]
    sessions = [json.loads(row["json"]) for row in csv.DictReader(args.raw.open())]
    sessions = sorted((item for item in sessions if item.get("testId") == test_id), key=lambda item: item["submittedAt"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "participants.csv").open("w", newline="") as handle, \
         (args.output_dir / "ratings.csv").open("w", newline="") as ratings_handle:
        participants = csv.writer(handle)
        participants.writerow(["listener", "list", "screened_out", "screen_reason", "headphone_correct", "device",
                               "duration_min", "degraded_trap_failures", "identical_trap_failures", "comment"])
        ratings = csv.writer(ratings_handle)
        ratings.writerow(["listener", "list", "axis", "kind", "item", "a", "b", "score", "response_ms"])
        for index, item in enumerate(sessions, start=1):
            code = f"P{index:02d}"
            screening = item.get("screening", {})
            if not item["screenedOut"]:
                reason = ""
            elif screening.get("hearing") == "yes":
                reason = "hearing"
            elif screening.get("device") == "speakers":
                reason = "loudspeakers"
            else:
                reason = "headphone_check"
            degraded, identical = trap_failures(item["responses"])
            correct = sum(answer["correct"] for answer in item.get("headphone", {}).get("answers", []))
            participants.writerow([code, item["list"], item["screenedOut"], reason, correct, screening.get("device", ""),
                                   round(item["durationMs"] / 60000, 2), degraded, identical, item.get("comments", "").strip()])
            for response in item["responses"]:
                ratings.writerow([code, item["list"], response["axis"], response["kind"],
                                  response.get("pairId") or response.get("trapId"), response["a"], response["b"],
                                  response["score"], response["responseMs"]])
    print(f"{len(sessions)} sessions written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
