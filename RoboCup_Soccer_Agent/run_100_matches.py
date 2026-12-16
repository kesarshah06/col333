#!/usr/bin/env python3
"""Run MyTeam vs FULL 100 times and save scores to CSV and logs."""

import csv
import re
import subprocess
import sys
import time
from pathlib import Path

MATCHES = 15
COMMAND = ["python3", "a3.py", "match", "MyTeam", "FULL", "--right", "full"]
OUTPUT_CSV = Path("match_results.csv")
OUTPUT_LOG = Path("match_results.log")
RESULT_RE = re.compile(
    r"result\s*:\s*(.*?)\s+(\d+)\s*-\s*(\d+)\s+(.*?)\s+\[(valid|invalid)\]",
    re.IGNORECASE,
)


def main():
    if not Path("a3.py").is_file():
        print("ERROR: a3.py was not found. Run this script from the py2d project root.")
        sys.exit(1)

    rows = []
    with OUTPUT_LOG.open("w", encoding="utf-8") as log_file:
        for i in range(1, MATCHES + 1):
            print(f"\n[{i}/{MATCHES}] Running match...", flush=True)
            try:
                completed = subprocess.run(
                    COMMAND, text=True, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, timeout=180, check=False
                )
                output = completed.stdout or ""
            except subprocess.TimeoutExpired as exc:
                output = exc.stdout or ""
                if isinstance(output, bytes):
                    output = output.decode("utf-8", errors="replace")
                output += "\nERROR: match timed out after 180 seconds.\n"

            log_file.write(f"\n{'=' * 20} MATCH {i} {'=' * 20}\n")
            log_file.write(output)
            log_file.flush()

            match = RESULT_RE.search(output)
            if not match:
                rows.append({
                    "match": i, "myteam_score": "", "full_score": "",
                    "result": "score not found", "status": "error"
                })
                print("  Could not parse score; see match_results.log.")
                continue

            left_name, left_goals, right_goals, right_name, status = match.groups()
            left_goals, right_goals = int(left_goals), int(right_goals)

            # With the specified command, MyTeam is on the left and FULL on the right.
            if left_name.strip() == "FULL" and right_name.strip() == "MyTeam":
                my_goals, full_goals = right_goals, left_goals
            else:
                my_goals, full_goals = left_goals, right_goals

            if status.lower() != "valid":
                outcome = "invalid"
            elif my_goals > full_goals:
                outcome = "win"
            elif my_goals < full_goals:
                outcome = "loss"
            else:
                outcome = "draw"

            rows.append({
                "match": i, "myteam_score": my_goals, "full_score": full_goals,
                "result": outcome, "status": status.lower()
            })
            print(f"  MyTeam {my_goals} - {full_goals} FULL ({outcome}, {status})", flush=True)

            if i < MATCHES:
                time.sleep(1)

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as csv_file:
        fields = ["match", "myteam_score", "full_score", "result", "status"]
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    valid = [r for r in rows if r["status"] == "valid"]
    wins = sum(r["result"] == "win" for r in valid)
    draws = sum(r["result"] == "draw" for r in valid)
    losses = sum(r["result"] == "loss" for r in valid)
    print("\n========== SUMMARY ==========")
    print(f"Matches requested: {MATCHES}")
    print(f"Valid matches: {len(valid)}")
    print(f"Wins / draws / losses: {wins} / {draws} / {losses}")
    if valid:
        print(f"Average MyTeam goals: {sum(int(r['myteam_score']) for r in valid) / len(valid):.2f}")
        print(f"Average FULL goals: {sum(int(r['full_score']) for r in valid) / len(valid):.2f}")
    print(f"Score table: {OUTPUT_CSV.resolve()}")
    print(f"Full logs: {OUTPUT_LOG.resolve()}")


if __name__ == "__main__":
    main()
