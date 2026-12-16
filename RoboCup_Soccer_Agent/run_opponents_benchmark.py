#!/usr/bin/env python3
"""
run_opponents_benchmark.py
Runs MyTeam (src/student/agent.py) against opponents/agent1.py through opponents/agent10.py.
Outputs match-by-match scores, planning time, and an aggregate benchmark report.
"""

import os
import sys
import subprocess
import re
import csv
import time
from pathlib import Path

HERE = Path(__file__).parent.resolve()
PYTHON_BIN = HERE / ".venv" / "bin" / "python3"
if not PYTHON_BIN.is_file():
    PYTHON_BIN = Path(sys.executable)

A3_SCRIPT = HERE / "a3.py"
RESULT_RE = re.compile(
    r"result\s*:\s*(.*?)\s+(\d+)\s*-\s*(\d+)\s+(.*?)\s+\[(valid|invalid)\]",
    re.IGNORECASE,
)
PLANNING_RE = re.compile(
    r"planning\s*:\s*(.*?)\s+(\d+)%\s+of\s+(\d+)ms",
    re.IGNORECASE,
)

AGENT_NAMES = {
    # Original 10 Opponents (agent1.py - agent10.py)
    1: ("Cyrus-AlphaBeta-ORE", "Opp1_Cyrus"),
    2: ("CMDragons-AngleSniper", "Opp2_CMD"),
    3: ("WrightEagle-DefNet", "Opp3_WE"),
    4: ("SBSP-DiamondMaster", "Opp4_SBSP"),
    5: ("Expectimax-Tactical", "Opp5_Expec"),
    6: ("Gliders-FastBreak", "Opp6_Glide"),
    7: ("CoverShadow-Interceptor", "Opp7_CS"),
    8: ("Voronoi-Territorial", "Opp8_Voro"),
    9: ("TikiTaka-Possession", "Opp9_Tiki"),
    10: ("Apex-Ensemble", "Opp10_Apex"),
    # New 10 SOTA Extra Opponents (agent11.py - agent20.py)
    11: ("Cyrus2D-ActionChain-IDDFS", "Opp11_CyrusSOTA"),
    12: ("MCTS-UCT-PlayoutEngine", "Opp12_MCTS"),
    13: ("WrightEagle-MAXQ-DefNet", "Opp13_MAXQ"),
    14: ("FCPortugal-SBSP-Delaunay", "Opp14_Delaunay"),
    15: ("Expectimax-StochasticPress", "Opp15_Expec3"),
    16: ("Gliders2D-VoronoiBlitz", "Opp16_Voronoi"),
    17: ("CoverShadow-NegamaxPVS", "Opp17_PVS"),
    18: ("PotentialField-HarmonicSwarm", "Opp18_APF"),
    19: ("Guardiola-JuegoDePosicion", "Opp19_JDP"),
    20: ("Apex-Grandmaster-Hybrid", "Opp20_Grandmaster"),
}

def run_single_match(agent_idx, timeout=120):
    agent_file = HERE / "opponents" / f"agent{agent_idx}.py"
    desc, opp_team_name = AGENT_NAMES[agent_idx]
    cmd = [
        str(PYTHON_BIN),
        str(A3_SCRIPT),
        "match",
        "MyTeam",
        opp_team_name,
        "--right",
        str(agent_file),
    ]

    total = len(AGENT_NAMES)
    print(f"\n[{agent_idx}/{total}] Playing MyTeam vs {desc} ({opp_team_name})...", flush=True)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(HERE),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        output = proc.stdout or ""
    except subprocess.TimeoutExpired as e:
        output = (e.stdout or "") + "\nERROR: Match timed out.\n"

    # Parse result
    m = RESULT_RE.search(output)
    if not m:
        print("  Could not parse match result.")
        return {
            "agent_id": agent_idx,
            "agent_name": desc,
            "my_score": 0,
            "opp_score": 0,
            "outcome": "error",
            "status": "error",
            "output": output,
        }

    left_name, left_goals, right_goals, right_name, status = m.groups()
    left_goals, right_goals = int(left_goals), int(right_goals)

    if left_name.strip() == "MyTeam":
        my_score, opp_score = left_goals, right_goals
    else:
        my_score, opp_score = right_goals, left_goals

    if status.lower() != "valid":
        outcome = "invalid"
    elif my_score > opp_score:
        outcome = "win"
    elif my_score < opp_score:
        outcome = "loss"
    else:
        outcome = "draw"

    print(f"  Result: MyTeam {my_score} - {opp_score} {opp_team_name} ({outcome.upper()}, {status})", flush=True)

    return {
        "agent_id": agent_idx,
        "agent_name": desc,
        "opp_team_name": opp_team_name,
        "my_score": my_score,
        "opp_score": opp_score,
        "outcome": outcome,
        "status": status.lower(),
        "output": output,
    }

def main():
    results = []
    log_file_path = HERE / "opponents_benchmark.log"
    csv_file_path = HERE / "opponents_benchmark.csv"

    # Pass `--new` to run only the 10 new SOTA agents (11..20), or default 1..20
    indices = range(11, 21) if "--new" in sys.argv else sorted(AGENT_NAMES.keys())
    with open(log_file_path, "w", encoding="utf-8") as lf:
        for idx in indices:
            res = run_single_match(idx)
            results.append(res)
            desc, _ = AGENT_NAMES[idx]
            lf.write(f"\n{'='*25} AGENT {idx}: {desc} {'='*25}\n")
            lf.write(res["output"])
            lf.flush()
            time.sleep(1)

    # Save to CSV
    with open(csv_file_path, "w", newline="", encoding="utf-8") as cf:
        fields = ["agent_id", "agent_name", "my_score", "opp_score", "outcome", "status"]
        writer = csv.DictWriter(cf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    # Print summary table
    valid = [r for r in results if r["status"] == "valid"]
    wins = sum(1 for r in valid if r["outcome"] == "win")
    draws = sum(1 for r in valid if r["outcome"] == "draw")
    losses = sum(1 for r in valid if r["outcome"] == "loss")
    my_tot_goals = sum(r["my_score"] for r in valid)
    opp_tot_goals = sum(r["opp_score"] for r in valid)

    print("\n" + "=" * 65)
    print("                 10-OPPONENT BENCHMARK SUMMARY")
    print("=" * 65)
    print(f"{'Opponent ID & Strategy':<30} | {'Score':^9} | {'Outcome':^8} | {'Status':^7}")
    print("-" * 65)
    for r in results:
        score_str = f"{r['my_score']} - {r['opp_score']}"
        print(f"Agent {r['agent_id']:02d}: {r['agent_name']:<20} | {score_str:^9} | {r['outcome'].upper():^8} | {r['status']:^7}")
    print("-" * 65)
    print(f"Total Matches: {len(results)} | Valid: {len(valid)}")
    print(f"Record (W-D-L): {wins} - {draws} - {losses}")
    print(f"Goals For: {my_tot_goals} | Goals Against: {opp_tot_goals} | Goal Diff: {my_tot_goals - opp_tot_goals:+d}")
    print("=" * 65)

if __name__ == "__main__":
    main()
