"""Parallel match runner (not part of the submission).

usage: python3 exp/run.py AGENT_FILE N [PARALLEL] [TAG]
"""
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

RES = re.compile(r"result\s*:\s*(\S+)\s+(\d+)-(\d+)\s+(\S+)\s+\[(\w+)\]")


def one(i, agent, port, tag):
    stamp = "%s_%d_%d" % (tag, i, int(time.time()))
    cmd = [sys.executable, "a3.py", "match", "MyTeam", "FULL",
           "--left", agent, "--right", "full", "-p", str(port),
           "--stamp", stamp]
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=240).stdout
    except subprocess.TimeoutExpired:
        return i, None, None, "timeout", stamp
    m = RES.search(out)
    if not m:
        return i, None, None, "noparse", stamp
    a, ga, gb, b, st = m.groups()
    ga, gb = int(ga), int(gb)
    mine, theirs = (ga, gb) if a == "MyTeam" else (gb, ga)
    plan = re.search(r"planning\s*:\s*MyTeam\s+(\d+)%", out)
    return i, mine, theirs, st + ("" if not plan else " cpu%s%%" % plan.group(1)), stamp


def main():
    agent = sys.argv[1]
    n = int(sys.argv[2])
    par = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    tag = sys.argv[4] if len(sys.argv) > 4 else "exp"
    res = []
    import queue
    ports = queue.Queue()
    base = int(os.environ.get("PORT_BASE", "6200"))
    for k in range(par):
        ports.put(base + 10 * k)

    def job(i):
        p = ports.get()
        try:
            return one(i, agent, p, tag)
        finally:
            ports.put(p)

    with ThreadPoolExecutor(par) as ex:
        futs = [ex.submit(job, i) for i in range(n)]
        for f in futs:
            r = f.result()
            res.append(r)
            print("  match %d: us %s - %s them  %s  %s" % r, flush=True)
    ok = [r for r in res if r[1] is not None]
    w = sum(1 for r in ok if r[1] > r[2])
    d = sum(1 for r in ok if r[1] == r[2])
    gf = sum(r[1] for r in ok)
    ga = sum(r[2] for r in ok)
    print("%s: n=%d W=%d D=%d L=%d GF=%d GA=%d  (%.2f / %.2f per match)" % (
        tag, len(ok), w, d, len(ok) - w - d, gf, ga,
        gf / max(1, len(ok)), ga / max(1, len(ok))))


if __name__ == "__main__":
    main()
