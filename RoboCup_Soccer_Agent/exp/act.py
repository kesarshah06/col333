import sys, json, glob, collections, os
sys.path.insert(0, "exp")
from rcg import parse, kicks
tag = sys.argv[1]
st = collections.Counter()
for rcg in glob.glob("logs/%s_*.rcg" % tag):
    stamp = os.path.basename(rcg)[:-4]
    notes = {}
    for f in glob.glob("runlogs/trace/%s/MyTeam/*.jsonl" % stamp):
        for l in open(f):
            j = json.loads(l)
            if j["kickable"] and j["notes"]:
                notes[(j["c"], j["unum"])] = j["notes"][0]["note"].split()[0]
    shows, modes, teams = parse(rcg)
    if not teams or teams[0] == "null": continue
    me = "l" if teams[0] == "MyTeam" else "r"; sg = 1 if me == "l" else -1
    ks = kicks(shows)
    for a, b in zip(ks, ks[1:]):
        if a[1] != me: continue
        n = notes.get((a[0] - 1, a[2])) or notes.get((a[0], a[2])) or "?"
        zone = "own" if a[3]*sg < -17 else ("mid" if a[3]*sg < 17 else "att")
        st[(zone, n, "kept" if b[1] == me else "LOST")] += 1
for k in sorted(st): print(k, st[k])
