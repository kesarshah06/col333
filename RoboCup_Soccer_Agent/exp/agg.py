import sys, glob, os, re, collections
sys.path.insert(0, "exp")
from rcg import parse
agg = collections.defaultdict(lambda: [0,0,0,0,0])
for f in glob.glob("logs/*.rcg"):
    b = os.path.basename(f)
    m = re.match(r"([A-Za-z][A-Za-z0-9]*)_\d+_", b)
    tag = m.group(1) if m else "untagged"
    try:
        shows, modes, teams = parse(f)
    except Exception:
        continue
    if not teams or "MyTeam" not in teams: continue
    me = 0 if teams[0] == "MyTeam" else 1
    sc = [0, 0]
    for c, md in modes:
        if md == "GOAL_l": sc[0] += 1
        if md == "GOAL_r": sc[1] += 1
    gf, ga = sc[me], sc[1-me]
    a = agg[tag]; a[3] += gf; a[4] += ga
    a[0 if gf > ga else 1 if gf == ga else 2] += 1
for t, (w, d, l, gf, ga) in sorted(agg.items()):
    n = w+d+l
    print(f"{t:10s} n={n:3d} W={w} D={d} L={l} GF/m={gf/n:.2f} GA/m={ga/n:.2f}")
