import sys, collections
sys.path.insert(0, "exp")
from rcg import parse, kicks
z = collections.Counter(); deep = collections.Counter()
for p in sys.argv[1:]:
    shows, modes, teams = parse(p)
    if not teams or teams[0] == "null": continue
    me = "l" if teams[0] == "MyTeam" else "r"; sg = 1 if me == "l" else -1
    ks = kicks(shows)
    for a, b in zip(ks, ks[1:]):
        if a[1] == me:
            x = a[3] * sg
            key = int(x // 15 * 15)
            z[(key, "lost" if b[1] != me else "kept")] += 1
for k in sorted(z): print(k, z[k])
