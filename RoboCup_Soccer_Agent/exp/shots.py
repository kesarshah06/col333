import sys, glob, math, os
sys.path.insert(0, "exp")
from rcg import parse, kicks
rows = []
for rcg in glob.glob(sys.argv[1] if len(sys.argv)>1 else "logs/v*_*.rcg"):
    shows, modes, teams = parse(rcg)
    if not teams or teams[0] == "null": continue
    me = "l" if teams[0] == "MyTeam" else "r"; sg = 1 if me == "l" else -1
    goals = [c for c, m in modes if m == "GOAL_" + me]
    byc = {s[0]: s for s in shows}
    ks = kicks(shows)
    for k in ks:
        if k[1] != me or k[3] * sg < 20: continue
        c = k[0]
        s0, s1 = byc.get(c), byc.get(c + 1)
        if not s0 or not s1: continue
        bx, by = s0[1] * sg, s0[2] * sg
        vx, vy = (s1[1] - s0[1]) * sg, (s1[2] - s0[2]) * sg
        sp = math.hypot(vx, vy)
        if sp < 1.8 or vx <= 0: continue          # shots only
        ty = by + vy * (52.5 - bx) / vx
        if abs(ty) > 9: continue
        gk = s0[3].get(("r" if me == "l" else "l", 1))
        gx, gy = gk[0] * sg, gk[1] * sg
        # ball path
        x, y, v = s1[1] * sg, s1[2] * sg, sp
        ux, uy = vx / sp, vy / sp
        best = 99
        for t in range(1, 30):
            if x >= 52.5: break
            m = t - (math.hypot(gx - x, gy - y) - 1.2)
            best = min(best, -m)
            v *= 0.94; x += ux * v; y += uy * v
        scored = any(c < g <= c + 25 for g in goals)
        d = math.hypot(52.5 - bx, by)
        rows.append((scored, round(best, 1), round(d, 1), round(ty, 1), round(sp, 2), os.path.basename(rcg)[:8]))
rows.sort(key=lambda r: r[1])
for r in rows: print(r)
