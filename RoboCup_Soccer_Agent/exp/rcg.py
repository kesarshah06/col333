"""Replay analysis helper (not part of the submission)."""
import re
import sys

PL = re.compile(r"\(\((l|r) (\d+)\) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+)(.*?)\(c (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)")
BALL = re.compile(r"\(\(b\) (\S+) (\S+) (\S+) (\S+)\)")


def parse(path):
    shows = []
    modes = []
    teams = None
    for line in open(path, errors="ignore"):
        if line.startswith("(show"):
            c = int(line[6:line.index(" ", 6)])
            b = BALL.search(line)
            bx, by = float(b.group(1)), float(b.group(2))
            pl = {}
            for m in PL.finditer(line):
                side, unum = m.group(1), int(m.group(2))
                x, y = float(m.group(5)), float(m.group(6))
                state = int(m.group(4), 16)
                kick = int(m.group(12))
                tackle = int(m.group(20))
                pl[(side, unum)] = (x, y, kick, tackle, state)
            shows.append((c, bx, by, pl))
        elif line.startswith("(playmode"):
            p = line.split()
            modes.append((int(p[1]), p[2].rstrip(")")))
        elif line.startswith("(team"):
            p = line.split()
            nt = (p[2], p[3], int(p[4]), int(p[5].rstrip(")")))
            if teams is not None and nt[2] > teams[2]:
                modes.append((int(p[1]), "GOAL_l"))
            if teams is not None and nt[3] > teams[3]:
                modes.append((int(p[1]), "GOAL_r"))
            teams = nt
    return shows, modes, teams


def kicks(shows):
    """[(cycle, side, unum, ball_x, ball_y)] for every kick/tackle."""
    out = []
    prev = {}
    for c, bx, by, pl in shows:
        for k, v in pl.items():
            if k[1] > 5:
                continue
            p = prev.get(k)
            if p is not None and (v[2] > p[2] or v[3] > p[3]):
                out.append((c, k[0], k[1], bx, by, "t" if v[3] > p[3] else "k"))
        prev = pl
    return out


def main(path, me="MyTeam"):
    shows, modes, teams = parse(path)
    lt, rt, ls, rs = teams
    mys = "l" if lt == me else "r"
    sgn = 1.0 if mys == "l" else -1.0
    ks = kicks(shows)
    print(path, teams, "me=", mys)
    goals = [(c, m) for c, m in modes if m.startswith("GOAL_")]
    for c, m in goals:
        side = m[-1]
        prior = [k for k in ks if k[0] <= c and k[0] > c - 200]
        # possession run of the scoring team before the goal
        seq = []
        for k in reversed(prior):
            if k[1] != side:
                seq.append(k)
                break
            seq.append(k)
        seq.reverse()
        who = "US" if side == mys else "THEM"
        desc = " ".join("%s%d@%d(%.0f,%.0f)%s" % ("u" if k[1] == mys else "o", k[2], k[0], k[3] * sgn, k[4] * sgn, k[5]) for k in seq[-8:])
        print("GOAL", who, c, desc)
    # how often do we get the ball deep
    deep = sum(1 for k in ks if k[1] == mys and k[3] * sgn > 30)
    mine = sum(1 for k in ks if k[1] == mys)
    theirs = sum(1 for k in ks if k[1] != mys)
    print("kicks us", mine, "them", theirs, "our kicks x>30:", deep)
    cnt = {}
    for c, m in modes:
        cnt[m] = cnt.get(m, 0) + 1
    print(sorted(cnt.items()))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
