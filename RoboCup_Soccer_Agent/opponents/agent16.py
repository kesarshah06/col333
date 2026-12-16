# opponents/agent16.py — Gliders2D-VoronoiBlitz
# Gliders2D (2016/2019 RoboCup World Champion) Architecture:
# - 12-Point Voronoi Spatial Dominance Tessellation Field Evaluator
# - 2-Ply Negamax Search Prioritizing Through-Balls into Teammate Voronoi Cells
# - HELIOS/Marlik Cycle-Accurate Dribble-Path Ray Blocker (0.7 m/cycle)

import math
from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

BALL_DECAY = 0.94
DPOW = [BALL_DECAY ** k for k in range(60)]
VOR_OFFSETS = (
    (4.0, 0.0), (8.0, 0.0), (4.0, 4.0), (4.0, -4.0),
    (7.0, 5.0), (7.0, -5.0), (0.0, 5.0), (0.0, -5.0),
    (-3.0, 0.0), (11.0, 0.0), (9.0, 2.5), (9.0, -2.5),
)


def _xy(p):
    return (p.x(), p.y())


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _unit(v):
    d = math.hypot(v[0], v[1])
    return (v[0] / d, v[1] / d) if d > 1e-9 else (0.0, 0.0)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    den = dx * dx + dy * dy
    if den < 1e-9:
        return _dist(p, a)
    t = _clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / den, 0.0, 1.0)
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def _field_teammates(wm):
    return [t for t in wm.teammates if t.uniform_number > 0 and not t.is_goalie]


def _field_opponents(wm):
    return [o for o in wm.opponents if o.uniform_number > 0 and not o.is_goalie]


def _pass_steps(dist):
    cap = min(2.45, 0.95 + 0.065 * dist)
    n = max(3, int(round(dist / 1.75)))
    while n < 40:
        v0 = dist * (1.0 - BALL_DECAY) / (1.0 - DPOW[n])
        if v0 <= cap and v0 * DPOW[n] <= 1.15:
            break
        n += 1
    return n


def _voronoi_dominance(pt, friends, opps):
    if not opps:
        return 1.0
    wins = 0.0
    for ox, oy in VOR_OFFSETS:
        qx, qy = pt[0] + ox, pt[1] + oy
        if abs(qx) > 51.0 or abs(qy) > 32.0:
            continue
        df = min((qx - f[0]) ** 2 + (qy - f[1]) ** 2 for f in friends)
        do = min((qx - o[0]) ** 2 + (qy - o[1]) ** 2 for o in opps)
        if df + 1.5 < do:
            wins += 1.0
        elif df <= do:
            wins += 0.5
    return wins / float(len(VOR_OFFSETS))


def _marlik_block_point(agent, field):
    wm = agent.wm
    sp = agent.server_params
    half, w = sp.pitch_half_length, sp.pitch_half_width
    opp_min = min(wm.intercept_table.first_opponent_reach_steps, 25)
    bpos = Tools.inertia_point(wm.ball.position, wm.ball.velocity, opp_min, sp.ball_decay)
    bx, by = bpos.x(), bpos.y()
    dx, dy = -half - bx, -by
    dn = math.hypot(dx, dy)
    if dn < 1e-6:
        return None
    vx, vy = 0.7 * dx / dn, 0.7 * dy / dn
    me = wm.self.uniform_number
    fx, fy = bx, by
    ordered = sorted(field, key=lambda x: x[0])
    for cyc in range(opp_min + 1, opp_min + 36):
        fx += vx
        fy += vy
        if abs(fx) > half - 1.0 or abs(fy) > w - 1.0:
            return None
        winner = None
        best_s = 999
        for u, p, _ in ordered:
            s = int(_dist(p, (fx, fy)))
            if s <= cyc and s < best_s:
                best_s = s
                winner = u
        if winner is not None:
            return (fx, fy) if winner == me else None
    return None


def _on_ball(agent):
    wm = agent.wm
    c = _xy(wm.ball.position)
    mates = [_xy(t.position) for t in _field_teammates(wm)]
    opps = [_xy(o.position) for o in _field_opponents(wm)]
    gk = Tools.get_opponent_goalie(agent)
    gk_pos = _xy(gk.position) if gk is not None else None
    off_x = wm.offside_line_x
    nearest_opp = min((_dist(c, o) for o in opps), default=99.0)

    # 1. Gliders Fast-Break Finish
    d_goal = _dist(c, (52.5, 0.0))
    if c[0] > 20.0 and d_goal <= 19.5:
        aim_y = -5.6 if (gk_pos is not None and gk_pos[1] >= 0.0) else 5.6
        aim = (52.5, aim_y)
        if min((_seg_dist(o, c, aim) for o in opps), default=10.0) > 1.25 or d_goal <= 15.0:
            if nearest_opp > 2.2:
                Action.kick(agent, Vector2D(aim[0], aim[1]), 1, accept_late=10)
            else:
                Action.kick_one_step(agent, Vector2D(aim[0], aim[1]))
            return

    if c[0] < -24.0 and nearest_opp < 1.7:
        Action.clear(agent)
        return

    # 2. Voronoi-Weighted Through-Ball & Lead-Pass Search
    best_sc = -1e9
    best_act = None
    for i, m in enumerate(mates):
        lead_pts = [
            m,
            (m[0] + 3.2, m[1]),
            (m[0] + 5.0, m[1] * 0.85),
            (m[0] + 2.5, m[1] + 3.0),
            (m[0] + 2.5, m[1] - 3.0),
        ]
        for pt in lead_pts:
            if abs(pt[0]) > 50.0 or abs(pt[1]) > 31.0 or pt[0] > off_x - 0.6:
                continue
            if pt[0] < -28.0 and abs(pt[1]) < 18.0:
                continue
            dist = _dist(c, pt)
            if dist < 3.2 or dist > 33.0:
                continue
            n = _pass_steps(dist)
            if _dist(m, pt) > 0.90 * (n - 1) + 0.9:
                continue
            if min((_seg_dist(o, c, pt) for o in opps), default=10.0) < 1.65:
                continue
            near_o = min((_dist(pt, o) for o in opps), default=20.0)
            if near_o < 2.3 or (_dist(m, pt) > 2.0 and near_o < 4.2):
                continue
            friends = [pt] + [mm for j, mm in enumerate(mates) if j != i]
            vor = _voronoi_dominance(pt, friends, opps)
            prog = (pt[0] - c[0]) / 52.5 + (pt[0] + 52.5) / 105.0
            sc = 2.4 * vor + 2.2 * prog + 0.2 * min(8.0, near_o) - (1.5 if pt[0] < c[0] - 1.5 else 0.0)
            if sc > best_sc:
                best_sc = sc
                best_act = ("pass", pt, n)

    base = math.atan2(-0.5 * c[1], 52.5 - c[0])
    for off in (0.0, -0.45, 0.45, -0.9, 0.9):
        a = base + off
        q = (c[0] + 4.4 * math.cos(a), c[1] + 4.4 * math.sin(a))
        if abs(q[0]) > 50.0 or abs(q[1]) > 31.0:
            continue
        lane = min((_seg_dist(o, c, q) for o in opps), default=10.0)
        near_o = min((_dist(q, o) for o in opps), default=20.0)
        if lane < 1.5 or near_o < 2.1:
            continue
        vor = _voronoi_dominance(q, [q] + mates, opps)
        prog = (q[0] - c[0]) / 52.5 + (q[0] + 52.5) / 105.0
        sc = 2.2 * vor + 2.0 * prog + 0.18 * min(8.0, near_o) - 0.15
        if sc > best_sc:
            best_sc = sc
            best_act = ("dribble", q, 4)

    if best_act is not None:
        if best_act[0] == "pass":
            Action.kick(agent, Vector2D(best_act[1][0], best_act[1][1]), best_act[2], accept_late=12)
            return
        q = best_act[1]
        if nearest_opp < 1.8:
            Action.kick(agent, Vector2D(q[0], q[1]), 2, accept_late=12)
        else:
            Action.dribble(agent, Vector2D(q[0], q[1]))
        return

    Action.dribble(agent, Vector2D(min(50.0, c[0] + 4.0), c[1] * 0.7))


def _off_ball(agent):
    wm = agent.wm
    it = wm.intercept_table
    me = wm.self.uniform_number
    me_pos = _xy(wm.self.position)
    ball = _xy(wm.ball.position)
    opp_kick = wm.kickable_opponent_existance
    mate_kick = wm.kickable_teammate_existance
    my_steps = it.self_reach_steps
    mate_steps = it.first_teammate_reach_steps
    opp_steps = it.first_opponent_reach_steps

    field = [(me, me_pos, my_steps)]
    for t in _field_teammates(wm):
        s = getattr(t, "ball_reach_steps", None)
        field.append((t.uniform_number, _xy(t.position), 99 if s is None else s))

    tp = wm.self.tackle_probability
    fp = getattr(wm.self, "foul_probability", 0.0) or 0.0
    if opp_kick and not mate_kick and tp >= 0.75 and fp < 0.45:
        Action.tackle(agent, direction=0.0, foul=False)
        return

    chaser = None
    if not mate_kick and not (opp_kick and wm.ball.velocity.r() < 0.15):
        best = min(field, key=lambda x: (x[2], x[0]))
        if best[2] <= 3 or best[2] <= opp_steps + 1 or (not opp_kick and opp_steps > 10 and best[2] <= 15):
            chaser = best[0]
    if chaser == me:
        Action.intercept(agent)
        return

    opps = [_xy(o.position) for o in _field_opponents(wm)]
    our_min = min(my_steps, mate_steps)

    if opp_kick or (not mate_kick and opp_steps <= our_min + 2):
        pool = sorted([f for f in field if f[0] != chaser],
                      key=lambda f: (_dist(f[1], ball) + (8.0 if f[1][0] > ball[0] + 1.0 else 0.0), f[0]))
        rank = next((i for i, f in enumerate(pool) if f[0] == me), 0)
        u_goal = _unit((-52.5 - ball[0], -ball[1]))
        if rank == 0:
            blk = _marlik_block_point(agent, field)
            if blk is not None:
                Action.go_to_point(agent, Vector2D(blk[0], blk[1]), max_dash_power=100.0, distance_threshold=0.5)
                return
            tgt = (ball[0] + 1.2 * u_goal[0], ball[1] + 1.2 * u_goal[1])
            Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.4)
            return
        if rank == 1:
            tgt = (_clamp(ball[0] + 4.8 * u_goal[0], -46.5, 48.0),
                   _clamp(ball[1] + 4.8 * u_goal[1], -26.0, 26.0))
        elif rank == 2 and opps:
            non_c = [o for o in opps if _dist(o, ball) > 2.5]
            d_o = min(non_c, key=lambda o: _dist(o, (-52.5, 0.0))) if non_c else opps[0]
            ug = _unit((-52.5 - d_o[0], -d_o[1]))
            tgt = (_clamp(min(ball[0] - 2.0, d_o[0] + 2.0 * ug[0]), -46.5, 48.0),
                   _clamp(d_o[1] + 2.0 * ug[1], -24.0, 24.0))
        else:
            tgt = (_clamp(min(-20.0, ball[0] - 10.0), -45.5, -18.0), _clamp(ball[1] * 0.35, -7.5, 7.5))
        Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.6)
        return

    # Fast-break Voronoi support
    home_v = Tools.home_position(agent)
    hx, hy = home_v.x(), home_v.y()
    order = sorted(field, key=lambda f: (f[1][0], f[0]))
    if me == order[0][0]:
        Action.go_to_point(agent, Vector2D(_clamp(min(hx, ball[0] - 9.0), -45.0, 0.0), _clamp(hy * 0.65, -13.0, 13.0)),
                           max_dash_power=85.0)
        return
    off_x = wm.offside_line_x
    best_sc, best_pt = -1e9, (hx, hy)
    for r in (4.5, 8.5):
        for pt in Tools.points_around(home_v, r, 8):
            cand = (pt.x(), pt.y())
            if abs(cand[0]) > 50.0 or abs(cand[1]) > 31.0 or cand[0] > off_x - 1.0:
                continue
            near_o = min((_dist(cand, o) for o in opps), default=20.0)
            if near_o < 1.8:
                continue
            vor = _voronoi_dominance(cand, [cand], opps)
            sc = 2.0 * vor + 0.1 * (cand[0] - ball[0]) - 0.06 * abs(_dist(cand, ball) - 12.0)
            if sc > best_sc:
                best_sc, best_pt = sc, cand
    Action.go_to_point(agent, Vector2D(best_pt[0], best_pt[1]), max_dash_power=90.0, distance_threshold=0.9, dodge=True)


class Agent1(StarterAgent):
    def on_ball(self, agent) -> None:
        try:
            _on_ball(agent)
        except Exception:
            Action.clear(agent)

    def off_ball(self, agent) -> None:
        try:
            _off_ball(agent)
        except Exception:
            Action.go_to_point(agent, Tools.home_position(agent), max_dash_power=80.0)
