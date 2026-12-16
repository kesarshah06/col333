# opponents/agent14.py — FCPortugal-SBSP-Delaunay
# FC Portugal Situation-Based Strategic Positioning (SBSP) & Delaunay Passing Graph:
# - Continuous 1-2-1 Diamond Formation Warped by Phase (Low-Block / Wide-Stretch / Box-Overload)
# - Delaunay-Inspired 2-Step Wall-Pass (Give-and-Go) Triangle Evaluator
# - Subtended Goal-Mouth Cone Finishing

import math
from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

BALL_DECAY = 0.94
DPOW = [BALL_DECAY ** k for k in range(60)]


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
    cap = min(2.40, 0.95 + 0.065 * dist)
    n = max(3, int(round(dist / 1.7)))
    while n < 40:
        v0 = dist * (1.0 - BALL_DECAY) / (1.0 - DPOW[n])
        if v0 <= cap and v0 * DPOW[n] <= 1.12:
            break
        n += 1
    return n


def _sbsp_diamond_slot(role_rank, ball, off_x):
    """1-2-1 Diamond SBSP coordinates (Reis, Lau & Oliveira) conditioned on phase:
    role_rank 0 = Center Defender, 1 = Left Wing-Half, 2 = Right Wing-Half, 3 = Center Striker."""
    bx, by = ball
    anchors = {
        0: (-25.0, 0.0),
        1: (-3.0, -14.0),
        2: (-3.0, 14.0),
        3: (18.0, 0.0),
    }
    ax, ay = anchors.get(role_rank, (-10.0, 0.0))
    if bx < -10.0:
        # Deep defensive phase: compact 3-1 low block
        deltas = {0: (-6.0, 0.0), 1: (-9.0, 5.0), 2: (-9.0, -5.0), 3: (-8.0, 0.0)}
        w_form = 0.45
    elif bx > 10.0:
        # High attacking phase: striker pins line, wings attack half-spaces
        deltas = {0: (6.0, 0.0), 1: (9.0, -3.0), 2: (9.0, 3.0), 3: (10.0, 0.0)}
        w_form = 0.50
    else:
        # Midfield transition: wide diamond stretch
        deltas = {0: (0.0, 0.0), 1: (2.0, -4.0), 2: (2.0, 4.0), 3: (4.0, 0.0)}
        w_form = 0.52

    dx, dy = deltas.get(role_rank, (0.0, 0.0))
    tx = w_form * (ax + dx) + (1.0 - w_form) * bx
    ty = w_form * (ay + dy) + (1.0 - w_form) * (by * 0.45)
    tx = _clamp(min(tx, off_x - 1.2), -46.0, 48.5)
    ty = _clamp(ty, -29.0, 29.0)
    return (tx, ty)


def _on_ball(agent):
    wm = agent.wm
    c = _xy(wm.ball.position)
    mates = [_xy(t.position) for t in _field_teammates(wm)]
    opps = [_xy(o.position) for o in _field_opponents(wm)]
    gk = Tools.get_opponent_goalie(agent)
    gk_pos = _xy(gk.position) if gk is not None else None
    off_x = wm.offside_line_x
    nearest_opp = min((_dist(c, o) for o in opps), default=99.0)

    # 1. Clinical Box Finishing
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

    # 2. Delaunay 2-Step Triangle / Give-and-Go Evaluator
    best_sc = -1e9
    best_pass = None
    for i, m in enumerate(mates):
        pts = [m, (m[0] + 2.8, m[1]), (m[0] + 1.8, m[1] + 2.8), (m[0] + 1.8, m[1] - 2.8)]
        for pt in pts:
            if abs(pt[0]) > 50.0 or abs(pt[1]) > 31.0 or pt[0] > off_x - 0.6:
                continue
            if pt[0] < -28.0 and abs(pt[1]) < 18.0:
                continue
            dist = _dist(c, pt)
            if dist < 3.2 or dist > 31.0:
                continue
            n = _pass_steps(dist)
            if _dist(m, pt) > 0.90 * (n - 1) + 0.8:
                continue
            lane = min((_seg_dist(o, c, pt) for o in opps), default=10.0)
            near_o = min((_dist(pt, o) for o in opps), default=20.0)
            if lane < 1.6 or near_o < 2.3:
                continue
            # Evaluate 2nd leg of triangle (from pt to third man or carrier's run)
            wall_run = (min(off_x - 1.0, c[0] + 8.0), c[1] * 0.8)
            third_opts = [mm for j, mm in enumerate(mates) if j != i] + [wall_run]
            tri_bonus = 0.0
            for t2 in third_opts:
                if t2[0] > pt[0] + 2.0 and _dist(pt, t2) < 24.0:
                    if min((_seg_dist(o, pt, t2) for o in opps), default=10.0) > 1.8:
                        tri_bonus = max(tri_bonus, 0.8 + 0.5 * ((t2[0] - pt[0]) / 25.0))
            sc = (pt[0] - c[0]) * 0.16 + min(8.0, near_o) * 0.25 + tri_bonus - (1.4 if pt[0] < c[0] - 1.5 else 0.0)
            if sc > best_sc:
                best_sc = sc
                best_pass = (pt, n)

    if best_pass is not None and best_sc > 0.9:
        Action.kick(agent, Vector2D(best_pass[0][0], best_pass[0][1]), best_pass[1], accept_late=12)
        return

    # 3. Diamond Channel Dribble
    base = math.atan2(-0.5 * c[1], 52.5 - c[0])
    best_d, best_q = -1e9, (min(50.0, c[0] + 4.2), c[1] * 0.75)
    for off in (0.0, -0.45, 0.45, -0.9, 0.9):
        a = base + off
        q = (c[0] + 4.2 * math.cos(a), c[1] + 4.2 * math.sin(a))
        if abs(q[0]) > 50.0 or abs(q[1]) > 31.0:
            continue
        near_o = min((_dist(q, o) for o in opps), default=20.0)
        lane = min((_seg_dist(o, c, q) for o in opps), default=10.0)
        sc = near_o + 0.45 * (q[0] - c[0]) - (4.0 if lane < 1.4 else 0.0)
        if sc > best_d:
            best_d, best_q = sc, q

    if nearest_opp < 1.8:
        Action.kick(agent, Vector2D(best_q[0], best_q[1]), 2, accept_late=12)
    else:
        Action.dribble(agent, Vector2D(best_q[0], best_q[1]))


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
                      key=lambda f: (_dist(f[1], ball) + (7.5 if f[1][0] > ball[0] + 1.0 else 0.0), f[0]))
        rank = next((i for i, f in enumerate(pool) if f[0] == me), 0)
        u_goal = _unit((-52.5 - ball[0], -ball[1]))
        if rank == 0:
            tgt = (ball[0] + 1.2 * u_goal[0], ball[1] + 1.2 * u_goal[1])
        elif rank == 1:
            tgt = (_clamp(ball[0] + 4.8 * u_goal[0], -46.5, 48.0),
                   _clamp(ball[1] + 4.8 * u_goal[1], -26.0, 26.0))
        elif rank == 2 and opps:
            non_c = [o for o in opps if _dist(o, ball) > 2.5]
            d_o = min(non_c, key=lambda o: _dist(o, (-52.5, 0.0))) if non_c else opps[0]
            ug = _unit((-52.5 - d_o[0], -d_o[1]))
            tgt = (_clamp(min(ball[0] - 2.0, d_o[0] + 2.1 * ug[0]), -46.5, 48.0),
                   _clamp(d_o[1] + 2.1 * ug[1], -24.0, 24.0))
        else:
            tgt = (_clamp(min(-20.0, ball[0] - 10.0), -45.5, -18.0), _clamp(ball[1] * 0.35, -7.5, 7.5))
        Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.6)
        return

    # Attacking SBSP 1-2-1 Diamond with local unmarking
    ordered_unums = sorted(f[0] for f in field)
    role_rank = ordered_unums.index(me)
    base_pt = _sbsp_diamond_slot(role_rank, ball, wm.offside_line_x)
    if role_rank == 0:
        Action.go_to_point(agent, Vector2D(base_pt[0], base_pt[1]), max_dash_power=85.0)
        return

    best_sc, best_pt = -1e9, base_pt
    for r in (0.0, 3.8):
        steps = 1 if r == 0.0 else 8
        for k in range(steps):
            ang = 2.0 * math.pi * k / steps
            cand = (base_pt[0] + r * math.cos(ang), base_pt[1] + r * math.sin(ang))
            if abs(cand[0]) > 50.0 or abs(cand[1]) > 31.0 or cand[0] > wm.offside_line_x - 1.0:
                continue
            near_o = min((_dist(cand, o) for o in opps), default=20.0)
            if near_o < 1.8:
                continue
            lane = min((_seg_dist(o, ball, cand) for o in opps), default=10.0)
            sc = min(8.0, near_o) * 0.6 + (1.4 if lane > 1.7 else 0.0) - abs(_dist(cand, ball) - 13.0) * 0.08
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
