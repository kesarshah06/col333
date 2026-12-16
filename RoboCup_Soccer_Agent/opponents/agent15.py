# opponents/agent15.py — Expectimax-StochasticPress
# Depth-Limited Expectimax Search with Multi-Modal Opponent Chance Nodes:
# - MAX Nodes expand Shots, Multi-Radius Passes, and 8-Way Dribbles
# - CHANCE Nodes compute Expected Utility sum_k P(o_k | s) V(s'_k) over 3 Opponent Regimes:
#     * Mode A (P=0.45): High-intensity ball-carrier blitz
#     * Mode B (P=0.35): Passing-lane cover-shadow cut
#     * Mode C (P=0.20): Deep goal-corridor retreat
# - Dual-Trap Containment Defense

import math
import time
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
    cap = min(2.40, 0.92 + 0.065 * dist)
    n = max(3, int(round(dist / 1.7)))
    while n < 40:
        v0 = dist * (1.0 - BALL_DECAY) / (1.0 - DPOW[n])
        if v0 <= cap and v0 * DPOW[n] <= 1.12:
            break
        n += 1
    return n


def _eval_state(c, mates, opps, gk_pos):
    d_goal = _dist(c, (52.5, 0.0))
    prog = 0.65 * ((c[0] + 52.5) / 105.0) + 0.35 * (1.0 - d_goal / 120.0) - 0.15 * (abs(c[1]) / 34.0)
    near_o = min((_dist(c, o) for o in opps), default=20.0)
    press_pen = max(0.0, 4.2 - near_o) * 0.45
    shot_bonus = 0.0
    if d_goal <= 21.0 and c[0] > 18.0:
        aim_y = -5.5 if (gk_pos is not None and gk_pos[1] >= 0.0) else 5.5
        if min((_seg_dist(o, c, (52.5, aim_y)) for o in opps), default=10.0) > 1.3:
            shot_bonus = 2.5 * (1.0 - d_goal / 24.0)
    open_mates = sum(1 for m in mates if min((_dist(m, o) for o in opps), default=20.0) > 3.5)
    return 3.0 * prog + shot_bonus - press_pen + 0.2 * open_mates


def _expectimax(c, mates, opps, gk_pos, off_x, depth, is_max, deadline):
    if depth <= 0 or time.time() > deadline:
        return _eval_state(c, mates, opps, gk_pos), None

    if is_max:
        cands = []
        d_goal = _dist(c, (52.5, 0.0))
        if d_goal <= 20.5 and c[0] > 20.0:
            aim_y = -5.5 if (gk_pos is not None and gk_pos[1] >= 0.0) else 5.5
            if min((_seg_dist(o, c, (52.5, aim_y)) for o in opps), default=10.0) > 1.25:
                cands.append(("shot", (52.5, aim_y), 1, -1))

        for i, m in enumerate(mates):
            for pt in (m, (m[0] + 2.8, m[1]), (m[0] + 1.8, m[1] + 2.5), (m[0] + 1.8, m[1] - 2.5)):
                if abs(pt[0]) > 50.0 or abs(pt[1]) > 31.0 or pt[0] > off_x - 0.6:
                    continue
                if pt[0] < -28.0 and abs(pt[1]) < 18.0:
                    continue
                dist = _dist(c, pt)
                if dist < 3.2 or dist > 30.0:
                    continue
                n = _pass_steps(dist)
                if _dist(m, pt) > 0.90 * (n - 1) + 0.8:
                    continue
                if min((_seg_dist(o, c, pt) for o in opps), default=10.0) < 1.6:
                    continue
                if min((_dist(pt, o) for o in opps), default=20.0) < 2.2:
                    continue
                cands.append(("pass", pt, n, i))

        base = math.atan2(-0.5 * c[1], 52.5 - c[0])
        for off in (0.0, -0.45, 0.45, -0.9, 0.9):
            a = base + off
            q = (c[0] + 4.2 * math.cos(a), c[1] + 4.2 * math.sin(a))
            if abs(q[0]) <= 50.0 and abs(q[1]) <= 31.0:
                if min((_dist(q, o) for o in opps), default=20.0) > 2.0:
                    cands.append(("dribble", q, 4, -1))

        if not cands:
            return _eval_state(c, mates, opps, gk_pos) - 1.2, None

        best_v = -1e9
        best_act = cands[0]
        for act in cands[:9]:
            if time.time() > deadline:
                break
            kind, pt, n, idx = act
            if kind == "shot":
                val = 6.5 + (22.0 - _dist(c, (52.5, 0.0))) * 0.25
            elif kind == "pass":
                new_mates = [m for j, m in enumerate(mates) if j != idx] + [c]
                val, _ = _expectimax(pt, new_mates, opps, gk_pos, off_x, depth - 1, False, deadline)
                if pt[0] < c[0] - 1.5:
                    val -= 0.9
            else:
                val, _ = _expectimax(pt, mates, opps, gk_pos, off_x, depth - 1, False, deadline)
            if val > best_v:
                best_v, best_act = val, act
        return best_v, best_act
    else:
        # CHANCE NODE: weighted expectation over 3 opponent defensive regimes
        # Regime 1 (p=0.45): all opponents blitz carrier
        opps_blitz = [
            (o[0] + 2.6 * _unit((c[0] - o[0], c[1] - o[1]))[0],
             o[1] + 2.6 * _unit((c[0] - o[0], c[1] - o[1]))[1])
            for o in opps
        ]
        v1, _ = _expectimax(c, mates, opps_blitz, gk_pos, off_x, depth - 1, True, deadline)

        # Regime 2 (p=0.35): nearest presses carrier, others cut passing lanes to mates
        opps_lane = []
        near_j = min(range(len(opps)), key=lambda j: _dist(opps[j], c)) if opps else -1
        for j, o in enumerate(opps):
            tgt = c if (j == near_j or not mates) else min(mates, key=lambda m: _dist(o, m))
            u = _unit((tgt[0] - o[0], tgt[1] - o[1]))
            opps_lane.append((o[0] + 2.6 * u[0], o[1] + 2.6 * u[1]))
        v2, _ = _expectimax(c, mates, opps_lane, gk_pos, off_x, depth - 1, True, deadline)

        # Regime 3 (p=0.20): opponents retreat toward their goal (52.5, 0)
        opps_retreat = [
            (o[0] + 2.4 * _unit((52.5 - o[0], -o[1]))[0],
             o[1] + 2.4 * _unit((52.5 - o[0], -o[1]))[1])
            for o in opps
        ]
        v3, _ = _expectimax(c, mates, opps_retreat, gk_pos, off_x, depth - 1, True, deadline)

        return 0.45 * v1 + 0.35 * v2 + 0.20 * v3, None


def _on_ball(agent):
    wm = agent.wm
    c = _xy(wm.ball.position)
    mates = [_xy(t.position) for t in _field_teammates(wm)]
    opps = [_xy(o.position) for o in _field_opponents(wm)]
    gk = Tools.get_opponent_goalie(agent)
    gk_pos = _xy(gk.position) if gk is not None else None
    off_x = wm.offside_line_x
    nearest_opp = min((_dist(c, o) for o in opps), default=99.0)

    d_goal = _dist(c, (52.5, 0.0))
    if c[0] > 20.0 and d_goal <= 19.0:
        aim_y = -5.5 if (gk_pos is not None and gk_pos[1] >= 0.0) else 5.5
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

    deadline = time.time() + 0.032
    _, best_act = _expectimax(c, mates, opps, gk_pos, off_x, 3, True, deadline)
    if best_act is not None:
        kind, pt, n, _ = best_act
        if kind == "shot":
            Action.kick(agent, Vector2D(pt[0], pt[1]), 1, accept_late=10)
            return
        if kind == "pass":
            Action.kick(agent, Vector2D(pt[0], pt[1]), n, accept_late=12)
            return
        if kind == "dribble":
            if nearest_opp < 1.8:
                Action.kick(agent, Vector2D(pt[0], pt[1]), 2, accept_late=12)
            else:
                Action.dribble(agent, Vector2D(pt[0], pt[1]))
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
                      key=lambda f: (_dist(f[1], ball) + (7.5 if f[1][0] > ball[0] + 1.0 else 0.0), f[0]))
        rank = next((i for i, f in enumerate(pool) if f[0] == me), 0)
        u_goal = _unit((-52.5 - ball[0], -ball[1]))
        if rank == 0:
            tgt = (ball[0] + 1.15 * u_goal[0], ball[1] + 1.15 * u_goal[1])
        elif rank == 1:
            tgt = (_clamp(ball[0] + 4.8 * u_goal[0], -46.5, 48.0),
                   _clamp(ball[1] + 4.8 * u_goal[1], -26.0, 26.0))
        elif rank == 2 and opps:
            non_c = [o for o in opps if _dist(o, ball) > 2.5]
            d_o = min(non_c, key=lambda o: _dist(o, (-52.5, 0.0))) if non_c else opps[0]
            ug = _unit((-52.5 - d_o[0], -d_o[1]))
            tgt = (_clamp(min(ball[0] - 2.0, d_o[0] + 2.0 * ug[0]), -46.5, 48.0),
                   _clamp(d_o[1] + 2.0 * ug[1], -24.0, 24.0))
        else:
            tgt = (_clamp(min(-20.0, ball[0] - 9.5), -45.5, -18.0), _clamp(ball[1] * 0.35, -7.5, 7.5))
        Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.6)
        return

    home_v = Tools.home_position(agent)
    hx, hy = home_v.x(), home_v.y()
    order = sorted(field, key=lambda f: (f[1][0], f[0]))
    if me == order[0][0]:
        Action.go_to_point(agent, Vector2D(_clamp(min(hx, ball[0] - 9.0), -45.0, 0.0), _clamp(hy * 0.65, -13.0, 13.0)),
                           max_dash_power=85.0)
        return
    off_x = wm.offside_line_x
    tx = _clamp(min(off_x - 1.2, max(hx + 5.5, ball[0] + 7.5)), -45.0, 49.0)
    ty = _clamp(hy * 0.85, -26.0, 26.0)
    Action.go_to_point(agent, Vector2D(tx, ty), max_dash_power=90.0, dodge=True)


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
