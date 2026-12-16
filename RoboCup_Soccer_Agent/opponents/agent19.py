# opponents/agent19.py — Guardiola-JuegoDePosicion
# Positional Play (Juego de Posicion) & 2v1 Box-Cutback Tap-In Architecture:
# - Overload-to-Isolate Switching + Safe Triangular Possession Carousel
# - Cut-Back Square Pass Generator in Attacking Third (2v1 vs Goalkeeper)
# - Compact Rest-Defense & Coordinated Pressing Traps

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
    cap = min(2.38, 0.92 + 0.065 * dist)
    n = max(3, int(round(dist / 1.68)))
    while n < 40:
        v0 = dist * (1.0 - BALL_DECAY) / (1.0 - DPOW[n])
        if v0 <= cap and v0 * DPOW[n] <= 1.08:
            break
        n += 1
    return n


def _xg(pt):
    d = _dist(pt, (52.5, 0.0))
    if d < 0.5:
        return 1.0
    ang = 2.0 * math.degrees(math.atan(7.01 / d))
    return min(1.0, ang / 55.0)


def _on_ball(agent):
    wm = agent.wm
    c = _xy(wm.ball.position)
    mates = [_xy(t.position) for t in _field_teammates(wm)]
    opps = [_xy(o.position) for o in _field_opponents(wm)]
    gk = Tools.get_opponent_goalie(agent)
    gk_pos = _xy(gk.position) if gk is not None else None
    off_x = wm.offside_line_x
    nearest_opp = min((_dist(c, o) for o in opps), default=99.0)

    # 1. Check for 2v1 Box Cut-Back (if a teammate in the box has higher xG and open lane!)
    d_goal = _dist(c, (52.5, 0.0))
    if c[0] > 22.0 and d_goal <= 20.0:
        for m in mates:
            if m[0] > 32.0 and m[0] <= off_x - 0.5 and _dist(m, (52.5, 0.0)) < d_goal - 2.0:
                if min((_seg_dist(o, c, m) for o in opps), default=10.0) > 1.7 and min((_dist(m, o) for o in opps), default=20.0) > 2.8:
                    n = _pass_steps(_dist(c, m))
                    Action.kick(agent, Vector2D(m[0], m[1]), n, accept_late=12)
                    return
        # Otherwise shoot at the exposed corner inside 18.5m
        if d_goal <= 18.5:
            aim_y = -5.6 if (gk_pos is not None and gk_pos[1] >= 0.0) else 5.6
            aim = (52.5, aim_y)
            if min((_seg_dist(o, c, aim) for o in opps), default=10.0) > 1.25 or d_goal <= 14.5:
                if nearest_opp > 2.2:
                    Action.kick(agent, Vector2D(aim[0], aim[1]), 1, accept_late=10)
                else:
                    Action.kick_one_step(agent, Vector2D(aim[0], aim[1]))
                return

    if c[0] < -24.0 and nearest_opp < 1.7:
        Action.clear(agent)
        return

    # 2. Juego de Posicion Carousel & Weak-Side Switch Evaluation
    best_sc = -1e9
    best_pass = None
    for m in mates:
        for ox, oy in ((0.0, 0.0), (2.5, 0.0), (0.0, 2.8), (0.0, -2.8)):
            pt = (m[0] + ox, m[1] + oy)
            if abs(pt[0]) > 50.0 or abs(pt[1]) > 31.0 or pt[0] > off_x - 0.6:
                continue
            if pt[0] < -28.0 and abs(pt[1]) < 18.0:
                continue
            dist = _dist(c, pt)
            if dist < 3.2 or dist > 28.0:
                continue
            n = _pass_steps(dist)
            if _dist(m, pt) > 0.90 * (n - 1) + 0.8:
                continue
            lane = min((_seg_dist(o, c, pt) for o in opps), default=10.0)
            near_o = min((_dist(pt, o) for o in opps), default=20.0)
            if lane < 1.7 or near_o < 2.5:
                continue
            prog = (pt[0] - c[0]) / 45.0
            switch_bonus = 0.35 if (abs(pt[1] - c[1]) > 10.0 and near_o > 5.0 and prog >= -0.05) else 0.0
            sc = 1.8 * prog + 0.35 * min(8.0, near_o) + 1.5 * _xg(pt) + switch_bonus - (1.5 if pt[0] < c[0] - 2.0 else 0.0)
            if sc > best_sc:
                best_sc = sc
                best_pass = (pt, n)

    if best_pass is not None and best_sc > 0.75:
        Action.kick(agent, Vector2D(best_pass[0][0], best_pass[0][1]), best_pass[1], accept_late=12)
        return

    # 3. La Pausa controlled dribble into space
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

    # Positional Play Triangles & Far-Post Box Crashers when ball > 15m
    home_v = Tools.home_position(agent)
    hx, hy = home_v.x(), home_v.y()
    order = sorted(field, key=lambda f: (f[1][0], f[0]))
    if me == order[0][0]:
        Action.go_to_point(agent, Vector2D(_clamp(min(hx, ball[0] - 9.0), -45.0, 0.0), _clamp(hy * 0.65, -13.0, 13.0)),
                           max_dash_power=85.0)
        return
    off_x = wm.offside_line_x
    if ball[0] > 18.0 and me == order[-1][0]:
        # Far-post tap-in runner
        far_y = -4.5 if ball[1] >= 0.0 else 4.5
        tx = _clamp(min(off_x - 1.0, ball[0] + 5.0), 25.0, 48.0)
        Action.go_to_point(agent, Vector2D(tx, far_y), max_dash_power=95.0, dodge=True)
        return

    best_sc, best_pt = -1e9, (hx, hy)
    for r in (4.0, 7.5):
        for pt in Tools.points_around(home_v, r, 8):
            cand = (pt.x(), pt.y())
            if abs(cand[0]) > 50.0 or abs(cand[1]) > 31.0 or cand[0] > off_x - 1.0:
                continue
            near_o = min((_dist(cand, o) for o in opps), default=20.0)
            if near_o < 2.0:
                continue
            lane = min((_seg_dist(o, ball, cand) for o in opps), default=10.0)
            sc = min(8.0, near_o) * 0.6 + (1.4 if lane > 1.7 else 0.0) - abs(_dist(cand, ball) - 11.5) * 0.1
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
