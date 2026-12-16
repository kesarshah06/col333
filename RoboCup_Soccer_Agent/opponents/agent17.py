# opponents/agent17.py — CoverShadow-NegamaxPVS
# Principal Variation Search (Negascout) + Geometric Cover-Shadow Fortress:
# - Negamax with Principal Variation Zero-Window Probes (alpha, alpha + eps)
# - Exact Angular Cover-Shadow Cone Modeling: theta_shadow = 2 * arcsin(R_reach / d)
# - Defensive Cover-Shadow Ray Severance on Opponent Passing Corridors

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
    cap = min(2.40, 0.95 + 0.065 * dist)
    n = max(3, int(round(dist / 1.7)))
    while n < 40:
        v0 = dist * (1.0 - BALL_DECAY) / (1.0 - DPOW[n])
        if v0 <= cap and v0 * DPOW[n] <= 1.12:
            break
        n += 1
    return n


def _in_cover_shadow(src, dst, opps, r_reach=1.45):
    """True if dst lies inside the angular cover shadow cast by any opponent."""
    vx, vy = dst[0] - src[0], dst[1] - src[1]
    d_pass = math.hypot(vx, vy)
    if d_pass < 1e-6:
        return True
    ang_pass = math.atan2(vy, vx)
    for o in opps:
        ox, oy = o[0] - src[0], o[1] - src[1]
        d_opp = math.hypot(ox, oy)
        if d_opp < 0.5:
            return True
        if d_opp > d_pass + 1.5:
            continue
        half_shadow = math.asin(min(0.99, r_reach / max(r_reach + 0.05, d_opp)))
        ang_opp = math.atan2(oy, ox)
        diff = abs((ang_pass - ang_opp + math.pi) % (2.0 * math.pi) - math.pi)
        if diff <= half_shadow + 0.06:
            return True
    return False


def _eval(c, mates, opps, gk_pos):
    d_goal = _dist(c, (52.5, 0.0))
    prog = 0.65 * ((c[0] + 52.5) / 105.0) + 0.35 * (1.0 - d_goal / 120.0) - 0.15 * (abs(c[1]) / 34.0)
    near_o = min((_dist(c, o) for o in opps), default=20.0)
    press_pen = max(0.0, 4.0 - near_o) * 0.45
    unshadowed = sum(1 for m in mates if not _in_cover_shadow(c, m, opps))
    return 3.2 * prog - press_pen + 0.25 * unshadowed


def _pvs_search(c, mates, opps, gk_pos, off_x, depth, alpha, beta, color, deadline):
    if depth <= 0 or time.time() > deadline:
        return color * _eval(c, mates, opps, gk_pos), None

    if color == 1:
        cands = []
        for i, m in enumerate(mates):
            for pt in (m, (m[0] + 2.8, m[1]), (m[0] + 1.8, m[1] + 2.6), (m[0] + 1.8, m[1] - 2.6)):
                if abs(pt[0]) > 50.0 or abs(pt[1]) > 31.0 or pt[0] > off_x - 0.6:
                    continue
                if pt[0] < -28.0 and abs(pt[1]) < 18.0:
                    continue
                dist = _dist(c, pt)
                if dist < 3.2 or dist > 31.0:
                    continue
                if _in_cover_shadow(c, pt, opps):
                    continue
                n = _pass_steps(dist)
                if _dist(m, pt) > 0.90 * (n - 1) + 0.8:
                    continue
                near_o = min((_dist(pt, o) for o in opps), default=20.0)
                if near_o < 2.2:
                    continue
                sc = (pt[0] - c[0]) * 1.4 + min(8.0, near_o) - (6.0 if pt[0] < c[0] - 1.5 else 0.0)
                cands.append((sc, ("pass", pt, n, i)))

        base = math.atan2(-0.5 * c[1], 52.5 - c[0])
        for off in (0.0, -0.45, 0.45, -0.9, 0.9):
            a = base + off
            q = (c[0] + 4.2 * math.cos(a), c[1] + 4.2 * math.sin(a))
            if abs(q[0]) <= 50.0 and abs(q[1]) <= 31.0 and not _in_cover_shadow(c, q, opps, 1.3):
                near_o = min((_dist(q, o) for o in opps), default=20.0)
                if near_o >= 2.1:
                    cands.append(((q[0] - c[0]) * 1.2 + min(7.0, near_o), ("dribble", q, 4, -1)))

        cands.sort(key=lambda x: -x[0])
        moves = [m[1] for m in cands[:8]]
        if not moves:
            return _eval(c, mates, opps, gk_pos) - 1.2, None

        best_act = moves[0]
        best_val = -1e9
        for i, act in enumerate(moves):
            if time.time() > deadline:
                break
            kind, pt, n, idx = act
            new_mates = ([m for j, m in enumerate(mates) if j != idx] + [c]) if kind == "pass" else mates
            if i == 0:
                val, _ = _pvs_search(pt, new_mates, opps, gk_pos, off_x, depth - 1, -beta, -alpha, -1, deadline)
                val = -val
            else:
                # Zero-window probe
                val, _ = _pvs_search(pt, new_mates, opps, gk_pos, off_x, depth - 1, -alpha - 0.05, -alpha, -1, deadline)
                val = -val
                if alpha < val < beta:
                    val, _ = _pvs_search(pt, new_mates, opps, gk_pos, off_x, depth - 1, -beta, -val, -1, deadline)
                    val = -val
            if val > best_val:
                best_val, best_act = val, act
            alpha = max(alpha, val)
            if alpha >= beta:
                break
        return best_val, best_act
    else:
        # Opponent projects cover shadows onto carrier and nearest receiver
        new_opps = []
        near_j = min(range(len(opps)), key=lambda j: _dist(opps[j], c)) if opps else -1
        for j, o in enumerate(opps):
            if j == near_j or not mates:
                tgt = c
            else:
                m = min(mates, key=lambda mm: _dist(o, mm))
                u_cm = _unit((m[0] - c[0], m[1] - c[1]))
                tgt = (c[0] + 0.38 * _dist(c, m) * u_cm[0], c[1] + 0.38 * _dist(c, m) * u_cm[1])
            u = _unit((tgt[0] - o[0], tgt[1] - o[1]))
            new_opps.append((o[0] + 2.6 * u[0], o[1] + 2.6 * u[1]))
        val, _ = _pvs_search(c, mates, new_opps, gk_pos, off_x, depth - 1, -beta, -alpha, 1, deadline)
        return -val, None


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
    if c[0] > 20.0 and d_goal <= 19.5:
        aim_y = -5.6 if (gk_pos is not None and gk_pos[1] >= 0.0) else 5.6
        aim = (52.5, aim_y)
        if not _in_cover_shadow(c, aim, opps, 1.25) or d_goal <= 15.0:
            if nearest_opp > 2.2:
                Action.kick(agent, Vector2D(aim[0], aim[1]), 1, accept_late=10)
            else:
                Action.kick_one_step(agent, Vector2D(aim[0], aim[1]))
            return

    if c[0] < -24.0 and nearest_opp < 1.7:
        Action.clear(agent)
        return

    deadline = time.time() + 0.035
    _, best_act = _pvs_search(c, mates, opps, gk_pos, off_x, 3, -1e9, 1e9, 1, deadline)
    if best_act is not None:
        kind, pt, n, _ = best_act
        if kind == "pass":
            Action.kick(agent, Vector2D(pt[0], pt[1]), n, accept_late=12)
            return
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

    # Geometric Cover-Shadow Defense: sever passing rays at d_standoff = max(2.2, 0.38*d)
    if opp_kick or (not mate_kick and opp_steps <= our_min + 2):
        pool = sorted([f for f in field if f[0] != chaser],
                      key=lambda f: (_dist(f[1], ball) + (7.5 if f[1][0] > ball[0] + 1.0 else 0.0), f[0]))
        rank = next((i for i, f in enumerate(pool) if f[0] == me), 0)
        u_goal = _unit((-52.5 - ball[0], -ball[1]))
        if rank == 0:
            tgt = (ball[0] + 1.15 * u_goal[0], ball[1] + 1.15 * u_goal[1])
            Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.4)
            return
        if rank == 1:
            tgt = (_clamp(ball[0] + 4.8 * u_goal[0], -46.5, 48.0),
                   _clamp(ball[1] + 4.8 * u_goal[1], -26.0, 26.0))
            Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.6)
            return
        non_c = sorted([o for o in opps if _dist(o, ball) > 2.5], key=lambda o: _dist(o, (-52.5, 0.0)))
        if rank == 2 and non_c:
            recv = non_c[0]
            u_ray = _unit((recv[0] - ball[0], recv[1] - ball[1]))
            d_st = _clamp(0.40 * _dist(ball, recv), 2.5, 11.0)
            cs_x = _clamp(min(ball[0] - 1.5, ball[0] + d_st * u_ray[0]), -46.5, 48.0)
            cs_y = _clamp(ball[1] + d_st * u_ray[1], -25.0, 25.0)
            Action.go_to_point(agent, Vector2D(cs_x, cs_y), max_dash_power=100.0, distance_threshold=0.6)
            return
        sweep = (_clamp(min(-20.0, ball[0] - 9.5), -45.5, -18.0), _clamp(ball[1] * 0.35, -7.5, 7.5))
        Action.go_to_point(agent, Vector2D(sweep[0], sweep[1]), max_dash_power=100.0, distance_threshold=0.6)
        return

    # Unmark outside opponent cover shadows
    home_v = Tools.home_position(agent)
    hx, hy = home_v.x(), home_v.y()
    order = sorted(field, key=lambda f: (f[1][0], f[0]))
    if me == order[0][0]:
        Action.go_to_point(agent, Vector2D(_clamp(min(hx, ball[0] - 9.0), -45.0, 0.0), _clamp(hy * 0.65, -13.0, 13.0)),
                           max_dash_power=85.0)
        return
    off_x = wm.offside_line_x
    best_sc, best_pt = -1e9, (hx, hy)
    for r in (4.0, 8.0):
        for pt in Tools.points_around(home_v, r, 8):
            cand = (pt.x(), pt.y())
            if abs(cand[0]) > 50.0 or abs(cand[1]) > 31.0 or cand[0] > off_x - 1.0:
                continue
            if _in_cover_shadow(ball, cand, opps, 1.5):
                continue
            near_o = min((_dist(cand, o) for o in opps), default=20.0)
            sc = min(8.0, near_o) * 0.7 + (cand[0] - ball[0]) * 0.12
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
