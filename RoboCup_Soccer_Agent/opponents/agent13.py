# opponents/agent13.py — WrightEagle-MAXQ-DefNet
# WrightEagle (USTC Multi-Time World Champion) Architecture:
# - MAXQ Hierarchical Value Decomposition: V(root, s) = V(macro, s) + C(root, s, macro)
# - Exact Ball-Decay (0.94^t) Reachable-State Kinematic Pruning
# - WrightEagle Probability-Density Defensive Net with Minimum-Cost Role Matching

import itertools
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


def _reachable_safety(src, dst, n, rec_pos, opps):
    """WrightEagle Reachable-State Check: returns margin (in cycles) by which
    the pass beats all opponents along the entire ball decay trajectory."""
    sx, sy = src
    dx, dy = dst[0] - sx, dst[1] - sy
    dn = 1.0 - DPOW[n]
    rec_d = _dist(rec_pos, dst)
    min_margin = 99.0
    for t in range(1, n + 1):
        f = (1.0 - DPOW[t]) / dn
        bx, by = sx + dx * f, sy + dy * f
        for o in opps:
            d = math.hypot(o[0] - bx, o[1] - by)
            opp_t = max(0.0, d - 1.1) / 0.92
            margin = opp_t - t
            if t == n and d >= rec_d + 0.5:
                margin = max(margin, 1.5)
            if margin < min_margin:
                min_margin = margin
    return min_margin


def _completion_value(pt, mates, opps, gk_pos):
    """MAXQ Completion Function C(root, s', a): downstream value of state pt."""
    d_goal = _dist(pt, (52.5, 0.0))
    prog = 0.65 * ((pt[0] + 52.5) / 105.0) + 0.35 * (1.0 - d_goal / 120.0)
    near_o = min((_dist(pt, o) for o in opps), default=20.0)
    safety = min(1.0, near_o / 8.0)
    # Downstream 1-step continuation (best next pass or shot from pt)
    next_best = 0.0
    if d_goal <= 20.0:
        next_best = 1.8 * (1.0 - d_goal / 24.0)
    for m in mates:
        if m[0] > pt[0] + 3.0 and _dist(m, pt) < 26.0:
            m_clear = min((_dist(m, o) for o in opps), default=20.0)
            if m_clear > 3.0:
                next_best = max(next_best, 0.45 * ((m[0] + 52.5) / 105.0))
    return 3.2 * prog + 1.5 * safety + next_best


def _on_ball(agent):
    wm = agent.wm
    c = _xy(wm.ball.position)
    mates = [_xy(t.position) for t in _field_teammates(wm)]
    opps = [_xy(o.position) for o in _field_opponents(wm)]
    gk = Tools.get_opponent_goalie(agent)
    gk_pos = _xy(gk.position) if gk is not None else None
    off_x = wm.offside_line_x
    nearest_opp = min((_dist(c, o) for o in opps), default=99.0)

    # 1. MAXQ Shoot Subtask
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

    # 2. MAXQ Pass & Dribble Subtask Evaluation: Q(s, a) = V(a, s) + C(root, s, a)
    best_q = -1e9
    best_act = None

    for i, m in enumerate(mates):
        cands = [m, (m[0] + 2.8, m[1]), (m[0] + 2.0, m[1] + 2.5), (m[0] + 2.0, m[1] - 2.5)]
        for pt in cands:
            if abs(pt[0]) > 50.0 or abs(pt[1]) > 31.0 or pt[0] > off_x - 0.6:
                continue
            if pt[0] < -28.0 and abs(pt[1]) < 18.0:
                continue
            dist = _dist(c, pt)
            if dist < 3.2 or dist > 32.0:
                continue
            n = _pass_steps(dist)
            if _dist(m, pt) > 0.90 * (n - 1) + 0.8:
                continue
            margin = _reachable_safety(c, pt, n, m, opps)
            if margin < 0.2:
                continue  # Reachable-state pruning!
            v_subtask = min(1.5, margin * 0.45) - (1.2 if pt[0] < c[0] - 1.5 else 0.0)
            other_mates = [mm for j, mm in enumerate(mates) if j != i]
            c_subtask = _completion_value(pt, other_mates, opps, gk_pos)
            q_val = v_subtask + c_subtask
            if q_val > best_q:
                best_q = q_val
                best_act = ("pass", pt, n)

    base = math.atan2(-0.5 * c[1], 52.5 - c[0])
    for off in (0.0, -0.4, 0.4, -0.85, 0.85):
        a = base + off
        q = (c[0] + 4.3 * math.cos(a), c[1] + 4.3 * math.sin(a))
        if abs(q[0]) > 50.0 or abs(q[1]) > 31.0:
            continue
        lane = min((_seg_dist(o, c, q) for o in opps), default=10.0)
        near_o = min((_dist(q, o) for o in opps), default=20.0)
        if lane < 1.5 or near_o < 2.2:
            continue
        v_subtask = min(1.2, (near_o - 2.0) * 0.3)
        c_subtask = _completion_value(q, mates, opps, gk_pos)
        q_val = v_subtask + c_subtask
        if q_val > best_q:
            best_q = q_val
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

    # WrightEagle Defensive Net with Minimum-Cost Role Assignment
    if opp_kick or (not mate_kick and opp_steps <= our_min + 2):
        pool = sorted([f for f in field if f[0] != chaser],
                      key=lambda f: (_dist(f[1], ball) + (8.0 if f[1][0] > ball[0] + 1.0 else 0.0), f[0]))
        presser_u = pool[0][0] if pool else None
        u_goal = _unit((-52.5 - ball[0], -ball[1]))
        if presser_u == me:
            tgt = (ball[0] + 1.15 * u_goal[0], ball[1] + 1.15 * u_goal[1])
            Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.4)
            return

        others = [f for f in pool if f[0] != presser_u]
        # Build Defensive Net nodes weighted by opponent threat density
        net_nodes = [
            (_clamp(ball[0] + 4.8 * u_goal[0], -46.5, 48.0), _clamp(ball[1] + 4.8 * u_goal[1], -26.0, 26.0)),
            (_clamp(min(-20.0, ball[0] + 10.0 * u_goal[0]), -45.5, -18.0), _clamp(ball[1] * 0.35, -7.5, 7.5)),
        ]
        non_c = sorted([o for o in opps if _dist(o, ball) > 2.5], key=lambda o: _dist(o, (-52.5, 0.0)))
        if non_c:
            d_o = non_c[0]
            ug = _unit((-52.5 - d_o[0], -d_o[1]))
            net_nodes.append((_clamp(min(ball[0] - 2.0, d_o[0] + 2.2 * ug[0]), -46.5, 48.0),
                              _clamp(d_o[1] + 2.2 * ug[1], -24.0, 24.0)))
        else:
            net_nodes.append((_clamp(ball[0] - 6.5, -46.0, 40.0), _clamp(-ball[1] * 0.4, -12.0, 12.0)))

        net_nodes = net_nodes[:len(others)]
        best_cost, best_perm = 1e9, ()
        for perm in itertools.permutations(others, len(net_nodes)):
            cost = sum(_dist(perm[j][1], net_nodes[j]) for j in range(len(net_nodes)))
            if cost < best_cost:
                best_cost, best_perm = cost, perm
        assigned = {best_perm[j][0]: net_nodes[j] for j in range(len(net_nodes))}
        tgt = assigned.get(me, net_nodes[0] if net_nodes else (-30.0, 0.0))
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
    tx = _clamp(min(off_x - 1.2, max(hx + 5.0, ball[0] + 7.0)), -45.0, 49.0)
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
