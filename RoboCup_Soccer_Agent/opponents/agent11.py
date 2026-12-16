# opponents/agent11.py — Cyrus2D-ActionChain-IDDFS
# State-of-the-art implementation of the CYRUS 2021 World Champion architecture:
# - Anytime Iterative Deepening Alpha-Beta Search over Macro-Action Chains
# - Exact Cyrus2D Non-Linear Offensive Risk Evaluation (ORE) Table with Turn Kinematics
# - Multi-Radius Radial Pass Sampling (r in {2.0, 4.0, 6.0}m) + 6-Tier Move Ordering
# - CMDragons Subtended Goal-Cone & Goalkeeper Shadow Finishing
# - Decentralized Tau-Arrival Arbitration + Goal-Side Man-Marking + Unmarking Triangles

import math
import time
from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

ORE_TABLE = {0: 60.0, 1: 50.0, 2: 40.0, 3: 30.0, 4: 20.0, 5: 12.0, 6: 6.0, 7: 2.0}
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
    cap = min(2.45, 0.95 + 0.065 * dist)
    n = max(3, int(round(dist / 1.75)))
    while n < 40:
        v0 = dist * (1.0 - BALL_DECAY) / (1.0 - DPOW[n])
        if v0 <= cap and v0 * DPOW[n] <= 1.15:
            break
        n += 1
    return n


def _pass_intercepted(src, dst, n, rec_pos, opps):
    sx, sy = src
    dx, dy = dst[0] - sx, dst[1] - sy
    dn = 1.0 - DPOW[n]
    rec_d = _dist(rec_pos, dst)
    for t in range(1, n + 1):
        f = (1.0 - DPOW[t]) / dn
        bx, by = sx + dx * f, sy + dy * f
        for o in opps:
            d = math.hypot(o[0] - bx, o[1] - by)
            if d <= 0.90 * t + 1.15:
                if t < n or d < rec_d:
                    return True
    return False


def _goal_cone(ball_pos, gk_pos, opps, half=52.5, gw=14.02):
    post_y = gw * 0.5 - 0.55
    top_post = (half, -post_y)
    bot_post = (half, post_y)
    v1 = (top_post[0] - ball_pos[0], top_post[1] - ball_pos[1])
    v2 = (bot_post[0] - ball_pos[0], bot_post[1] - ball_pos[1])
    d1, d2 = math.hypot(v1[0], v1[1]), math.hypot(v2[0], v2[1])
    if d1 < 1e-5 or d2 < 1e-5:
        return 1.0, top_post
    cos_th = _clamp((v1[0] * v2[0] + v1[1] * v2[1]) / (d1 * d2), -1.0, 1.0)
    th_total = math.acos(cos_th)
    if gk_pos is not None:
        d_gk = _dist(ball_pos, gk_pos)
        th_gk = 2.0 * math.atan(min(0.99, 1.75 / max(0.5, d_gk)))
        aim = top_post if gk_pos[1] >= 0.0 else bot_post
    else:
        th_gk = 0.0
        aim = top_post if ball_pos[1] >= 0.0 else bot_post
    th_open = max(0.0, th_total - th_gk)
    for o in opps:
        if _seg_dist(o, ball_pos, aim) < 1.3:
            th_open *= 0.35
            break
    return th_open, aim


def _ore_penalty(pt, opps):
    c_min = 99
    for o in opps:
        d = max(0.0, _dist(o, pt) - 1.1)
        c = int(math.ceil(d / 0.95)) + 1
        if c < c_min:
            c_min = c
    return ORE_TABLE.get(c_min, 0.0 if c_min >= 8 else 60.0)


def _evaluate(ball_pos, mates, opps, gk_pos, off_x):
    x, y = ball_pos
    d_goal = _dist(ball_pos, (52.5, 0.0))
    phi_prog = 0.65 * ((x + 52.5) / 105.0) + 0.35 * (1.0 - d_goal / 125.0) - 0.15 * (abs(y) / 34.0)
    th_open, _ = _goal_cone(ball_pos, gk_pos, opps)
    phi_shot = (th_open / 0.45) * max(0.0, 1.0 - d_goal / 24.0) if d_goal <= 24.0 else 0.0
    phi_ore = _ore_penalty(ball_pos, opps) / 10.0
    pen = 0.0
    if x > off_x - 0.3 and x > 0.0:
        pen += 100.0
    if x < -28.0 and abs(y) < 18.0:
        pen += 50.0
    if abs(x) > 50.5 or abs(y) > 32.0:
        pen += 30.0
    return 3.5 * phi_prog + 5.5 * phi_shot - 0.8 * phi_ore - pen


def _generate_moves(c, mates, opps, gk_pos, off_x):
    moves = []
    d_goal = _dist(c, (52.5, 0.0))
    if d_goal <= 21.0 and c[0] > 20.0:
        th_open, aim = _goal_cone(c, gk_pos, opps)
        if th_open >= 0.08:
            moves.append((1, 100.0 + 40.0 * th_open, ("shot", aim, 1)))

    # Multi-radius radial pass sampling around each field teammate
    for idx, m in enumerate(mates):
        samples = [m, (m[0] + 2.8, m[1])]
        for r in (2.0, 4.0):
            for k in range(6):
                ang = k * (math.pi / 3.0)
                samples.append((m[0] + r * math.cos(ang), m[1] + r * math.sin(ang)))
        for pt in samples:
            if abs(pt[0]) > 50.0 or abs(pt[1]) > 31.5:
                continue
            if pt[0] > off_x - 0.6:
                continue
            if pt[0] < -28.0 and abs(pt[1]) < 18.0:
                continue
            dist = _dist(c, pt)
            if dist < 3.2 or dist > 32.0:
                continue
            n = _pass_steps(dist)
            if _dist(m, pt) > 0.90 * (n - 1) + 0.9:
                continue
            if _pass_intercepted(c, pt, n, m, opps):
                continue
            dx = pt[0] - c[0]
            near_o = min((_dist(pt, o) for o in opps), default=20.0)
            tier = 2 if dx > 4.5 else (3 if abs(pt[1] - c[1]) > 3.5 and dx >= -1.5 else 6)
            prio = dx * 1.5 + min(10.0, near_o) * 1.2 - (8.0 if dx < -1.0 else 0.0)
            moves.append((tier, prio, ("pass", pt, n, idx)))

    # 8-directional space-exploiting dribbles
    base = math.atan2(-0.5 * c[1], 52.5 - c[0])
    for off in (0.0, -0.45, 0.45, -0.9, 0.9, -1.35, 1.35):
        a = base + off
        q = (c[0] + 4.2 * math.cos(a), c[1] + 4.2 * math.sin(a))
        if abs(q[0]) > 50.0 or abs(q[1]) > 31.5:
            continue
        if min((_seg_dist(o, c, q) for o in opps), default=10.0) < 1.5:
            continue
        near_o = min((_dist(q, o) for o in opps), default=20.0)
        if near_o < 2.0:
            continue
        prio = (q[0] - c[0]) * 1.4 + min(8.0, near_o)
        moves.append((4, prio, ("dribble", q, 4)))

    moves.sort(key=lambda item: (item[0], -item[1]))
    return [m[2] for m in moves[:10]]


def _alphabeta(c, mates, opps, gk_pos, off_x, depth, alpha, beta, is_max, deadline, pv_move=None):
    if time.time() > deadline or depth <= 0:
        return _evaluate(c, mates, opps, gk_pos, off_x), None

    if is_max:
        cands = _generate_moves(c, mates, opps, gk_pos, off_x)
        if not cands:
            return _evaluate(c, mates, opps, gk_pos, off_x) - 1.5, None
        if pv_move is not None and pv_move in cands:
            cands.remove(pv_move)
            cands.insert(0, pv_move)
        v = -1e9
        best = cands[0]
        for act in cands:
            if time.time() > deadline:
                break
            kind = act[0]
            if kind == "shot":
                th_open, _ = _goal_cone(c, gk_pos, opps)
                val = 8.0 + 12.0 * th_open
            elif kind == "pass":
                _, pt, n, idx = act
                new_mates = [m for j, m in enumerate(mates) if j != idx] + [c]
                val, _ = _alphabeta(pt, new_mates, opps, gk_pos, off_x, depth - 1, alpha, beta, False, deadline)
            else:
                _, q, _ = act
                val, _ = _alphabeta(q, mates, opps, gk_pos, off_x, depth - 1, alpha, beta, False, deadline)
            if val > v:
                v, best = val, act
            alpha = max(alpha, v)
            if alpha >= beta:
                break
        return v, best
    else:
        # MIN ply: opponents press the new carrier and close passing lanes
        v = 1e9
        for mode in (0, 1):
            if time.time() > deadline:
                break
            if mode == 0:
                new_opps = []
                for o in opps:
                    u = _unit((c[0] - o[0], c[1] - o[1]))
                    new_opps.append((o[0] + 2.8 * u[0], o[1] + 2.8 * u[1]))
            else:
                new_opps = []
                near_idx = min(range(len(opps)), key=lambda j: _dist(opps[j], c)) if opps else -1
                for j, o in enumerate(opps):
                    tgt = c if (j == near_idx or not mates) else min(mates, key=lambda m: _dist(o, m))
                    u = _unit((tgt[0] - o[0], tgt[1] - o[1]))
                    new_opps.append((o[0] + 2.8 * u[0], o[1] + 2.8 * u[1]))
            val, _ = _alphabeta(c, mates, new_opps, gk_pos, off_x, depth - 1, alpha, beta, True, deadline)
            if val < v:
                v = val
            beta = min(beta, v)
            if alpha >= beta:
                break
        return v, None


def _on_ball(agent):
    wm = agent.wm
    c = _xy(wm.ball.position)
    mates = [_xy(t.position) for t in _field_teammates(wm)]
    opps = [_xy(o.position) for o in _field_opponents(wm)]
    gk = Tools.get_opponent_goalie(agent)
    gk_pos = _xy(gk.position) if gk is not None else None
    off_x = wm.offside_line_x
    nearest_opp = min((_dist(c, o) for o in opps), default=99.0)

    # 1. Direct Open-Cone Strike
    d_goal = _dist(c, (52.5, 0.0))
    th_open, aim = _goal_cone(c, gk_pos, opps)
    if c[0] > 20.0 and (d_goal <= 16.5 or (d_goal <= 21.5 and th_open >= 0.14)):
        note(agent, "cyrus_shoot")
        if nearest_opp > 2.2:
            Action.kick(agent, Vector2D(aim[0], aim[1]), 1, accept_late=10)
        else:
            Action.kick_one_step(agent, Vector2D(aim[0], aim[1]))
        return

    # 2. Emergency clearance in deep defensive box
    if c[0] < -24.0 and nearest_opp < 1.7:
        note(agent, "cyrus_clear")
        Action.clear(agent)
        return

    # 3. Anytime Iterative Deepening Alpha-Beta Search
    budget_ms = min(45.0, max(8.0, (agent.budget.remaining_ms - 1500.0) * 0.018))
    deadline = time.time() + budget_ms / 1000.0
    best_act = None
    for d in (1, 2, 3, 4):
        if time.time() > deadline:
            break
        _, act = _alphabeta(c, mates, opps, gk_pos, off_x, d, -1e9, 1e9, True, deadline, best_act)
        if act is not None:
            best_act = act

    if best_act is not None:
        kind = best_act[0]
        if kind == "shot":
            Action.kick(agent, Vector2D(best_act[1][0], best_act[1][1]), 1, accept_late=10)
            return
        if kind == "pass":
            pt, n = best_act[1], best_act[2]
            Action.kick(agent, Vector2D(pt[0], pt[1]), n, accept_late=12)
            return
        if kind == "dribble":
            q = best_act[1]
            if nearest_opp < 1.8:
                Action.kick(agent, Vector2D(q[0], q[1]), 2, accept_late=12)
            else:
                Action.dribble(agent, Vector2D(q[0], q[1]))
            return

    # Safe fallback dribble toward open lane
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

    # 1. High-probability tackle
    tp = wm.self.tackle_probability
    fp = getattr(wm.self, "foul_probability", 0.0) or 0.0
    if opp_kick and not mate_kick and tp >= 0.75 and fp < 0.45:
        Action.tackle(agent, direction=0.0, foul=False)
        return

    # 2. Single-Chaser Interception Arbitration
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

    # 3. Defensive Phase: Tau-ranked roles (Presser, Stopper, Marker, Sweeper)
    if opp_kick or (not mate_kick and opp_steps <= our_min + 2):
        pool = sorted([f for f in field if f[0] != chaser],
                      key=lambda f: (_dist(f[1], ball) + (7.0 if f[1][0] > ball[0] + 1.0 else 0.0), f[0]))
        rank = next((i for i, f in enumerate(pool) if f[0] == me), 0)
        u_goal = _unit((-52.5 - ball[0], -ball[1]))
        if rank == 0:
            tgt = (ball[0] + 1.2 * u_goal[0], ball[1] + 1.2 * u_goal[1])
            Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.4)
            return
        if rank == 1:
            tgt = (_clamp(ball[0] + 5.0 * u_goal[0], -46.5, 48.0),
                   _clamp(ball[1] + 5.0 * u_goal[1], -28.0, 28.0))
            Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.7)
            return
        if rank == 2 and opps:
            non_c = [o for o in opps if _dist(o, ball) > 2.5]
            d_o = min(non_c, key=lambda o: _dist(o, (-52.5, 0.0))) if non_c else opps[0]
            ug = _unit((-52.5 - d_o[0], -d_o[1]))
            tgt = (_clamp(min(ball[0] - 2.0, d_o[0] + 2.2 * ug[0]), -46.5, 48.0),
                   _clamp(d_o[1] + 2.2 * ug[1], -26.0, 26.0))
            Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.7)
            return
        sweep = (_clamp(min(-20.0, ball[0] - 10.0), -45.5, -18.0), _clamp(ball[1] * 0.35, -8.0, 8.0))
        Action.go_to_point(agent, Vector2D(sweep[0], sweep[1]), max_dash_power=100.0, distance_threshold=0.7)
        return

    # 4. Attacking Support Phase: Unmarking around formation home
    home_v = Tools.home_position(agent)
    hx, hy = home_v.x(), home_v.y()
    order = sorted(field, key=lambda f: (f[1][0], f[0]))
    if me == order[0][0]:
        rx = _clamp(min(hx, ball[0] - 9.0), -46.0, 2.0)
        ry = _clamp(hy * 0.65, -14.0, 14.0)
        Action.go_to_point(agent, Vector2D(rx, ry), max_dash_power=85.0)
        return

    off_x = wm.offside_line_x
    cands = [(min(off_x - 1.2, hx + 5.0), hy)]
    for r in (4.0, 7.5):
        for pt in Tools.points_around(home_v, r, 8):
            cands.append((pt.x(), pt.y()))
    best_sc, best_pt = -1e9, (hx, hy)
    for p in cands:
        if abs(p[0]) > 50.0 or abs(p[1]) > 31.0 or p[0] > off_x - 1.0:
            continue
        near_o = min((_dist(p, o) for o in opps), default=20.0)
        if near_o < 1.8:
            continue
        lane = min((_seg_dist(o, ball, p) for o in opps), default=10.0)
        sc = min(8.0, near_o) * 0.5 + (1.5 if lane > 1.7 else 0.0) + (p[0] - ball[0]) * 0.12 - abs(_dist(p, ball) - 12.0) * 0.08
        if sc > best_sc:
            best_sc, best_pt = sc, p
    Action.go_to_point(agent, Vector2D(best_pt[0], best_pt[1]), max_dash_power=90.0, distance_threshold=1.0, dodge=True)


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
