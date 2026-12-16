# opponents/agent12.py — MCTS-UCT-PlayoutEngine
# True Monte Carlo Tree Search (MCTS) with UCB1 Selection & Domain Rollouts:
# - UCB1 Tree Policy: Q(s,a)/N(s,a) + C * sqrt(ln N(s) / N(s,a))
# - Progressive Expansion over Discretized Shot / Pass / Dribble Actions
# - 2-Step Kinematic Playout Rollouts with Ball Decay (0.94^t) & Opponent Pursuit
# - CMDragons Subtended Cone Sniper + Goal-Protection Bisector Defense

import math
import random
import time
from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

BALL_DECAY = 0.94
DPOW = [BALL_DECAY ** k for k in range(60)]
RNG = random.Random(33302)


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


def _calc_goal_cone(ball_pos, gk_pos, opps):
    top_post = (52.5, -6.4)
    bot_post = (52.5, 6.4)
    v1 = (top_post[0] - ball_pos[0], top_post[1] - ball_pos[1])
    v2 = (bot_post[0] - ball_pos[0], bot_post[1] - ball_pos[1])
    d1, d2 = math.hypot(v1[0], v1[1]), math.hypot(v2[0], v2[1])
    if d1 < 1e-5 or d2 < 1e-5:
        return 1.0, top_post
    cos_th = _clamp((v1[0] * v2[0] + v1[1] * v2[1]) / (d1 * d2), -1.0, 1.0)
    th_total = math.acos(cos_th)
    if gk_pos is not None:
        d_gk = _dist(ball_pos, gk_pos)
        th_gk = 2.0 * math.atan(min(0.99, 1.8 / max(0.5, d_gk)))
        aim = top_post if _dist(gk_pos, top_post) > _dist(gk_pos, bot_post) else bot_post
    else:
        th_gk = 0.0
        aim = top_post if ball_pos[1] >= 0.0 else bot_post
    th_open = max(0.0, th_total - th_gk)
    for o in opps:
        if _seg_dist(o, ball_pos, aim) < 1.3:
            th_open *= 0.3
            break
    return th_open, aim


def _candidate_actions(c, mates, opps, gk_pos, off_x):
    acts = []
    d_goal = _dist(c, (52.5, 0.0))
    if d_goal <= 21.5 and c[0] > 18.0:
        th_open, aim = _calc_goal_cone(c, gk_pos, opps)
        if th_open > 0.06:
            acts.append(("shot", aim, 1, 0.9 + th_open))

    for i, m in enumerate(mates):
        pts = [m, (m[0] + 2.5, m[1]), (m[0] + 2.0, m[1] + 2.5), (m[0] + 2.0, m[1] - 2.5)]
        for pt in pts:
            if abs(pt[0]) > 50.0 or abs(pt[1]) > 31.0 or pt[0] > off_x - 0.6:
                continue
            if pt[0] < -28.0 and abs(pt[1]) < 18.0:
                continue
            dist = _dist(c, pt)
            if dist < 3.0 or dist > 30.0:
                continue
            n = _pass_steps(dist)
            if _dist(m, pt) > 0.90 * (n - 1) + 0.8:
                continue
            if min((_seg_dist(o, c, pt) for o in opps), default=10.0) < 1.6:
                continue
            near_o = min((_dist(pt, o) for o in opps), default=20.0)
            if near_o < 2.2:
                continue
            prior = (pt[0] - c[0]) / 45.0 + min(8.0, near_o) / 10.0
            acts.append(("pass", pt, n, prior, i))

    base = math.atan2(-0.5 * c[1], 52.5 - c[0])
    for off in (0.0, -0.45, 0.45, -0.9, 0.9):
        a = base + off
        q = (c[0] + 4.2 * math.cos(a), c[1] + 4.2 * math.sin(a))
        if abs(q[0]) > 50.0 or abs(q[1]) > 31.0:
            continue
        near_o = min((_dist(q, o) for o in opps), default=20.0)
        if near_o < 2.0 or min((_seg_dist(o, c, q) for o in opps), default=10.0) < 1.4:
            continue
        prior = (q[0] - c[0]) / 35.0 + min(7.0, near_o) / 12.0
        acts.append(("dribble", q, 4, prior))

    acts.sort(key=lambda x: -x[3])
    return acts[:10]


def _rollout_value(c, mates, opps, gk_pos, off_x):
    """2-step stochastic playout rollout returning normalized utility in [0, 1]."""
    cur_c = c
    cur_opps = list(opps)
    for _ in range(2):
        d_goal = _dist(cur_c, (52.5, 0.0))
        if d_goal <= 18.0:
            th_open, _ = _calc_goal_cone(cur_c, gk_pos, cur_opps)
            if th_open > 0.08:
                return _clamp(0.75 + 0.5 * th_open, 0.0, 1.0)
        # Opponents close down carrier
        cur_opps = [
            (o[0] + 2.2 * _unit((cur_c[0] - o[0], cur_c[1] - o[1]))[0],
             o[1] + 2.2 * _unit((cur_c[0] - o[0], cur_c[1] - o[1]))[1])
            for o in cur_opps
        ]
        near_o = min((_dist(cur_c, o) for o in cur_opps), default=20.0)
        if near_o < 1.3:
            return _clamp(0.15 * ((cur_c[0] + 52.5) / 105.0), 0.0, 1.0)
        # Sample next transition toward goal or open teammate
        ang = math.atan2(-0.5 * cur_c[1], 52.5 - cur_c[0]) + RNG.uniform(-0.4, 0.4)
        nx, ny = _clamp(cur_c[0] + 4.0 * math.cos(ang), -50.0, 50.0), _clamp(cur_c[1] + 4.0 * math.sin(ang), -31.0, 31.0)
        cur_c = (nx, ny)

    d_goal = _dist(cur_c, (52.5, 0.0))
    near_o = min((_dist(cur_c, o) for o in cur_opps), default=20.0)
    th_open, _ = _calc_goal_cone(cur_c, gk_pos, cur_opps)
    u = (0.50 * ((cur_c[0] + 52.5) / 105.0)
         + 0.25 * (1.0 - d_goal / 115.0)
         + 0.15 * min(1.0, near_o / 7.0)
         + 0.25 * min(1.0, th_open / 0.35))
    return _clamp(u, 0.0, 1.0)


def _mcts_uct_search(c, mates, opps, gk_pos, off_x, deadline):
    cands = _candidate_actions(c, mates, opps, gk_pos, off_x)
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]

    k = len(cands)
    visits = [0] * k
    totals = [0.0] * k
    total_n = 0
    c_puct = 0.85

    while time.time() < deadline and total_n < 90:
        # 1. Selection + Expansion via UCB1
        best_idx = 0
        if total_n < k:
            best_idx = total_n
        else:
            best_ucb = -1e9
            log_n = math.log(total_n + 1)
            for i in range(k):
                q_val = totals[i] / visits[i]
                ucb = q_val + c_puct * math.sqrt(log_n / visits[i]) + 0.05 * cands[i][3]
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_idx = i

        act = cands[best_idx]
        kind = act[0]
        # 2. Simulation (Playout Rollout)
        if kind == "shot":
            th_open, _ = _calc_goal_cone(c, gk_pos, opps)
            reward = _clamp(0.80 + 0.4 * th_open, 0.0, 1.0)
        elif kind == "pass":
            _, pt, n, _, idx = act
            # Advance opponents during pass flight n
            sim_opps = [
                (o[0] + min(0.85 * n, _dist(o, pt)) * _unit((pt[0] - o[0], pt[1] - o[1]))[0],
                 o[1] + min(0.85 * n, _dist(o, pt)) * _unit((pt[0] - o[0], pt[1] - o[1]))[1])
                for o in opps
            ]
            if min((_dist(pt, o) for o in sim_opps), default=20.0) < 1.2:
                reward = 0.12 * ((pt[0] + 52.5) / 105.0)
            else:
                new_mates = [m for j, m in enumerate(mates) if j != idx] + [c]
                reward = _rollout_value(pt, new_mates, sim_opps, gk_pos, off_x)
        else:
            _, q, n, _ = act
            sim_opps = [
                (o[0] + min(0.85 * n, _dist(o, q)) * _unit((q[0] - o[0], q[1] - o[1]))[0],
                 o[1] + min(0.85 * n, _dist(o, q)) * _unit((q[0] - o[0], q[1] - o[1]))[1])
                for o in opps
            ]
            if min((_dist(q, o) for o in sim_opps), default=20.0) < 1.2:
                reward = 0.10 * ((q[0] + 52.5) / 105.0)
            else:
                reward = _rollout_value(q, mates, sim_opps, gk_pos, off_x)

        # 3. Backpropagation
        visits[best_idx] += 1
        totals[best_idx] += reward
        total_n += 1

    best_i = max(range(k), key=lambda i: (totals[i] / max(1, visits[i]), visits[i]))
    return cands[best_i]


def _on_ball(agent):
    wm = agent.wm
    c = _xy(wm.ball.position)
    mates = [_xy(t.position) for t in _field_teammates(wm)]
    opps = [_xy(o.position) for o in _field_opponents(wm)]
    gk = Tools.get_opponent_goalie(agent)
    gk_pos = _xy(gk.position) if gk is not None else None
    off_x = wm.offside_line_x
    nearest_opp = min((_dist(c, o) for o in opps), default=99.0)

    # 1. CMDragons Sniper Finish
    d_goal = _dist(c, (52.5, 0.0))
    th_open, aim = _calc_goal_cone(c, gk_pos, opps)
    if c[0] > 20.0 and (d_goal <= 16.5 or (d_goal <= 22.0 and th_open >= 0.12)):
        note(agent, "mcts_sniper")
        if nearest_opp > 2.2:
            Action.kick(agent, Vector2D(aim[0], aim[1]), 1, accept_late=10)
        else:
            Action.kick_one_step(agent, Vector2D(aim[0], aim[1]))
        return

    if c[0] < -24.0 and nearest_opp < 1.7:
        Action.clear(agent)
        return

    # 2. MCTS-UCT Search
    budget_ms = min(40.0, max(8.0, (agent.budget.remaining_ms - 1500.0) * 0.016))
    best_act = _mcts_uct_search(c, mates, opps, gk_pos, off_x, time.time() + budget_ms / 1000.0)
    if best_act is not None:
        kind = best_act[0]
        if kind == "shot":
            Action.kick(agent, Vector2D(best_act[1][0], best_act[1][1]), 1, accept_late=10)
            return
        if kind == "pass":
            Action.kick(agent, Vector2D(best_act[1][0], best_act[1][1]), best_act[2], accept_late=12)
            return
        if kind == "dribble":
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

    # CMDragons Angular Bisector Goal-Protection Defense
    if opp_kick or (not mate_kick and opp_steps <= our_min + 2):
        pool = sorted([f for f in field if f[0] != chaser],
                      key=lambda f: (_dist(f[1], ball) + (7.0 if f[1][0] > ball[0] + 1.0 else 0.0), f[0]))
        rank = next((i for i, f in enumerate(pool) if f[0] == me), 0)
        u_goal = _unit((-52.5 - ball[0], -ball[1]))
        if rank == 0:
            tgt = (ball[0] + 1.15 * u_goal[0], ball[1] + 1.15 * u_goal[1])
        elif rank == 1:
            # Near-bisector stopper
            tgt = (_clamp(ball[0] + 4.6 * u_goal[0], -46.5, 48.0),
                   _clamp(ball[1] + 4.6 * u_goal[1], -26.0, 26.0))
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

    # Box-crashing attacking support
    home_v = Tools.home_position(agent)
    hx, hy = home_v.x(), home_v.y()
    order = sorted(field, key=lambda f: (f[1][0], f[0]))
    if me == order[0][0]:
        Action.go_to_point(agent, Vector2D(_clamp(min(hx, ball[0] - 9.0), -45.0, 0.0), _clamp(hy * 0.6, -12.0, 12.0)),
                           max_dash_power=85.0)
        return
    off_x = wm.offside_line_x
    tx = _clamp(min(off_x - 1.2, max(hx + 6.0, ball[0] + 8.0)), -45.0, 49.0)
    ty = _clamp(hy * 0.8, -26.0, 26.0)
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
