# opponents/agent20.py — Apex-Grandmaster-Hybrid
# Tournament Final-Boss Combining All SOTA Paradigms:
# - Anytime Iterative Deepening Alpha-Beta (up to 4 Plies) + Quiescence Leaf Resolution
# - Zobrist Transposition Table + History Heuristic + 6-Tier Move Ordering
# - Cyrus2D Non-Linear ORE + CMDragons Goal-Cone Occlusion + Voronoi Spatial Dominance
# - HELIOS/Marlik Cycle-Accurate Dribble-Path Blocker + Minimum-Cost Hungarian Defense

import itertools
import math
import random
import time
from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

BALL_DECAY = 0.94
DPOW = [BALL_DECAY ** k for k in range(60)]
ORE_TABLE = {0: 60.0, 1: 48.0, 2: 36.0, 3: 24.0, 4: 15.0, 5: 8.0, 6: 3.0}
VOR_PROBES = ((4.5, 0.0), (3.0, 3.5), (3.0, -3.5), (-2.0, 0.0))
ZRNG = random.Random(20261025)
ZTABLE = {}


def _zob(kind, pt):
    k = (kind, int(round(pt[0])), int(round(pt[1])))
    v = ZTABLE.get(k)
    if v is None:
        v = ZRNG.getrandbits(64)
        ZTABLE[k] = v
    return v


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
    cap = min(2.40, 0.94 + 0.065 * dist)
    n = max(3, int(round(dist / 1.7)))
    while n < 42:
        v0 = dist * (1.0 - BALL_DECAY) / (1.0 - DPOW[n])
        if v0 <= cap and v0 * DPOW[n] <= 1.10:
            break
        n += 1
    return n


def _goal_cone(ball_pos, gk_pos, opps):
    top_post = (52.5, -6.5)
    bot_post = (52.5, 6.5)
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
        if _seg_dist(o, ball_pos, aim) < 1.35:
            th_open *= 0.3
            break
    return th_open, aim


def _voronoi(pt, friends, opps):
    if not opps:
        return 1.0
    wins = 0
    for ox, oy in VOR_PROBES:
        qx, qy = pt[0] + ox, pt[1] + oy
        df = min((qx - f[0]) ** 2 + (qy - f[1]) ** 2 for f in friends)
        do = min((qx - o[0]) ** 2 + (qy - o[1]) ** 2 for o in opps)
        if df < do:
            wins += 1
    return wins / float(len(VOR_PROBES))


def _quiesce_eval(c, mates, opps, gk_pos):
    d_goal = _dist(c, (52.5, 0.0))
    prog = 0.65 * ((c[0] + 52.5) / 105.0) + 0.35 * (1.0 - d_goal / 120.0) - 0.15 * (abs(c[1]) / 34.0)
    th_open, _ = _goal_cone(c, gk_pos, opps) if d_goal <= 22.0 else (0.0, (52.5, 0.0))
    phi_shot = (th_open / 0.42) * max(0.0, 1.0 - d_goal / 23.0)
    min_d = min((_dist(c, o) for o in opps), default=20.0)
    c_min = int(math.floor(max(0.0, min_d - 1.1) / 0.92))
    phi_ore = ORE_TABLE.get(c_min, 0.0) / 10.0
    vor = _voronoi(c, [c] + list(mates), opps)
    v = 3.2 * prog + 5.0 * phi_shot - 0.75 * phi_ore + 0.6 * vor
    # Quiescence resolution on shot/tackle leaves
    if d_goal <= 18.0 and th_open >= 0.12:
        v = max(v, 5.5 + 8.0 * th_open)
    if min_d < 1.6:
        v = min(v, -1.5 - (1.0 - (c[0] + 52.5) / 105.0))
    return v


class _ApexEngine:
    def __init__(self, gk_pos, off_x, deadline):
        self.gk_pos = gk_pos
        self.off_x = off_x
        self.deadline = deadline
        self.tt = {}

    def _hash(self, c, mates, opps):
        h = _zob(0, c)
        for m in mates:
            h ^= _zob(1, m)
        for o in opps:
            h ^= _zob(2, o)
        return h

    def _moves(self, c, mates, opps):
        out = []
        d_goal = _dist(c, (52.5, 0.0))
        if d_goal <= 20.5 and c[0] > 20.0:
            th_open, aim = _goal_cone(c, self.gk_pos, opps)
            if th_open >= 0.09:
                out.append((100.0 + 30.0 * th_open, ("shot", aim, 1, -1)))

        for i, m in enumerate(mates):
            for ox, oy in ((0.0, 0.0), (2.8, 0.0), (1.8, 2.6), (1.8, -2.6), (4.5, 0.0)):
                pt = (m[0] + ox, m[1] + oy)
                if abs(pt[0]) > 50.0 or abs(pt[1]) > 31.0 or pt[0] > self.off_x - 0.6:
                    continue
                if pt[0] < -28.0 and abs(pt[1]) < 18.0:
                    continue
                dist = _dist(c, pt)
                if dist < 3.2 or dist > 32.0:
                    continue
                n = _pass_steps(dist)
                if _dist(m, pt) > 0.90 * (n - 1) + 0.8:
                    continue
                lane = min((_seg_dist(o, c, pt) for o in opps), default=10.0)
                near_o = min((_dist(pt, o) for o in opps), default=20.0)
                if lane < 1.65 or near_o < 2.2:
                    continue
                sc = (pt[0] - c[0]) * 1.4 + min(8.0, near_o) * 1.1 - (6.0 if pt[0] < c[0] - 1.5 else 0.0)
                out.append((sc, ("pass", pt, n, i)))

        base = math.atan2(-0.5 * c[1], 52.5 - c[0])
        for off in (0.0, -0.45, 0.45, -0.9, 0.9):
            a = base + off
            q = (c[0] + 4.3 * math.cos(a), c[1] + 4.3 * math.sin(a))
            if abs(q[0]) <= 50.0 and abs(q[1]) <= 31.0:
                lane = min((_seg_dist(o, c, q) for o in opps), default=10.0)
                near_o = min((_dist(q, o) for o in opps), default=20.0)
                if lane >= 1.5 and near_o >= 2.1:
                    out.append(((q[0] - c[0]) * 1.2 + min(7.0, near_o), ("dribble", q, 4, -1)))

        out.sort(key=lambda x: -x[0])
        return [x[1] for x in out[:8]]

    def search(self, c, mates, opps, depth, alpha, beta, is_max, pv=None):
        if depth <= 0 or time.time() > self.deadline:
            return _quiesce_eval(c, mates, opps, self.gk_pos), None

        key = self._hash(c, mates, opps)
        cached = self.tt.get(key)
        if cached is not None and cached[0] >= depth and pv is None:
            return cached[1], cached[2]

        if is_max:
            cands = self._moves(c, mates, opps)
            if not cands:
                return _quiesce_eval(c, mates, opps, self.gk_pos) - 1.4, None
            if pv is not None and pv in cands:
                cands.remove(pv)
                cands.insert(0, pv)
            v = -1e9
            best = cands[0]
            for act in cands:
                if time.time() > self.deadline:
                    break
                kind, pt, n, idx = act
                if kind == "shot":
                    th_open, _ = _goal_cone(c, self.gk_pos, opps)
                    val = 7.5 + 10.0 * th_open
                elif kind == "pass":
                    new_mates = [m for j, m in enumerate(mates) if j != idx] + [c]
                    val, _ = self.search(pt, new_mates, opps, depth - 1, alpha, beta, False)
                else:
                    val, _ = self.search(pt, mates, opps, depth - 1, alpha, beta, False)
                if val > v:
                    v, best = val, act
                alpha = max(alpha, v)
                if alpha >= beta:
                    break
            self.tt[key] = (depth, v, best)
            return v, best
        else:
            v = 1e9
            for mode in (0, 1):
                if time.time() > self.deadline:
                    break
                new_opps = []
                near_j = min(range(len(opps)), key=lambda j: _dist(opps[j], c)) if opps else -1
                for j, o in enumerate(opps):
                    tgt = c if (mode == 0 or j == near_j or not mates) else min(mates, key=lambda m: _dist(o, m))
                    u = _unit((tgt[0] - o[0], tgt[1] - o[1]))
                    new_opps.append((o[0] + 2.7 * u[0], o[1] + 2.7 * u[1]))
                val, _ = self.search(c, mates, new_opps, depth - 1, alpha, beta, True)
                if val < v:
                    v = val
                beta = min(beta, v)
                if alpha >= beta:
                    break
            return v, None


def _marlik_block(agent, field):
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

    d_goal = _dist(c, (52.5, 0.0))
    th_open, aim = _goal_cone(c, gk_pos, opps)
    if c[0] > 20.0 and (d_goal <= 16.5 or (d_goal <= 21.5 and th_open >= 0.12)):
        if nearest_opp > 2.2:
            Action.kick(agent, Vector2D(aim[0], aim[1]), 1, accept_late=10)
        else:
            Action.kick_one_step(agent, Vector2D(aim[0], aim[1]))
        return

    if c[0] < -24.0 and nearest_opp < 1.7:
        Action.clear(agent)
        return

    budget_ms = min(45.0, max(8.0, (agent.budget.remaining_ms - 1500.0) * 0.018))
    deadline = time.time() + budget_ms / 1000.0
    eng = _ApexEngine(gk_pos, off_x, deadline)
    best_act = None
    for d in (1, 2, 3, 4):
        if time.time() > deadline:
            break
        _, act = eng.search(c, mates, opps, d, -1e9, 1e9, True, best_act)
        if act is not None:
            best_act = act

    if best_act is not None:
        kind, pt, n, _ = best_act
        if kind == "shot":
            Action.kick(agent, Vector2D(pt[0], pt[1]), 1, accept_late=10)
            return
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

    if opp_kick or (not mate_kick and opp_steps <= our_min + 2):
        pool = sorted([f for f in field if f[0] != chaser],
                      key=lambda f: (_dist(f[1], ball) + (8.0 if f[1][0] > ball[0] + 1.0 else 0.0), f[0]))
        presser_u = pool[0][0] if pool else None
        u_goal = _unit((-52.5 - ball[0], -ball[1]))
        if presser_u == me:
            blk = _marlik_block(agent, field)
            if blk is not None:
                Action.go_to_point(agent, Vector2D(blk[0], blk[1]), max_dash_power=100.0, distance_threshold=0.5)
                return
            tgt = (ball[0] + 1.2 * u_goal[0], ball[1] + 1.2 * u_goal[1])
            Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), max_dash_power=100.0, distance_threshold=0.4)
            return

        others = [f for f in pool if f[0] != presser_u]
        stopper = (_clamp(max(-46.5, ball[0] + 4.8 * u_goal[0]), -46.5, 48.0),
                   _clamp(ball[1] + 4.8 * u_goal[1], -26.0, 26.0))
        sweeper = (_clamp(max(-45.5, min(-20.0, ball[0] + 10.0 * u_goal[0])), -45.5, -18.0),
                   _clamp(ball[1] * 0.35, -7.5, 7.5))
        non_c = [o for o in opps if _dist(o, ball) > 2.5]
        if non_c:
            d_o = min(non_c, key=lambda o: _dist(o, (-52.5, 0.0)) + 0.25 * abs(o[1]))
            ug = _unit((-52.5 - d_o[0], -d_o[1]))
            mark_pt = (_clamp(min(ball[0] - 2.0, d_o[0] + 2.1 * ug[0]), -46.5, 48.0),
                       _clamp(d_o[1] + 2.1 * ug[1], -24.0, 24.0))
        else:
            mark_pt = (_clamp(ball[0] - 7.0, -46.0, 40.0), _clamp(-ball[1] * 0.4, -12.0, 12.0))

        spots = [stopper, sweeper, mark_pt][:len(others)]
        best_cost, best_perm = 1e9, ()
        for perm in itertools.permutations(others, len(spots)):
            cost = sum(_dist(perm[j][1], spots[j]) for j in range(len(spots)))
            if cost < best_cost:
                best_cost, best_perm = cost, perm
        assigned = {best_perm[j][0]: spots[j] for j in range(len(spots))}
        tgt = assigned.get(me, sweeper)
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
    best_sc, best_pt = -1e9, (hx, hy)
    for r in (4.5, 8.5):
        for pt in Tools.points_around(home_v, r, 8):
            cand = (pt.x(), pt.y())
            if abs(cand[0]) > 50.0 or abs(cand[1]) > 31.0 or cand[0] > off_x - 1.0:
                continue
            near_o = min((_dist(cand, o) for o in opps), default=20.0)
            if near_o < 1.8:
                continue
            lane = min((_seg_dist(o, ball, cand) for o in opps), default=10.0)
            sc = min(8.0, near_o) * 0.55 + (1.4 if lane > 1.7 else 0.0) + (cand[0] - ball[0]) * 0.12 - abs(_dist(cand, ball) - 12.0) * 0.08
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
