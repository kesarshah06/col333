# opponents/agent1.py - Cyrus-AlphaBeta-Apex
# Inspired by CYRUS 2D World Champion Team:
# Action-Chain Minimax Search with Alpha-Beta Pruning,
# Full Cyrus2D ORE Penalty Table, Passing Lane Collision Pruning,
# Ultra-Compact 13m Defensive Block, and Forward Tackles.

import math
import time
from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

ORE_TABLE = {1: 80.0, 2: 60.0, 3: 42.0, 4: 26.0, 5: 15.0, 6: 8.0, 7: 3.0}

def _xy(p):
    return (p.x(), p.y())

def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def _unit(v):
    d = math.hypot(v[0], v[1])
    return (v[0] / d, v[1] / d) if d > 1e-9 else (0.0, 0.0)

def _dist_to_segment(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-6:
        return _dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / seg_len_sq))
    proj = (a[0] + t * dx, a[1] + t * dy)
    return _dist(p, proj)

def _lane_is_clear(from_p, to_p, opponents, min_clearance=1.8):
    for o in opponents:
        if _dist_to_segment(o, from_p, to_p) < min_clearance:
            return False
    return True

def _get_ore_penalty(cycles):
    c = int(math.floor(cycles))
    if c <= 0: return 85.0
    return ORE_TABLE.get(c, 0.0)

def _subtended_goal_angle(ball_pos, gk_pos, r_gk=1.8):
    top_post = (52.5, -6.2)
    bot_post = (52.5, 6.2)
    v1 = (top_post[0] - ball_pos[0], top_post[1] - ball_pos[1])
    v2 = (bot_post[0] - ball_pos[0], bot_post[1] - ball_pos[1])
    d1, d2 = math.hypot(v1[0], v1[1]), math.hypot(v2[0], v2[1])
    if d1 < 1e-5 or d2 < 1e-5: return 1.0, top_post
    cos_th = max(-1.0, min(1.0, (v1[0]*v2[0] + v1[1]*v2[1]) / (d1 * d2)))
    th_total = math.acos(cos_th)
    
    d_gk = _dist(ball_pos, gk_pos) if gk_pos else 22.0
    th_shadow = 2.0 * math.atan(min(0.99, r_gk / max(0.5, d_gk)))
    th_open = max(0.0, th_total - th_shadow)
    
    target = top_post if (not gk_pos or gk_pos[1] > 0) else bot_post
    return th_open, target

def _eval_state(ball_pos, teammates, opponents, opp_goal=(52.5, 0.0)):
    x, y = ball_pos
    d_goal = _dist(ball_pos, opp_goal)
    phi_prog = 0.70 * ((x + 52.5) / 105.0) + 0.30 * (1.0 - d_goal / 120.0) - 0.20 * (abs(y) / 34.0)
    
    min_cyc = 999.0
    for o in opponents:
        d = _dist(o, ball_pos)
        cyc = max(0.5, d / 0.95)
        if cyc < min_cyc: min_cyc = cyc
    ore_pen = _get_ore_penalty(min_cyc)
    bound_pen = 30.0 if (abs(x) > 50.0 or abs(y) > 32.0) else 0.0
    return 100.0 * phi_prog - ore_pen - bound_pen

def _alphabeta(ball_pos, teammates, opponents, depth, alpha, beta, is_max, deadline):
    if depth == 0 or time.time() > deadline:
        return _eval_state(ball_pos, teammates, opponents), None
        
    if is_max:
        candidates = []
        if ball_pos[0] > 28.0:
            candidates.append(("shot", (52.5, -5.5)))
            candidates.append(("shot", (52.5, 5.5)))
        for tm in teammates:
            d = _dist(ball_pos, tm)
            if 3.5 < d < 32.0 and _lane_is_clear(ball_pos, tm, opponents, min_clearance=1.8):
                candidates.append(("pass", tm))
        candidates.append(("dribble", (min(46.0, ball_pos[0] + 3.5), ball_pos[1] * 0.8)))
        
        v = -1e9
        best_act = None
        for act in candidates[:8]:
            if time.time() > deadline: break
            val, _ = _alphabeta(act[1], teammates, opponents, depth - 1, alpha, beta, False, deadline)
            if val > v:
                v = val
                best_act = act
            alpha = max(alpha, v)
            if beta <= alpha: break
        return v, best_act
    else:
        v = 1e9
        opp = min(opponents, key=lambda o: _dist(o, ball_pos), default=ball_pos)
        next_ball = ((ball_pos[0] + opp[0]) * 0.5, (ball_pos[1] + opp[1]) * 0.5)
        val, _ = _alphabeta(next_ball, teammates, opponents, depth - 1, alpha, beta, True, deadline)
        return val, None

def _body_deg(bd):
    if bd is None: return 0.0
    if isinstance(bd, (int, float)): return float(bd)
    deg = getattr(bd, "degree", None)
    if callable(deg): return float(deg())
    return float(bd)

def _on_ball(agent):
    wm = agent.wm
    me = _xy(wm.self.position)
    ball = _xy(wm.ball.position)
    teammates = [_xy(t.position) for t in wm.teammates]
    opponents = [_xy(o.position) for o in wm.opponents]
    gk = Tools.get_opponent_goalie(agent)
    gk_pos = _xy(gk.position) if gk else (52.5, 0.0)
    
    # 1. Clinical Finishing inside 21m
    d_goal = _dist(ball, (52.5, 0.0))
    if d_goal <= 21.0 or (ball[0] > 32.0 and abs(ball[1]) < 15.0):
        th_open, corner = _subtended_goal_angle(ball, gk_pos)
        note(agent, "cyrus_shot")
        Action.kick_one_step(agent, Vector2D(corner[0], corner[1]))
        return

    # 2. Heavy Pressing check (< 1.6m): Quick Release or Clear
    min_opp_d = min((_dist(me, o) for o in opponents), default=99.0)
    if min_opp_d < 1.6:
        best_outlet = None
        best_score = -1e9
        for tm in teammates:
            if _dist(me, tm) > 3.0 and _lane_is_clear(me, tm, opponents, min_clearance=1.5):
                opp_clear = min((_dist(tm, o) for o in opponents), default=99.0)
                if opp_clear > 1.8 and opp_clear > best_score:
                    best_score = opp_clear
                    best_outlet = tm
        if best_outlet:
            arr = max(2, min(5, int(_dist(me, best_outlet) / 3.4)))
            note(agent, "cyrus_outlet")
            Action.kick(agent, Vector2D(best_outlet[0], best_outlet[1]), arr, accept_late=2)
            return
        note(agent, "cyrus_pressure_clear")
        Action.clear(agent)
        return

    # 3. Alpha-Beta IDDFS Search with Lane Pruning
    deadline = time.time() + 0.035
    _, best_act = _alphabeta(ball, teammates, opponents, depth=3, alpha=-1e9, beta=1e9, is_max=True, deadline=deadline)
    
    if best_act:
        kind = best_act[0]
        if kind == "shot":
            Action.kick_one_step(agent, Vector2D(best_act[1][0], best_act[1][1]))
            return
        elif kind == "pass":
            dist = _dist(me, best_act[1])
            arr = max(2, min(6, int(dist / 3.3)))
            note(agent, "cyrus_pass")
            Action.kick(agent, Vector2D(best_act[1][0], best_act[1][1]), arr, accept_late=2)
            return
        elif kind == "dribble":
            note(agent, "cyrus_dribble")
            Action.dribble(agent, Vector2D(best_act[1][0], best_act[1][1]))
            return

    Action.advance_ball(agent)

def _off_ball(agent):
    wm = agent.wm
    me = _xy(wm.self.position)
    ball = _xy(wm.ball.position)
    opponents = [_xy(o.position) for o in wm.opponents]
    
    d_me_ball = _dist(me, ball)
    other_tm_d = [_dist(_xy(t.position), ball) for t in wm.teammates]
    my_rank = sum(1 for d in other_tm_d if d < d_me_ball)
    
    t_ang = -_body_deg(wm.self.body_direction)
    while t_ang > 180.0: t_ang -= 360.0
    while t_ang < -180.0: t_ang += 360.0
    
    # RANK 0: Sole presser / tackler
    if my_rank == 0:
        my_reach = getattr(wm.intercept_table, "self_reach_steps", 99)
        opp_reach = getattr(wm.intercept_table, "first_opponent_reach_steps", 99)
        if (my_reach <= opp_reach + 2 or d_me_ball < 4.0) and d_me_ball < 26.0:
            if wm.self.tackle_probability > 0.08 and d_me_ball < 2.3:
                note(agent, "cyrus_tackle")
                Action.tackle(agent, direction=t_ang)
                return
            note(agent, "cyrus_intercept")
            Action.intercept(agent)
            return
        if wm.self.tackle_probability > 0.08 and d_me_ball < 2.3:
            note(agent, "cyrus_tackle")
            Action.tackle(agent, direction=t_ang)
            return
        v_goal = _unit((-52.5 - ball[0], -ball[1]))
        target = (ball[0] + 0.6 * v_goal[0], ball[1] + 0.6 * v_goal[1])
        note(agent, "cyrus_press")
        Action.go_to_point(agent, Vector2D(target[0], target[1]), max_dash_power=100.0, dodge=False)
        return

    # RANK 1: Tight Goal-Protection Blocker
    if my_rank == 1:
        v_goal = _unit((-52.5 - ball[0], -ball[1]))
        standoff = min(3.5, max(1.8, d_me_ball * 0.35))
        block_pt = (ball[0] + standoff * v_goal[0], ball[1] + standoff * v_goal[1])
        block_pt = (max(-48.0, min(45.0, block_pt[0])), max(-26.0, min(26.0, block_pt[1])))
        if wm.self.tackle_probability > 0.10 and d_me_ball < 2.2:
            note(agent, "cyrus_blocker_tackle")
            Action.tackle(agent, direction=t_ang)
            return
        note(agent, "cyrus_blocker")
        Action.go_to_point(agent, Vector2D(block_pt[0], block_pt[1]), max_dash_power=100.0, dodge=True)
        return

    # RANK 2: Goal-Side Man Marker
    if my_rank == 2 and opponents:
        danger_opp = min(opponents, key=lambda o: _dist(o, (-52.5, 0.0)))
        v_goal = _unit((-52.5 - danger_opp[0], -danger_opp[1]))
        mark_pt = (danger_opp[0] + 1.1 * v_goal[0], danger_opp[1] + 1.1 * v_goal[1])
        mark_pt = (max(-48.0, min(45.0, mark_pt[0])), max(-26.0, min(26.0, mark_pt[1])))
        note(agent, "cyrus_marker")
        Action.go_to_point(agent, Vector2D(mark_pt[0], mark_pt[1]), max_dash_power=100.0, dodge=True)
        return

    # RANK 3: Compact Defensive Sweeper (13m block depth)
    backline_x = max(-46.0, min(-8.0, ball[0] - 13.0))
    sweep_pt = (backline_x, max(-12.0, min(12.0, ball[1] * 0.4)))
    note(agent, "cyrus_sweeper")
    Action.go_to_point(agent, Vector2D(sweep_pt[0], sweep_pt[1]), max_dash_power=100.0, dodge=True)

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
            Action.go_to_point(agent, Tools.home_position(agent), max_dash_power=90.0)
