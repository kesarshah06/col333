# opponents/agent8.py - Voronoi-Gegenpressing
# High-Intensity Gegenpressing & Voronoi Spatial Overloads:
# Multi-Probe Spatial Partitioning, Passing Lane Collision Pruning,
# Ultra-Compact Defense, and Forward Tackles.

import math
from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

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

def _voronoi_score(candidate_pt, teammates, opponents):
    probes = [
        (candidate_pt[0] + 4.5, candidate_pt[1]),
        (candidate_pt[0] + 2.5, candidate_pt[1] + 3.5),
        (candidate_pt[0] + 2.5, candidate_pt[1] - 3.5),
        (candidate_pt[0] - 2.5, candidate_pt[1]),
        (candidate_pt[0] + 6.0, candidate_pt[1] + 2.0),
        (candidate_pt[0] + 6.0, candidate_pt[1] - 2.0)
    ]
    wins = 0
    for pr in probes:
        min_tm = min((_dist(pr, tm) for tm in teammates + [candidate_pt]), default=99.0)
        min_opp = min((_dist(pr, o) for o in opponents), default=99.0)
        if min_tm < min_opp:
            wins += 1
    return wins / len(probes)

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
    gk_y = _xy(gk.position)[1] if gk else 0.0
    
    # 1. Clinical Finishing inside 21m
    d_goal = _dist(ball, (52.5, 0.0))
    if d_goal <= 21.0 or (ball[0] > 32.0 and abs(ball[1]) < 15.0):
        target_y = -5.8 if gk_y > 0 else 5.8
        note(agent, "vor_strike")
        Action.kick_one_step(agent, Vector2D(52.5, target_y))
        return

    # 2. Emergency Pressure Release (< 1.6m)
    min_opp = min((_dist(me, o) for o in opponents), default=99.0)
    if min_opp < 1.6:
        best_outlet = None
        best_safety = -1e9
        for tm in teammates:
            if _dist(me, tm) > 3.0 and _lane_is_clear(me, tm, opponents, min_clearance=1.5):
                opp_c = min((_dist(tm, o) for o in opponents), default=99.0)
                if opp_c > 1.8 and opp_c > best_safety:
                    best_safety = opp_c
                    best_outlet = tm
        if best_outlet:
            arr = max(2, min(5, int(_dist(me, best_outlet) / 3.4)))
            note(agent, "vor_outlet")
            Action.kick(agent, Vector2D(best_outlet[0], best_outlet[1]), arr, accept_late=2)
            return
        note(agent, "vor_pressure_clear")
        Action.clear(agent)
        return

    # 3. Voronoi spatial dominance pass with collision checking
    best_target = None
    best_score = -1e9
    for tm in teammates:
        d = _dist(me, tm)
        if 3.5 < d < 34.0 and _lane_is_clear(ball, tm, opponents, min_clearance=1.9):
            vor = _voronoi_score(tm, teammates, opponents)
            progression = (tm[0] + 52.5) / 105.0
            opp_d = min((_dist(tm, o) for o in opponents), default=99.0)
            if opp_d > 2.0:
                total_val = vor * 45.0 + progression * 35.0 + opp_d * 2.5
                if total_val > best_score:
                    best_score = total_val
                    best_target = (tm, d)

    if best_target and best_score > 12.0:
        target, d = best_target
        arr = max(2, min(6, int(d / 3.3)))
        note(agent, "vor_dom_pass")
        Action.kick(agent, Vector2D(target[0], target[1]), arr, accept_late=2)
        return

    if min_opp > 3.0:
        note(agent, "vor_dribble")
        Action.dribble(agent, Vector2D(min(45.0, ball[0] + 4.5), ball[1] * 0.75))
    elif min_opp < 2.2:
        note(agent, "vor_pressure_clear")
        Action.clear(agent)
    else:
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
    
    # RANK 0: Sole Gegenpresser
    if my_rank == 0:
        my_reach = getattr(wm.intercept_table, "self_reach_steps", 99)
        opp_reach = getattr(wm.intercept_table, "first_opponent_reach_steps", 99)
        if (my_reach <= opp_reach + 2 or d_me_ball < 4.0) and d_me_ball < 26.0:
            if wm.self.tackle_probability > 0.08 and d_me_ball < 2.3:
                note(agent, "vor_tackle")
                Action.tackle(agent, direction=t_ang)
                return
            note(agent, "vor_intercept")
            Action.intercept(agent)
            return
        if wm.self.tackle_probability > 0.08 and d_me_ball < 2.3:
            note(agent, "vor_tackle")
            Action.tackle(agent, direction=t_ang)
            return
        v_goal = _unit((-52.5 - ball[0], -ball[1]))
        target = (ball[0] + 0.6 * v_goal[0], ball[1] + 0.6 * v_goal[1])
        note(agent, "vor_press")
        Action.go_to_point(agent, Vector2D(target[0], target[1]), max_dash_power=100.0, dodge=False)
        return

    # RANK 1: Blocker
    if my_rank == 1:
        v_goal = _unit((-52.5 - ball[0], -ball[1]))
        standoff = min(3.5, max(1.8, d_me_ball * 0.35))
        block_pt = (ball[0] + standoff * v_goal[0], ball[1] + standoff * v_goal[1])
        block_pt = (max(-48.0, min(45.0, block_pt[0])), max(-26.0, min(26.0, block_pt[1])))
        if wm.self.tackle_probability > 0.10 and d_me_ball < 2.2:
            note(agent, "vor_blocker_tackle")
            Action.tackle(agent, direction=t_ang)
            return
        note(agent, "vor_blocker")
        Action.go_to_point(agent, Vector2D(block_pt[0], block_pt[1]), max_dash_power=100.0, dodge=True)
        return

    # RANK 2: Marker
    if my_rank == 2 and opponents:
        danger_opp = min(opponents, key=lambda o: _dist(o, (-52.5, 0.0)))
        v_goal = _unit((-52.5 - danger_opp[0], -danger_opp[1]))
        mark_pt = (danger_opp[0] + 1.1 * v_goal[0], danger_opp[1] + 1.1 * v_goal[1])
        mark_pt = (max(-48.0, min(45.0, mark_pt[0])), max(-26.0, min(26.0, mark_pt[1])))
        note(agent, "vor_marker")
        Action.go_to_point(agent, Vector2D(mark_pt[0], mark_pt[1]), max_dash_power=100.0, dodge=True)
        return

    # RANK 3: Sweeper (13m block depth)
    backline_x = max(-46.0, min(-8.0, ball[0] - 13.0))
    sweep_pt = (backline_x, max(-12.0, min(12.0, ball[1] * 0.4)))
    note(agent, "vor_sweeper")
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
