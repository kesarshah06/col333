# opponents/agent3.py - WrightEagle-IronCurtain
# Inspired by WrightEagle (USTC Multi-Time World Champion):
# Full 2D Passing Lane Collision Checks, Ultra-Compact Defensive Block (14m depth),
# Relentless Tackling, and Clinical Finishing.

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
    
    # 1. Clinical Finishing inside 20m
    d_goal = _dist(ball, (52.5, 0.0))
    if d_goal <= 20.0 or (ball[0] > 33.0 and abs(ball[1]) < 14.0):
        target_y = -5.8 if gk_y > 0 else 5.8
        note(agent, "we_clinical_shot")
        Action.kick_one_step(agent, Vector2D(52.5, target_y))
        return

    # 2. Emergency Pressure Release (< 1.6m)
    min_opp_d = min((_dist(me, o) for o in opponents), default=99.0)
    if min_opp_d < 1.6:
        best_outlet = None
        best_safety = -1e9
        for tm in teammates:
            if _dist(me, tm) > 3.0 and _lane_is_clear(me, tm, opponents, min_clearance=1.5):
                opp_d = min((_dist(tm, o) for o in opponents), default=99.0)
                if opp_d > 2.0 and opp_d > best_safety:
                    best_safety = opp_d
                    best_outlet = tm
        if best_outlet:
            arr = max(2, min(5, int(_dist(me, best_outlet) / 3.4)))
            note(agent, "we_pressure_outlet")
            Action.kick(agent, Vector2D(best_outlet[0], best_outlet[1]), arr, accept_late=2)
            return
        note(agent, "we_pressure_clear")
        Action.clear(agent)
        return

    # 3. High-Value Penetrating Pass
    best_pass = None
    best_score = -1e9
    for tm in teammates:
        d = _dist(me, tm)
        if 4.0 <= d <= 32.0:
            if _lane_is_clear(ball, tm, opponents, min_clearance=1.9):
                opp_d = min((_dist(tm, o) for o in opponents), default=99.0)
                if opp_d > 2.0:
                    prog = tm[0] - me[0]
                    score = prog * 3.0 + opp_d * 2.5 - abs(tm[1]) * 0.3
                    if score > best_score:
                        best_score = score
                        best_pass = (tm, d)

    if best_pass and best_score > 2.0:
        target, d = best_pass
        arr = max(2, min(6, int(d / 3.3)))
        note(agent, "we_penetrating_pass")
        Action.kick(agent, Vector2D(target[0], target[1]), arr, accept_late=2)
        return

    # 4. Controlled Penetration / Advance
    if min_opp_d > 3.5:
        note(agent, "we_dribble")
        Action.dribble(agent, Vector2D(min(45.0, ball[0] + 4.5), ball[1] * 0.75))
    else:
        note(agent, "we_advance")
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
    
    # RANK 0: Aggressive Presser & Ball-Hunter
    if my_rank == 0:
        my_reach = getattr(wm.intercept_table, "self_reach_steps", 99)
        opp_reach = getattr(wm.intercept_table, "first_opponent_reach_steps", 99)
        if (my_reach <= opp_reach + 2 or d_me_ball < 4.0) and d_me_ball < 26.0:
            if wm.self.tackle_probability > 0.08 and d_me_ball < 2.3:
                note(agent, "we_tackle")
                Action.tackle(agent, direction=t_ang)
                return
            note(agent, "we_intercept")
            Action.intercept(agent)
            return
        
        # Immediate close-down with aggressive tackling
        if wm.self.tackle_probability > 0.08 and d_me_ball < 2.3:
            note(agent, "we_tackle")
            Action.tackle(agent, direction=t_ang)
            return
        v_goal = _unit((-52.5 - ball[0], -ball[1]))
        target = (ball[0] + 0.6 * v_goal[0], ball[1] + 0.6 * v_goal[1])
        note(agent, "we_close_down")
        Action.go_to_point(agent, Vector2D(target[0], target[1]), max_dash_power=100.0, dodge=False)
        return

    # RANK 1: Tight Goal-Channel Blocker (no loose space)
    if my_rank == 1:
        v_goal = _unit((-52.5 - ball[0], -ball[1]))
        standoff = min(3.5, max(1.8, d_me_ball * 0.35))
        target = (ball[0] + standoff * v_goal[0], ball[1] + standoff * v_goal[1])
        target = (max(-48.0, min(45.0, target[0])), max(-26.0, min(26.0, target[1])))
        if wm.self.tackle_probability > 0.10 and d_me_ball < 2.2:
            note(agent, "we_blocker_tackle")
            Action.tackle(agent, direction=t_ang)
            return
        note(agent, "we_tight_block")
        Action.go_to_point(agent, Vector2D(target[0], target[1]), max_dash_power=100.0, dodge=True)
        return

    # RANK 2: Goal-Side Man Marker
    if my_rank == 2 and opponents:
        danger_opp = min(opponents, key=lambda o: _dist(o, (-52.5, 0.0)))
        v_goal = _unit((-52.5 - danger_opp[0], -danger_opp[1]))
        mark_pt = (danger_opp[0] + 1.1 * v_goal[0], danger_opp[1] + 1.1 * v_goal[1])
        mark_pt = (max(-48.0, min(45.0, mark_pt[0])), max(-26.0, min(26.0, mark_pt[1])))
        note(agent, "we_goal_side_mark")
        Action.go_to_point(agent, Vector2D(mark_pt[0], mark_pt[1]), max_dash_power=100.0, dodge=True)
        return

    # RANK 3: Compact Defensive Anchor (14m block depth)
    backline_x = max(-46.0, min(-8.0, ball[0] - 13.0))
    anchor_pt = (backline_x, max(-12.0, min(12.0, ball[1] * 0.4)))
    note(agent, "we_compact_anchor")
    Action.go_to_point(agent, Vector2D(anchor_pt[0], anchor_pt[1]), max_dash_power=100.0, dodge=True)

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
