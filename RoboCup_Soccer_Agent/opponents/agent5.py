# opponents/agent5.py - Expectimax-Master
# Expectimax Tactical Decision Architecture:
# Chance-Node Lookahead over Opponent Pressing Profiles,
# Passing Lane Collision Pruning, Ultra-Compact Defense, and Forward Tackles.

import math
import time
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

def _eval_leaf(ball_pos, teammates, opponents):
    x, y = ball_pos
    d_goal = _dist(ball_pos, (52.5, 0.0))
    prog = 0.70 * ((x + 52.5) / 105.0) + 0.30 * (1.0 - d_goal / 120.0)
    min_d = min((_dist(ball_pos, o) for o in opponents), default=99.0)
    risk = max(0.0, 4.5 - min_d) * 15.0
    return 100.0 * prog - risk

def _expectimax(ball_pos, teammates, opponents, depth, is_max, deadline):
    if depth == 0 or time.time() > deadline:
        return _eval_leaf(ball_pos, teammates, opponents), None

    if is_max:
        actions = []
        if ball_pos[0] > 28.0:
            actions.append(("shot", (52.5, -5.5)))
            actions.append(("shot", (52.5, 5.5)))
        for tm in teammates:
            if 3.5 < _dist(ball_pos, tm) < 32.0 and _lane_is_clear(ball_pos, tm, opponents, min_clearance=1.8):
                actions.append(("pass", tm))
        actions.append(("dribble", (min(46.0, ball_pos[0] + 3.5), ball_pos[1] * 0.8)))
        
        best_v = -1e9
        best_act = None
        for act in actions:
            if time.time() > deadline: break
            val, _ = _expectimax(act[1], teammates, opponents, depth - 1, False, deadline)
            if val > best_v:
                best_v = val
                best_act = act
        return best_v, best_act
    else:
        closest_opp = min(opponents, key=lambda o: _dist(o, ball_pos), default=ball_pos)
        next_blitz = ((ball_pos[0] + closest_opp[0]) * 0.5, (ball_pos[1] + closest_opp[1]) * 0.5)
        v_blitz, _ = _expectimax(next_blitz, teammates, opponents, depth - 1, True, deadline)
        
        v_dir = _unit((-52.5 - ball_pos[0], -ball_pos[1]))
        next_contain = (ball_pos[0] + 3.0 * v_dir[0], ball_pos[1] + 3.0 * v_dir[1])
        v_contain, _ = _expectimax(next_contain, teammates, opponents, depth - 1, True, deadline)
        
        return 0.5 * v_blitz + 0.5 * v_contain, None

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
        note(agent, "exp_finish")
        Action.kick_one_step(agent, Vector2D(52.5, target_y))
        return

    # 2. Emergency Pressure Check (< 1.6m)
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
            note(agent, "exp_outlet")
            Action.kick(agent, Vector2D(best_outlet[0], best_outlet[1]), arr, accept_late=2)
            return
        note(agent, "exp_pressure_clear")
        Action.clear(agent)
        return

    # 3. Expectimax Lookahead with 35ms budget guard
    deadline = time.time() + 0.035
    _, best_act = _expectimax(ball, teammates, opponents, depth=2, is_max=True, deadline=deadline)
    
    if best_act:
        kind = best_act[0]
        if kind == "pass":
            dist = _dist(me, best_act[1])
            arr = max(2, min(6, int(dist / 3.3)))
            note(agent, "exp_pass")
            Action.kick(agent, Vector2D(best_act[1][0], best_act[1][1]), arr, accept_late=2)
            return
        elif kind == "dribble":
            note(agent, "exp_dribble")
            Action.dribble(agent, Vector2D(best_act[1][0], best_act[1][1]))
            return
        elif kind == "shot":
            note(agent, "exp_shot")
            Action.kick_one_step(agent, Vector2D(best_act[1][0], best_act[1][1]))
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
                note(agent, "exp_tackle")
                Action.tackle(agent, direction=t_ang)
                return
            note(agent, "exp_intercept")
            Action.intercept(agent)
            return
        if wm.self.tackle_probability > 0.08 and d_me_ball < 2.3:
            note(agent, "exp_tackle")
            Action.tackle(agent, direction=t_ang)
            return
        v_goal = _unit((-52.5 - ball[0], -ball[1]))
        target = (ball[0] + 0.6 * v_goal[0], ball[1] + 0.6 * v_goal[1])
        note(agent, "exp_press")
        Action.go_to_point(agent, Vector2D(target[0], target[1]), max_dash_power=100.0, dodge=False)
        return

    # RANK 1: Tight Goal-Protection Blocker
    if my_rank == 1:
        v_goal = _unit((-52.5 - ball[0], -ball[1]))
        standoff = min(3.5, max(1.8, d_me_ball * 0.35))
        block_pt = (ball[0] + standoff * v_goal[0], ball[1] + standoff * v_goal[1])
        block_pt = (max(-48.0, min(45.0, block_pt[0])), max(-26.0, min(26.0, block_pt[1])))
        if wm.self.tackle_probability > 0.10 and d_me_ball < 2.2:
            note(agent, "exp_blocker_tackle")
            Action.tackle(agent, direction=t_ang)
            return
        note(agent, "exp_blocker")
        Action.go_to_point(agent, Vector2D(block_pt[0], block_pt[1]), max_dash_power=100.0, dodge=True)
        return

    # RANK 2: Goal-Side Man Marker
    if my_rank == 2 and opponents:
        danger_opp = min(opponents, key=lambda o: _dist(o, (-52.5, 0.0)))
        v_goal = _unit((-52.5 - danger_opp[0], -danger_opp[1]))
        mark_pt = (danger_opp[0] + 1.1 * v_goal[0], danger_opp[1] + 1.1 * v_goal[1])
        mark_pt = (max(-48.0, min(45.0, mark_pt[0])), max(-26.0, min(26.0, mark_pt[1])))
        note(agent, "exp_marker")
        Action.go_to_point(agent, Vector2D(mark_pt[0], mark_pt[1]), max_dash_power=100.0, dodge=True)
        return

    # RANK 3: Compact Defensive Sweeper (13m block depth)
    backline_x = max(-46.0, min(-8.0, ball[0] - 13.0))
    sweep_pt = (backline_x, max(-12.0, min(12.0, ball[1] * 0.4)))
    note(agent, "exp_sweeper")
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
