# opponents/agent2.py - CMDragons-AngleSniper
# Inspired by CMDragons (RoboCup MSL / SSL Multi-Champion):
# High-Velocity Geometric Finishing, Goalkeeper Cone Occlusion,
# Passing Lane Collision Pruning, Dynamic Bisector Defense, and Ultra-Compact Block.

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

def _calc_goal_geometry(ball_pos, gk_pos):
    top_post = (52.5, -6.2)
    bot_post = (52.5, 6.2)
    v_top = (top_post[0] - ball_pos[0], top_post[1] - ball_pos[1])
    v_bot = (bot_post[0] - ball_pos[0], bot_post[1] - ball_pos[1])
    d_top, d_bot = math.hypot(v_top[0], v_top[1]), math.hypot(v_bot[0], v_bot[1])
    if d_top < 1e-4 or d_bot < 1e-4: return 1.0, top_post
    cos_val = max(-1.0, min(1.0, (v_top[0]*v_bot[0] + v_top[1]*v_bot[1]) / (d_top * d_bot)))
    theta_total = math.acos(cos_val)
    
    d_gk = _dist(ball_pos, gk_pos) if gk_pos else 22.0
    theta_gk = 2.0 * math.atan(min(0.99, 1.8 / max(0.5, d_gk)))
    theta_open = max(0.0, theta_total - theta_gk)
    
    if gk_pos:
        target = top_post if _dist(gk_pos, top_post) > _dist(gk_pos, bot_post) else bot_post
    else:
        target = top_post if ball_pos[1] > 0 else bot_post
    return theta_open, target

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
    
    # 1. High-Velocity Sniper Strike inside 21m
    d_to_goal = _dist(ball, (52.5, 0.0))
    th_open, corner = _calc_goal_geometry(ball, gk_pos)
    if d_to_goal <= 21.0 or (ball[0] > 32.0 and abs(ball[1]) < 15.0):
        note(agent, "cmd_sniper_blast")
        Action.kick_one_step(agent, Vector2D(corner[0], corner[1]))
        return
            
    # 2. Defensive Pressure Check (< 1.6m): Quick Release or Clear
    min_opp_d = min((_dist(me, o) for o in opponents), default=99.0)
    if min_opp_d < 1.6:
        best_outlet = None
        best_score = -1e9
        for tm in teammates:
            if _dist(me, tm) > 3.0 and _lane_is_clear(me, tm, opponents, min_clearance=1.5):
                opp_d = min((_dist(tm, o) for o in opponents), default=99.0)
                if opp_d > 1.8 and opp_d > best_score:
                    best_score = opp_d
                    best_outlet = tm
        if best_outlet:
            arr = max(2, min(5, int(_dist(me, best_outlet) / 3.4)))
            note(agent, "cmd_outlet")
            Action.kick(agent, Vector2D(best_outlet[0], best_outlet[1]), arr, accept_late=2)
            return
        note(agent, "cmd_pressure_clear")
        Action.clear(agent)
        return

    # 3. Penetration Pass with collision checking
    best_pass = None
    best_pass_score = -1e9
    for tm in teammates:
        d = _dist(me, tm)
        if 4.0 <= d <= 32.0 and _lane_is_clear(ball, tm, opponents, min_clearance=1.9):
            opp_clearance = min((_dist(tm, o) for o in opponents), default=99.0)
            if opp_clearance > 2.0:
                prog = tm[0] - me[0]
                score = prog * 2.5 + opp_clearance * 3.0 - abs(tm[1]) * 0.4
                if score > best_pass_score:
                    best_pass_score = score
                    best_pass = (tm, d)
                
    if best_pass and best_pass_score > 2.0:
        target, d = best_pass
        arr = max(2, min(6, int(d / 3.3)))
        note(agent, "cmd_penetration_pass")
        Action.kick(agent, Vector2D(target[0], target[1]), arr, accept_late=2)
        return
        
    # 4. Controlled carry forward
    if min_opp_d > 3.5:
        note(agent, "cmd_dribble")
        Action.dribble(agent, Vector2D(min(45.0, ball[0] + 4.5), ball[1] * 0.75))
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
    
    # RANK 0: Sole Presser / Tackler
    if my_rank == 0:
        my_reach = getattr(wm.intercept_table, "self_reach_steps", 99)
        opp_reach = getattr(wm.intercept_table, "first_opponent_reach_steps", 99)
        if (my_reach <= opp_reach + 2 or d_me_ball < 4.0) and d_me_ball < 26.0:
            if wm.self.tackle_probability > 0.08 and d_me_ball < 2.3:
                note(agent, "cmd_tackle")
                Action.tackle(agent, direction=t_ang)
                return
            note(agent, "cmd_intercept")
            Action.intercept(agent)
            return
        if wm.self.tackle_probability > 0.08 and d_me_ball < 2.3:
            note(agent, "cmd_tackle")
            Action.tackle(agent, direction=t_ang)
            return
        v_goal = _unit((-52.5 - ball[0], -ball[1]))
        target = (ball[0] + 0.6 * v_goal[0], ball[1] + 0.6 * v_goal[1])
        note(agent, "cmd_press")
        Action.go_to_point(agent, Vector2D(target[0], target[1]), max_dash_power=100.0, dodge=False)
        return

    # RANK 1: Dynamic Angular Bisector Blocker
    if my_rank == 1:
        v_goal = _unit((-52.5 - ball[0], -ball[1]))
        standoff = min(3.5, max(1.8, d_me_ball * 0.35))
        block_pt = (ball[0] + standoff * v_goal[0], ball[1] + standoff * v_goal[1])
        block_pt = (max(-48.0, min(45.0, block_pt[0])), max(-26.0, min(26.0, block_pt[1])))
        if wm.self.tackle_probability > 0.10 and d_me_ball < 2.2:
            note(agent, "cmd_blocker_tackle")
            Action.tackle(agent, direction=t_ang)
            return
        note(agent, "cmd_bisector_block")
        Action.go_to_point(agent, Vector2D(block_pt[0], block_pt[1]), max_dash_power=100.0, dodge=True)
        return

    # RANK 2: Goal-Side Man Marker
    if my_rank == 2 and opponents:
        danger_opp = min(opponents, key=lambda o: _dist(o, (-52.5, 0.0)))
        v_goal = _unit((-52.5 - danger_opp[0], -danger_opp[1]))
        mark_pt = (danger_opp[0] + 1.1 * v_goal[0], danger_opp[1] + 1.1 * v_goal[1])
        mark_pt = (max(-48.0, min(45.0, mark_pt[0])), max(-26.0, min(26.0, mark_pt[1])))
        note(agent, "cmd_marker")
        Action.go_to_point(agent, Vector2D(mark_pt[0], mark_pt[1]), max_dash_power=100.0, dodge=True)
        return

    # RANK 3: Compact Defensive Sweeper (13m block depth)
    backline_x = max(-46.0, min(-8.0, ball[0] - 13.0))
    sweep_pt = (backline_x, max(-12.0, min(12.0, ball[1] * 0.4)))
    note(agent, "cmd_sweeper")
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
