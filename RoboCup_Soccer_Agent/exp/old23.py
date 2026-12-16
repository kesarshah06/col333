# Your agent goes here. The Agent1 class must hold your final submission.

from pyrusgeom.geom_2d import Sector2D, Vector2D
from src.student.interface import StarterAgent, Action, Tools, note
import math

# ── Constants ────────────────────────────────────────────────────────────────

SHOOT_RANGE    = 22.0   # max distance to consider shot opportunities
PRESSURE_DIST  = 8.0    # opponent this close → under pressure
COMFORT_DIST   = 2.5    # nobody this close → can hold safely
PASS_ARRIVE    = 5      # default cycles for a pass to arrive
DRIBBLE_DIST   = 5.0    # forward distance of dribble targets
NUM_PASS_PTS   = 8      # sample points around each teammate
PASS_RADIUS    = 1.5    # radius of pass target ring around teammate
BUDGET_RESERVE = 400    # stop search if remaining_ms < this (ms)


# ── xG helper (Expected Goals approximation) ─────────────────────────────────

def _xg(ball_pos, sp) -> float:
    """
    Goal-angle xG: the angle (degrees) subtended by the goal at `ball_pos`,
    normalised to [0, 1].  ~60° ≈ 1.0.  Increases with proximity and
    centrality.
    """
    half = sp.pitch_half_length
    goal = Vector2D(half, 0.0)
    dist = ball_pos.dist(goal)
    if dist < 0.1:
        return 1.0
    angle_deg = 2.0 * math.degrees(math.atan(sp.goal_width * 0.5 / dist))
    return min(angle_deg / 60.0, 1.0)


# ── Candidate Action Generation ───────────────────────────────────────────────

def _pass_candidates(agent):
    """
    Sample PASS_PTS points around each non-goalie teammate and keep
    those whose passing lane is free of opponents.
    """
    wm   = agent.wm
    ball = wm.ball.position
    sp   = agent.server_params
    half = sp.pitch_half_length

    out = []
    for tm in wm.teammates:
        if tm.uniform_number <= 0 or tm.is_goalie:
            continue
        for p in Tools.points_around(tm.position, PASS_RADIUS, NUM_PASS_PTS):
            if p.dist(ball) > 30.0:
                continue
            if p.x() > wm.offside_line_x - 0.5:
                continue
            if abs(p.x()) > half - 1.0 or abs(p.y()) > sp.pitch_half_width - 1.0:
                continue
            ang = (p - ball).th().degree()
            lane = Sector2D(ball, 0.8, p.dist(ball) + 3.0,
                            ang - 15.0, ang + 15.0)
            if Tools.exist_opponent_in(agent, lane):
                continue
            out.append(('pass', p))
    return out


def _dribble_candidates(agent):
    """
    Three dribble directions toward their goal (straight, ±30°).
    Prune lanes blocked by opponents.
    """
    wm   = agent.wm
    ball = wm.ball.position
    sp   = agent.server_params
    goal = Vector2D(sp.pitch_half_length, 0.0)
    base = (goal - ball).th().degree()

    out = []
    for off in (-30.0, 0.0, 30.0):
        ang = base + off
        p   = ball + Vector2D.polar2vector(DRIBBLE_DIST, ang)
        if abs(p.x()) > sp.pitch_half_length - 1.0:
            continue
        if abs(p.y()) > sp.pitch_half_width - 1.0:
            continue
        lane = Sector2D(ball, 0.5, DRIBBLE_DIST + 1.0, ang - 20.0, ang + 20.0)
        if Tools.exist_opponent_in(agent, lane):
            continue
        out.append(('dribble', p))
    return out


def _shoot_candidate(agent):
    """
    High-percentage shooting:
    - Inside 16m: Clear chance on goal, aim away from keeper.
    - 16m - 22m: Shoot ONLY if keeper is out of position or under imminent tackle.
    - > 22m: Never shoot; retain possession, work the ball into the box or pass.
    """
    wm   = agent.wm
    ball = wm.ball.position
    sp   = agent.server_params
    half = sp.pitch_half_length
    post = sp.goal_width / 2.0 - 0.5
    near = Vector2D(half, -post)
    far  = Vector2D(half,  post)

    dist_to_goal = ball.dist(Vector2D(half, 0.0))
    if dist_to_goal > 22.0:
        return None   # Don't rush low-probability long shots! Keep possession.

    goalie = Tools.get_opponent_goalie(agent)
    if goalie is not None:
        target = far if goalie.position.y() >= 0.0 else near
        gk_dist_to_target = goalie.position.dist(target)
    else:
        target = far if ball.dist(near) < ball.dist(far) else near
        gk_dist_to_target = 10.0

    # Outside 16m, only shoot if open net or about to be tackled
    if dist_to_goal > 16.0:
        opps = [o for o in wm.opponents if o.uniform_number > 0]
        nearest_opp = min((o.dist_from_self for o in opps), default=100.0)
        open_net = gk_dist_to_target > 2.5
        imminent_tackle = nearest_opp < 1.8
        if not (open_net or imminent_tackle):
            return None  # Pass or dribble into a better scoring position

    return ('shoot', target)


# ── Action Scoring (V(s) heuristic, maximising player) ───────────────────────

def _score_action(agent, act) -> float:
    """
    Heuristic state evaluation V(s') after taking `act`.

    Pass   : progression + safety + xg + local superiority + possession circulation
             + massive bonus for 2v1 square pass across the box for tap-ins!
    Dribble: progression + safety + xg - risk in own box
    Advance: progressive push up the cleanest lane
    Shoot  : high reward only inside lethal range / open net
    Hold   : safety in space, heavily penalized near own goal under pressure
    Clear  : decisive relief when under heavy press in defensive third
    """
    wm         = agent.wm
    sp         = agent.server_params
    half       = sp.pitch_half_length
    ball       = wm.ball.position
    opps       = [o for o in wm.opponents if o.uniform_number > 0]
    kind       = act[0]

    if kind == 'shoot':
        target  = act[1]
        goalie  = Tools.get_opponent_goalie(agent)
        gk_clr  = 1.0
        if goalie is not None:
            gk_clr = min(goalie.position.dist(target) / sp.goal_width, 1.0)
        return 10.0 + _xg(ball, sp) * 2.0 + gk_clr

    elif kind == 'pass':
        target = act[1]
        x_gain = (target.x() - ball.x()) / (2 * half)

        # Backward pass penalty only applies heavily in own defensive half
        if ball.x() < 0.0 and x_gain < -0.01:
            back_penalty = -0.50
        elif ball.x() >= 0.0 and x_gain < -0.05:
            back_penalty = -0.10
        else:
            back_penalty = 0.0

        opp_at  = min((o.position.dist(target) for o in opps), default=100.0)
        safety  = min(opp_at / 10.0, 1.0)

        # Juego de Posición: reward safe lateral and diagonal possession circulation!
        circulation_bonus = 0.20 if (safety > 0.65 and x_gain >= -0.02) else 0.0

        # 2v1 Overload in the attacking third (square pass across goal to set up a tap-in)
        tap_in_bonus = 0.0
        if ball.x() > 18.0:
            goal_pos = Vector2D(half, 0.0)
            if target.dist(goal_pos) < ball.dist(goal_pos) and safety > 0.45:
                tap_in_bonus = 1.20  # Isolate the goalie and set up an easy tap-in!

        xg_tgt  = _xg(target, sp)
        tms_near = sum(1 for t in wm.teammates
                       if t.uniform_number > 0
                       and t.position.dist(target) < 8.0)
        opp_near = sum(1 for o in opps if o.position.dist(target) < 8.0)
        sup      = max(-1.0, min(1.0, (tms_near - opp_near) / 3.0))

        return (0.40 * x_gain
                + 0.25 * safety
                + 0.20 * xg_tgt
                + 0.10 * sup
                + back_penalty
                + circulation_bonus
                + tap_in_bonus)

    elif kind == 'dribble':
        target   = act[1]
        x_gain   = (target.x() - ball.x()) / (2 * half)
        opp_near = min((o.position.dist(target) for o in opps), default=100.0)
        safety   = min(opp_near / 5.0, 1.0)
        xg_tgt   = _xg(target, sp)
        # Avoid risky dribbling deep in our own box if opponent is near
        dribble_risk = -0.30 if (ball.x() < -20.0 and opp_near < 4.0) else 0.0
        return 0.55 * x_gain + 0.30 * safety + 0.15 * xg_tgt + dribble_risk

    elif kind == 'advance':
        return 0.32 if ball.x() < 0.0 else 0.18

    elif kind == 'hold':
        nearest = min((o.dist_from_self for o in opps), default=100.0)
        if ball.x() < -10.0 and nearest < 5.0:
            return -5.0
        return 0.10 if nearest > COMFORT_DIST else -0.5

    elif kind == 'clear':
        if ball.x() < -15.0:
            nearest = min((o.dist_from_self for o in opps), default=100.0)
            if nearest < 4.0:
                return 0.45   # decisive clearance out of danger
            return 0.20
        return -1.0

    return -999.0


# ── Alpha-Beta Minimax (Slide Concept: max-value & min-value) ────────────────

def _min_value(agent, act, alpha: float, beta: float) -> float:
    """
    MIN player ply (Slide concept: min-value with alpha-beta pruning):
    Models the opponent's best defensive counter-moves to minimize MAX's score.
    Returns the minimum value achievable by the opponent.
    Prunes remaining opponent responses when v <= alpha (alpha-cutoff).
    """
    wm   = agent.wm
    opps = [o for o in wm.opponents if o.uniform_number > 0 and not o.is_goalie]
    base_eval = _score_action(agent, act)
    if not opps:
        return base_eval

    v = math.inf
    kind = act[0]
    opponent_threats = []

    if kind == 'pass':
        target = act[1]
        for o in opps:
            d = o.position.dist(target)
            threat = max(0.0, 1.0 - d / 8.0) * 0.4
            opponent_threats.append(threat)
    elif kind == 'dribble':
        target = act[1]
        for o in opps:
            d = o.position.dist(target)
            threat = max(0.0, 1.0 - d / 5.0) * 0.3
            opponent_threats.append(threat)
    elif kind == 'advance':
        opponent_threats.append(0.05)
    elif kind in ('hold', 'clear'):
        for o in opps:
            threat = max(0.0, 1.0 - o.dist_from_self / PRESSURE_DIST) * 0.2
            opponent_threats.append(threat)
    else:
        opponent_threats.append(0.0)

    # Sort threats descending (most dangerous counter first for efficient pruning)
    opponent_threats.sort(reverse=True)

    for threat in opponent_threats:
        counter_val = base_eval - threat
        v = min(v, counter_val)
        if v <= alpha:
            return v   # α-cutoff: MAX already has a better alternative on the path to root
        beta = min(beta, v)

    return v


def _max_value(agent, candidates, alpha: float, beta: float) -> tuple:
    """
    MAX player ply with Node Ordering (Slide concept: max-value with alpha-beta pruning):
    Sorts moves by static evaluation heuristic to achieve optimal O(b^(m/2)) pruning.
    Prunes remaining moves when v >= beta (beta-cutoff).
    Returns (best_val, best_act).
    """
    # ── Node Ordering: sort candidates descending by heuristic score ──
    scored_candidates = []
    for act in candidates:
        scored_candidates.append((_score_action(agent, act), act))
    scored_candidates.sort(key=lambda item: item[0], reverse=True)

    v = -math.inf
    best_act = None

    for _, act in scored_candidates:
        if (agent.budget.remaining_ms < BUDGET_RESERVE
                or agent.budget.decision_remaining_ms < 50):
            break

        val = _min_value(agent, act, alpha, beta)
        if val > v:
            v = val
            best_act = act
        if v >= beta:
            return v, best_act   # β-cutoff: MIN would avoid this branch
        alpha = max(alpha, v)

    return v, best_act


# ── Off-ball: Role Assignment ─────────────────────────────────────────────────

def _role_index(agent) -> int:
    """
    Deterministic role rank among non-goalie players (self + teammates),
    ordered by distance to ball.  All players compute the same ranking
    independently — no communication needed (full state).

    0 = closest non-goalie to ball
    1 = second closest
    2 = third closest
    3 = furthest (anchor / rest-defense)
    """
    wm           = agent.wm
    my_dist      = wm.ball.dist_from_self
    my_unum      = wm.self.uniform_number

    closer = sum(
        1 for t in wm.teammates
        if t.uniform_number > 0
        and not t.is_goalie
        and (t.dist_from_ball < my_dist
             or (t.dist_from_ball == my_dist
                 and t.uniform_number < my_unum))
    )
    return closer


# ── Off-ball: Tactical Helpers ────────────────────────────────────────────────

def _press_point(agent):
    """
    Stand 1.5m goal-side of the ball to contain the carrier, block shots/forward passes,
    and stay close enough to contest or intercept the moment a touch is made.
    """
    ball     = agent.wm.ball.position
    our_goal = Vector2D(-agent.server_params.pitch_half_length, 0.0)
    v        = our_goal - ball
    if v.r() < 0.5:
        return ball
    # Contain 1.2m goal-side
    return ball + v.set_length_vector(min(1.2, v.r() * 0.15))


def _cover_point(agent):
    """
    Secondary defender: steps up to intercept forward passes and contain the opponent
    well away from our goal post (never retreats deep into our penalty box).
    """
    ball     = agent.wm.ball.position
    home     = Tools.home_position(agent)
    sp       = agent.server_params

    # Keep defensive line pushed up: at least -32.0m (outside penalty box) so opponent
    # cannot get close to our goal post!
    # Stand 2.0m ahead of the ball carrier, offset toward the flank/passing lane.
    cover_x = max(-32.0, ball.x() + 2.0)
    side = 4.5 if home.y() >= 0.0 else -4.5
    cover_y = min(sp.pitch_half_width - 3.0, max(-sp.pitch_half_width + 3.0, ball.y() + side))
    return Vector2D(cover_x, cover_y)


def _dash_power(agent) -> float:
    """Conserve stamina below 50 %, full power above 70 %."""
    ratio = agent.wm.self.stamina / agent.server_params.stamina_max
    if ratio > 0.7:
        return 100.0
    if ratio < 0.5:
        return 50.0
    return 75.0


def _clamp_to_pitch(p, sp, offside_x=None) -> Vector2D:
    half = sp.pitch_half_length
    w    = sp.pitch_half_width
    px   = max(-half + 2.0, min(half - 2.0, p.x()))
    py   = max(-w + 2.0,    min(w - 2.0,    p.y()))
    if offside_x is not None and px > offside_x - 1.0:
        px = offside_x - 1.0
    return Vector2D(px, py)


# ── Off-ball: Main Decision ───────────────────────────────────────────────────

def _off_ball_decision(agent):
    """
    Tactical off-ball decision chain:

    1. INTERCEPT    – chase when I am the best-placed teammate, with extra aggression
                       near opponent goal to pounce on keeper fumbles/rebounds.
    2. GEGENPRESS   – role 0: tackle/press (close-down containment)
                       role 1: cover passing lane (stepped up, keeping opponent far from goal)
                       role 2: central shield held outside penalty box
                       role 3: deep sweeper / anchor held outside box
    3. POSITIONAL   – in attacking phase (ball.x > 10m):
                       roles 1 & 2 SWARM the 6-yard box/goalmouth around the carrier,
                       crowding the keeper, forcing fumbles and tapping in rebounds!
                       role 3 locks in at the edge of the box to blast clearances back in.
                       In build-up phase: Juego de Posición triangles.
    4. HOME         – default formation slot.
    """
    wm   = agent.wm
    it   = wm.intercept_table
    sp   = agent.server_params
    ball = wm.ball.position
    home = Tools.home_position(agent)
    half = sp.pitch_half_length

    my_steps   = it.self_reach_steps
    mate_steps = it.first_teammate_reach_steps
    opp_steps  = it.first_opponent_reach_steps

    # ── 1. INTERCEPT: Hyper-aggressive when ball is near their goal (fumble hunting!) ──
    rebound_bonus = 4 if ball.x() > 15.0 else 0
    if (not wm.kickable_teammate_existance
            and (my_steps <= 3
                 or (my_steps <= mate_steps and my_steps < opp_steps + 3 + rebound_bonus))):
        note(agent, "intercept")
        Action.intercept(agent)
        return

    role = _role_index(agent)

    # ── 1b. OUR GOALIE HAS THE BALL: Fan out wide to receive distribution ────
    our_goalie = next((t for t in wm.teammates if t.is_goalie), None)
    if our_goalie is not None and our_goalie.position.dist(ball) < 2.5:
        if role == 1:
            target = _clamp_to_pitch(Vector2D(-32.0, 14.0), sp)
        elif role == 2:
            target = _clamp_to_pitch(Vector2D(-32.0, -14.0), sp)
        elif role == 3:
            target = _clamp_to_pitch(Vector2D(-24.0, 0.0), sp)
        else:
            target = _clamp_to_pitch(Vector2D(-28.0, 0.0), sp)
        note(agent, "receive_from_gk")
        Action.go_to_point(agent, target, max_dash_power=90.0)
        return

    # ── 1c. OPPONENT GOALIE HAS THE BALL: High-press distribution trap ────────
    opp_goalie = Tools.get_opponent_goalie(agent)
    if opp_goalie is not None and opp_goalie.position.dist(ball) < 2.5:
        if role == 0:
            target = _clamp_to_pitch(Vector2D(half - 9.0, 0.0), sp)
            note(agent, "press_gk_arc")
            Action.go_to_point(agent, target, max_dash_power=100.0)
            return
        elif role == 1:
            target = _clamp_to_pitch(Vector2D(half - 12.0, 8.0), sp)
            note(agent, "press_gk_flank")
            Action.go_to_point(agent, target, max_dash_power=95.0)
            return
        elif role == 2:
            target = _clamp_to_pitch(Vector2D(half - 12.0, -8.0), sp)
            note(agent, "press_gk_flank")
            Action.go_to_point(agent, target, max_dash_power=95.0)
            return
        else:
            target = _clamp_to_pitch(Vector2D(half - 18.0, 0.0), sp)
            note(agent, "press_gk_mid")
            Action.go_to_point(agent, target, max_dash_power=90.0)
            return

    # ── 2. GEGENPRESSING: opponent has the ball ───────────────────────────────
    opp_has_ball = (not wm.kickable_teammate_existance
                    and opp_steps < mate_steps)

    if opp_has_ball:
        if role == 0:
            # Primary presser: tackle if reasonable probability, especially in our half
            tackle_prob = wm.self.tackle_probability
            tackle_thresh = 0.35 if ball.x() < 0.0 else 0.50
            if tackle_prob > tackle_thresh or (wm.ball.dist_from_self < 1.6 and tackle_prob > 0.25):
                tackle_dir = ((ball - wm.self.position).th() - wm.self.body_direction).degree()
                while tackle_dir > 180.0:
                    tackle_dir -= 360.0
                while tackle_dir < -180.0:
                    tackle_dir += 360.0
                note(agent, "tackle")
                Action.tackle(agent, direction=tackle_dir, foul=False)
                return

            # Close down and contain the ball carrier directly
            press = _press_point(agent)
            note(agent, "press")
            Action.go_to_point(agent, press, max_dash_power=100.0)
            return

        elif role == 1:
            # 2nd defender: steps up to intercept forward passes and keep opponent
            # far away from our goal post
            cover = _clamp_to_pitch(_cover_point(agent), sp)
            note(agent, "cover_high")
            Action.go_to_point(agent, cover, max_dash_power=95.0)
            return

        elif role == 2:
            # Central shield: held outside the penalty box (>= -33m) to stop penetration
            if ball.x() < 5.0:
                box_x = max(-33.0, min(home.x(), ball.x() - 3.0))
                box_y = home.y() * 0.5
                target = _clamp_to_pitch(Vector2D(box_x, box_y), sp)
            else:
                target = home
            note(agent, "shield")
            Action.go_to_point(agent, target, max_dash_power=_dash_power(agent))
            return

        else:
            # role 3: deep anchor, held outside the penalty box (>= -35m)
            if ball.x() < 5.0:
                anchor_x = max(-35.0, min(home.x(), ball.x() - 5.0))
                target   = _clamp_to_pitch(Vector2D(anchor_x, 0.0), sp)
            else:
                target = home
            note(agent, "anchor_def")
            Action.go_to_point(agent, target, max_dash_power=_dash_power(agent))
            return

    # ── 3. POSITIONAL / ATTACKING PLAY: teammate has the ball ─────────────────
    if wm.kickable_teammate_existance:
        # A) ATTACKING PHASE (ball in attacking half/third):
        # SWARM the opponent goalmouth, crowd the keeper, and hunt rebounds/fumbles!
        if ball.x() > 10.0:
            if role == 1:
                # Far post crasher: right at 6-yard box on far post, ready for rebounds / tap-ins
                crash_x = min(half - 2.5, wm.offside_line_x - 0.8)
                crash_y = 3.5 if ball.y() <= 0.0 else -3.5
                target = _clamp_to_pitch(Vector2D(crash_x, crash_y), sp, wm.offside_line_x)
                note(agent, "crash_far_post")
                Action.go_to_point(agent, target, max_dash_power=100.0)
                return

            elif role == 2:
                # Near post / keeper crowder: right in front of keeper to force fumbles
                crash_x = min(half - 3.5, wm.offside_line_x - 0.8)
                crash_y = 1.2 if ball.y() > 0.0 else -1.2
                target = _clamp_to_pitch(Vector2D(crash_x, crash_y), sp, wm.offside_line_x)
                note(agent, "crash_near_post")
                Action.go_to_point(agent, target, max_dash_power=100.0)
                return

            else:
                # Role 3: edge of box anchor — blasts rebounds back at goal and locks opponent in
                lock_x = min(half - 12.0, max(15.0, ball.x() - 4.0))
                target = _clamp_to_pitch(Vector2D(lock_x, 0.0), sp)
                note(agent, "rebound_anchor")
                Action.go_to_point(agent, target, max_dash_power=_dash_power(agent))
                return

        # B) BUILD-UP PHASE: Juego de Posición progression triangles
        if role == 1:
            sup_x = min(
                max(ball.x() + 10.0, home.x() + 12.0),
                wm.offside_line_x - 1.5
            )
            target = _clamp_to_pitch(
                Vector2D(sup_x, home.y()), sp, wm.offside_line_x)
            note(agent, "support_fwd")
            Action.go_to_point(agent, target, max_dash_power=_dash_power(agent))
            return

        elif role == 2:
            sup_x = min(
                max(ball.x() + 6.0, home.x() + 8.0),
                wm.offside_line_x - 1.5
            )
            sup_y = home.y() * 0.7 + ball.y() * 0.3
            target = _clamp_to_pitch(
                Vector2D(sup_x, sup_y), sp, wm.offside_line_x)
            note(agent, "support_lat")
            Action.go_to_point(agent, target, max_dash_power=_dash_power(agent))
            return

        else:
            anchor_x = min(home.x(), ball.x() - 5.0)
            target   = _clamp_to_pitch(Vector2D(anchor_x, home.y()), sp)
            note(agent, "anchor")
            Action.go_to_point(agent, target, max_dash_power=_dash_power(agent))
            return

    # ── 4. DEFAULT: formation home slot ──────────────────────────────────────
    note(agent, "home")
    Action.go_to_point(agent, home, max_dash_power=_dash_power(agent))


# ── Main Agent Class ──────────────────────────────────────────────────────────

class Agent1(StarterAgent):
    """
    Search-based football agent: Minimax + Alpha-Beta Pruning
    with real-world tactical principles.

    Heuristic V(s)
    ──────────────
      + xG (goal angle at ball / target position)
      + Passing lane openness (Sector2D clearance check)
      + Local numerical superiority near target
      − Turnover risk (opponent distance to target)
      − Defensive exposure (opponent distance to threat point)

    On-ball (maximiser)
    ────────────────────
    1. Shoot: fast-path if inside SHOOT_RANGE, aim away from keeper.
    2. Alpha-beta over {pass×N, dribble×3, hold, clear}:
         maximise score(act) − opponent_counter_threat(act).

    Off-ball (self-organised roles, full-state world model)
    ───────────────────────────────────────────────────────
    Gegenpressing (opponent has ball):
      role 0 → press / tackle
      role 1 → block forward passing lane
      role 2+ → hold defensive shape

    Positional Play (teammate has ball):
      role 1 → forward diagonal support (Juego de Posición)
      role 2 → lateral / safety option
      role 3 → anchor / rest-defense behind ball

    Budget guard: search halts when remaining_ms < BUDGET_RESERVE
    or decision_remaining_ms < 50, always returning best-so-far.
    """

    def on_ball(self, agent) -> None:
        wm   = agent.wm
        opps = [o for o in wm.opponents if o.uniform_number > 0]
        nearest_opp = min((o.dist_from_self for o in opps), default=1000.0)

        # ── 1. Shoot if in range ──────────────────────────────────────────────
        shoot = _shoot_candidate(agent)
        if shoot is not None:
            note(agent, "shoot", xg=round(_xg(wm.ball.position,
                                              agent.server_params), 2))
            Action.kick_one_step(agent, shoot[1])
            return

        # ── 1b. Emergency clearance in deep defensive danger ──────────────────
        if wm.ball.position.x() < -22.0 and nearest_opp < 3.5:
            note(agent, "danger_clear")
            Action.clear(agent)
            return

        # ── 2. Build candidates ───────────────────────────────────────────────
        candidates = []
        candidates.extend(_pass_candidates(agent))
        candidates.extend(_dribble_candidates(agent))
        # advance_ball: push ball 30m up the clearest lane — good when no
        # good forward pass/dribble exists but we need to progress.
        candidates.append(('advance',))
        candidates.append(('hold',))
        candidates.append(('clear',))

        # ── 3. Alpha-beta minimax (MAX ply with node ordering) ────────────────
        _, best = _max_value(agent, candidates, -math.inf, math.inf)

        # ── 4. Execute best action ────────────────────────────────────────────
        if best is None:
            note(agent, "clear_fallback")
            Action.clear(agent)
            return

        kind = best[0]

        if kind == 'pass':
            note(agent, "pass")
            Action.kick(agent, best[1], PASS_ARRIVE)

        elif kind == 'dribble':
            note(agent, "dribble")
            # If opponent is very close, kick it ahead instead of dribbling
            if nearest_opp < COMFORT_DIST:
                Action.kick(agent, best[1], 2)
            else:
                Action.dribble(agent, best[1])

        elif kind == 'advance':
            note(agent, "advance")
            Action.advance_ball(agent)

        elif kind == 'hold':
            note(agent, "hold")
            Action.hold(agent)

        else:
            note(agent, "clear")
            Action.clear(agent)

    def off_ball(self, agent) -> None:
        _off_ball_decision(agent)


# ── Dummy Agent2 ──────────────────────────────────────────────────────────────

class Agent2(StarterAgent):
    def on_ball(self, agent) -> None:
        return None

    def off_ball(self, agent) -> None:
        return None

# STARTER CODE ENDS HERE #
