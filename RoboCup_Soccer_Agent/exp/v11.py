# Agent1 = final submission.
#
# ON BALL : one-ply expectimax / H-minimax over sampled actions.
#   MAX  = our candidate actions {shoot(k aims), pass(teammate x lead point
#          x pace), dribble(dir x length), hold, clear}
#   MIN  = the opponent's best reply to that action: the earliest opponent
#          (or keeper) that can intercept the ball path.  The margin between
#          our arrival time and theirs gives P(success) (chance node).
#   Leaf = weighted linear evaluation  w1*progress + w2*shot + w3*space.
#   A second ply is searched for the best passes (receiver's own shot /
#   dribble), inside a time budget derived from agent.budget.
# OFF BALL: all players compute the same joint role assignment from the
#   full state (no communication): chaser / presser / cover / markers in
#   defence (min-cost assignment by exhaustive search over permutations),
#   and support spots sampled with Tools.points_around in attack.

import itertools
import math

from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

INF = float("inf")

# ── tunables ──────────────────────────────────────────────────────────────
TACKLE_P = 0.80        # tackle whenever the chance is at least this
TACKLE_P_PRESS = 0.50  # presser near our goal accepts lower odds
GOAL_V = 6.0           # value of a goal in evaluation units
SEARCH_MS = 25.0       # cap on one on-ball decision
W_X = 2.6              # evaluation weight: progress
W_SHOT = 2.2           # evaluation weight: shooting chance
W_SPACE = 0.35         # evaluation weight: free space
SHOOT_P = 0.30          # shoot whenever P(goal) exceeds this
GK_REACH = 1.2         # keeper catch reach used in the shot model
GK_SLACK = 2.2         # keeper slack at which P(goal) = 0.5
DANGER_X = 28.0        # ball this close to our goal line = danger mode
SPEC_P = 0.18          # old-model threshold for a speculative shot
SUP_FWD = 2.0          # support: reward for being ahead of the ball


# ── tiny geometry on tuples ───────────────────────────────────────────────
def _xy(v):
    return (v.x(), v.y())


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _unit(dx, dy):
    n = math.hypot(dx, dy)
    if n < 1e-9:
        return (0.0, 0.0)
    return (dx / n, dy / n)


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _norm180(a):
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


def _deg(bd):
    if bd is None:
        return 0.0
    if isinstance(bd, (int, float)):
        return float(bd)
    f = getattr(bd, "degree", None)
    return float(f()) if callable(f) else float(bd)


def _seg(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    den = dx * dx + dy * dy
    if den < 1e-9:
        return _d(p, a)
    t = _clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / den, 0.0, 1.0)
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _sig(x):
    if x > 30:
        return 1.0
    if x < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


# ── state snapshot ────────────────────────────────────────────────────────
class _S:
    """Everything the decision needs, as plain tuples (fast in loops)."""

    def __init__(self, agent):
        wm = agent.wm
        sp = agent.server_params
        self.half = sp.pitch_half_length
        self.hw = sp.pitch_half_width
        self.gw = sp.goal_width
        self.decay = sp.ball_decay
        self.bmax = sp.ball_speed_max
        self.vmax = getattr(sp, "player_speed_max", 1.05) or 1.05
        self.ball = _xy(wm.ball.position)
        self.bvel = _xy(wm.ball.velocity)
        self.me = _xy(wm.self.position)
        self.unum = wm.self.uniform_number
        self.body = _deg(wm.self.body_direction)
        self.mates = []          # (unum, pos, vel) field teammates (not me)
        for t in wm.teammates:
            if t.uniform_number > 0 and not t.is_goalie:
                self.mates.append((t.uniform_number, _xy(t.position), _xy(t.velocity)))
        self.opps = []           # (unum, pos, vel, body) field opponents
        self.gk = None
        for o in wm.opponents:
            if o.uniform_number <= 0:
                continue
            if o.is_goalie:
                self.gk = _xy(o.position)
            else:
                self.opps.append((o.uniform_number, _xy(o.position), _xy(o.velocity),
                                  _deg(o.body_direction)))
        self.off_x = wm.offside_line_x
        self.opp_pos = [o[1] for o in self.opps]
        self.dpow = [self.decay ** i for i in range(64)]

    def nearest_opp(self, p):
        return min((_d(p, o) for o in self.opp_pos), default=50.0)

    # ball path for a kick from `src` along `u` with first speed v0
    def path(self, src, u, v0, n=40):
        pts = []
        x, y = src
        v = v0
        for _ in range(n):
            x += u[0] * v
            y += u[1] * v
            v *= self.decay
            pts.append((x, y))
            if v < 0.25:
                break
        return pts

    def in_their_box(self, p):
        return p[0] > self.half - 16.5 and abs(p[1]) < 20.16

    def opp_first(self, pts, slack=0.0):
        """MIN reply: earliest cycle any opponent (keeper included) reaches
        the path.  Returns (t, point) or (INF, None)."""
        best_t, best_p = INF, None
        vm = self.vmax
        for _, o, ov, _b in self.opps:
            ox, oy = o[0] + ov[0], o[1] + ov[1]
            for t, b in enumerate(pts, 1):
                if t >= best_t:
                    break
                d = math.hypot(ox - b[0], oy - b[1]) - 1.15 - slack
                if d <= vm * t:
                    best_t, best_p = t, b
                    break
        if self.gk is not None:
            g = self.gk
            for t, b in enumerate(pts, 1):
                if t >= best_t:
                    break
                r = 1.9 if self.in_their_box(b) else 1.15
                if math.hypot(g[0] - b[0], g[1] - b[1]) - r - slack <= vm * t:
                    best_t, best_p = t, b
                    break
        return best_t, best_p

    def our_first(self, pos, vel, pts, delay=1):
        px, py = pos[0] + vel[0], pos[1] + vel[1]
        vm = self.vmax
        for t, b in enumerate(pts, 1):
            d = math.hypot(px - b[0], py - b[1]) - 0.9
            if d <= vm * max(0, t - delay):
                return t, b
        return INF, None

    # ── evaluation (weighted linear sum of features) ──────────────────────
    def shot_feature(self, p):
        """Cheap shot quality at p in [0, 1]."""
        dg = math.hypot(self.half - p[0], p[1])
        if dg > 26.0 or p[0] < self.half - 30.0:
            return 0.0
        ang = abs(math.atan2(self.gw / 2.0, max(0.5, dg)))   # half angle
        f = (1.0 - dg / 26.0) * min(1.0, ang / 0.35)
        if self.gk is not None:
            # keeper far from the line ball-goal opens the goal
            off = _seg(self.gk, p, (self.half, 0.0))
            f *= 0.55 + 0.45 * min(1.0, off / 3.0)
        return f

    def value(self, p, exclude=None):
        """Leaf evaluation of us holding the ball at p."""
        x = p[0] / self.half
        near = self.nearest_opp(p)
        v = W_X * x + W_SHOT * self.shot_feature(p) + W_SPACE * min(near, 8.0) / 8.0
        v -= 0.25 * max(0.0, abs(p[1]) - 20.0) / 14.0
        if p[0] < -self.half + 20.0 and abs(p[1]) < 20.0:
            v -= 0.4
        return v

    def lose_value(self, p):
        """Leaf evaluation of the opponent winning the ball at p."""
        f = (p[0] + self.half) / (2.0 * self.half)      # 0 at our goal line
        v = -0.8 - 1.6 * (1.0 - f)
        if p[0] < -self.half + 18.0 and abs(p[1]) < 22.0:
            v -= 1.5
        return v


# ── shooting ──────────────────────────────────────────────────────────────
def _kick_speed(agent, s, target):
    """Best one-touch launch speed toward target."""
    try:
        wm = agent.wm
        ang = math.degrees(math.atan2(target[1] - s.ball[1], target[0] - s.ball[0]))
        v = Tools.calc_max_velocity(ang, wm.self.kick_rate, wm.ball.velocity,
                                    agent.server_params)
        r = v.r() if hasattr(v, "r") else float(v)
        return min(s.bmax, r)
    except Exception:
        return 2.2


def _best_shot(agent, s):
    """MAX over aim points of the goal mouth, MIN = keeper / defenders.

    Keeper slack g = max_t (t - (|keeper - ball_t| - GK_REACH)): calibrated
    on our own replays, shots with g <= ~1 score, g >= 3 are always caught.
    Returns (prob, target, one_touch)."""
    c = s.ball
    dg = math.hypot(s.half - c[0], c[1])
    if dg > 26.0 or c[0] < s.half - 30.0:
        return 0.0, None, True
    post = s.gw / 2.0 - 0.6
    near = s.nearest_opp(c)
    best = (0.0, None, True)
    gk = s.gk
    for k in range(13):
        ty = -post + 2.0 * post * k / 12.0
        tgt = (s.half + 1.0, ty)
        u = _unit(tgt[0] - c[0], tgt[1] - c[1])
        v1 = _kick_speed(agent, s, tgt)
        one, v0, lag = True, v1, 0
        if v1 < 2.4 and near > 4.0:
            v0, one, lag = s.bmax * 0.95, False, 1
        if v0 < 1.8:
            continue
        pts = []
        x, y, v = c[0], c[1], v0
        for _ in range(30):
            x += u[0] * v
            y += u[1] * v
            v *= s.decay
            pts.append((x, y))
            if x >= s.half:
                break
        if pts[-1][0] < s.half:
            continue
        g = -INF
        if gk is not None:
            for t, b in enumerate(pts, 1):
                g = max(g, (t + lag) - (math.hypot(gk[0] - b[0], gk[1] - b[1]) - GK_REACH))
        f = -INF
        for _, o, ov, _b in s.opps:
            for t, b in enumerate(pts, 1):
                f = max(f, (t + lag) - (math.hypot(o[0] + ov[0] - b[0], o[1] + ov[1] - b[1]) - 1.0) / s.vmax)
        p = _sig(-1.5 * (g - GK_SLACK)) * _sig(-2.0 * (f + 0.5))
        p *= _clamp((post + 0.6 - abs(ty)) / 0.8, 0.3, 1.0)
        if p > best[0]:
            best = (p, tgt, one)
    return best


def _spec_shot(agent, s):
    """Speculative long shot model: ends a stalled attack at their keeper."""
    c = s.ball
    dg = math.hypot(s.half - c[0], c[1])
    if dg > 28.0 or c[0] < s.half - 32.0:
        return 0.0, None, True
    post = s.gw / 2.0 - 0.7
    near = s.nearest_opp(c)
    best = (0.0, None, True)
    for k in range(11):
        ty = -post + 2.0 * post * k / 10.0
        tgt = (s.half + 0.5, ty)
        u = _unit(tgt[0] - c[0], tgt[1] - c[1])
        v1 = _kick_speed(agent, s, tgt)
        one = True
        v0 = v1
        if v1 < 2.4 and near > 3.5:
            v0, one = s.bmax * 0.97, False       # spend a touch to go faster
        if v0 < 1.6:
            continue
        pts = s.path(c, u, v0, 30)
        cross = None
        for t, b in enumerate(pts, 1):
            if b[0] >= s.half:
                cross = t
                break
        if cross is None:
            continue
        pts = pts[:cross]
        slack_t = 0 if one else 2
        # MIN: keeper and field players
        worst = INF
        if s.gk is not None:
            g = s.gk
            for t, b in enumerate(pts, 1):
                need = (math.hypot(g[0] - b[0], g[1] - b[1]) - 1.9) / 1.0
                worst = min(worst, (t + slack_t) - need)
        for _, o, ov, _b in s.opps:
            for t, b in enumerate(pts, 1):
                need = (math.hypot(o[0] + ov[0] - b[0], o[1] + ov[1] - b[1]) - 1.15) / s.vmax
                worst = min(worst, (t + slack_t) - need)
        # worst > 0 means someone gets there in time; margin = -worst
        m = -worst
        # direction noise grows with distance: aim well inside the post
        edge = post + 0.7 - abs(ty)
        noise = 0.06 * _d(c, tgt)
        p = _sig(1.6 * (m - 0.5)) * _clamp((edge + 0.3) / max(0.4, noise + 0.3), 0.0, 1.0)
        p *= _clamp(1.15 - dg / 30.0, 0.0, 1.0)
        if p > best[0]:
            best = (p, tgt, one)
    return best


# ── on-ball search ────────────────────────────────────────────────────────
def _pass_cands(s):
    """(receiver, target) candidates: feet + sampled lead points."""
    out = []
    for un, m, mv in s.mates:
        onside = m[0] < s.off_x - 0.3 or m[0] < s.ball[0] or m[0] < 0.0
        if not onside:
            continue
        out.append((un, m, mv, m))
        for r in (3.0, 6.0):
            for q in Tools.points_around(Vector2D(m[0], m[1]), r, 8):
                t = (q.x(), q.y())
                if abs(t[0]) > s.half - 1.0 or abs(t[1]) > s.hw - 1.0:
                    continue
                if t[0] < m[0] - 2.0 and r > 3.0:
                    continue                      # no long backward leads
                out.append((un, m, mv, t))
    return out


def _eval_pass(s, cand, deep):
    un, m, mv, t = cand
    c = s.ball
    dist = _d(c, t)
    if dist < 3.0 or dist > 38.0:
        return None
    u = _unit(t[0] - c[0], t[1] - c[1])
    best = None
    for n in (int(dist / 2.6) + 1, int(dist / 2.0) + 2, int(dist / 1.5) + 2):
        if n < 1:
            continue
        v0 = dist * (1.0 - s.decay) / (1.0 - s.dpow[min(n, 63)])
        if v0 > s.bmax * 0.98 or v0 < 0.8:
            continue
        pts = s.path(c, u, v0, 45)
        # ball leaving the pitch counts as a loss at that point
        for i, b in enumerate(pts):
            if abs(b[0]) > s.half or abs(b[1]) > s.hw:
                pts = pts[:i]
                break
        if not pts:
            continue
        tr, pr = s.our_first(m, mv, pts, delay=1)
        if tr == INF:
            continue
        to, po = s.opp_first(pts[:tr + 2])
        margin = (to - tr) if to < INF else 6.0
        p = _sig(1.3 * (margin - 1.0))
        if pr[0] > s.off_x + 0.5 and m[0] > 0.0:
            p *= 0.6                               # receiver runs offside-ish
        val = s.value(pr)
        if deep:
            val = max(val, s.shot_feature(pr) * 0.45 * GOAL_V)
        lose = s.lose_value(po if po is not None else t)
        ev = p * val + (1.0 - p) * lose
        if best is None or ev > best[0]:
            best = (ev, t, n, p, pr)
    return best


def _eval_dribble(s, q):
    c = s.ball
    L = _d(c, q)
    u = _unit(q[0] - c[0], q[1] - c[1])
    # turning cost when the body is not aligned
    diff = abs(_norm180(math.degrees(math.atan2(u[1], u[0])) - s.body))
    turn = 0 if diff < 20 else (1 if diff < 70 else 2)
    steps = int(L / 0.65) + 1 + turn
    worst = INF
    loss_pt = q
    for k in range(1, steps + 1):
        f = max(0.0, (k - turn) / float(steps - turn)) if steps > turn else 1.0
        b = (c[0] + u[0] * L * f, c[1] + u[1] * L * f)
        for _, o, ov, _b in s.opps:
            need = (math.hypot(o[0] + ov[0] - b[0], o[1] + ov[1] - b[1]) - 1.6) / s.vmax
            m = need - k
            if m < worst:
                worst, loss_pt = m, b
        if s.gk is not None and s.in_their_box(b):
            need = (_d(s.gk, b) - 2.0) / s.vmax
            if need - k < worst:
                worst, loss_pt = need - k, b
    p = _sig(1.2 * (worst + 0.5))
    return p * s.value(q) + (1.0 - p) * s.lose_value(loss_pt), p


def _on_ball(agent):
    s = _S(agent)
    budget = agent.budget
    t0 = budget.decision_remaining_ms
    allow = min(SEARCH_MS, max(3.0, (budget.remaining_ms - 3000.0) / 400.0))
    c = s.ball
    near = s.nearest_opp(c)

    # 1. shot (terminal: goal / keeper ball)
    ps, tgt, one = _best_shot(agent, s)
    shot_ev = ps * GOAL_V + (1.0 - ps) * (-0.3)

    acts = []
    if tgt is not None:
        acts.append((shot_ev, "shoot", tgt, one))

    # 2. passes (MIN = earliest interceptor), second ply for the deep ones
    for cand in _pass_cands(s):
        if t0 - budget.decision_remaining_ms > allow:
            break
        r = _eval_pass(s, cand, deep=True)
        if r is not None:
            acts.append((r[0] + 0.05, "pass", r[1], r[2], r[3]))

    # 3. dribbles
    gdir = math.atan2(-c[1], s.half - c[0])
    for off in (0.0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6):
        for L in (3.0, 6.0):
            a = gdir + off
            q = (c[0] + L * math.cos(a), c[1] + L * math.sin(a))
            if abs(q[0]) > s.half - 1.0 or abs(q[1]) > s.hw - 1.0:
                continue
            ev, p = _eval_dribble(s, q)
            acts.append((ev, "dribble", q, p))

    # 4. hold / clear
    hold_ev = s.value(c) - 0.35 - (0.6 if near < 2.0 else 0.0)
    if c[0] > s.half - 20.0:
        hold_ev -= 1.0
    acts.append((hold_ev, "hold"))
    if c[0] < -s.half + 25.0:
        acts.append((s.lose_value((c[0] + 30.0, c[1])) + 0.9, "clear"))

    best = max(acts, key=lambda a: a[0])
    if c[0] < -s.half + 22.0 and near < 4.0:
        safe = [a for a in acts if a[1] == "pass" and a[4] > 0.85 and a[2][0] > c[0]]
        best = max(safe, key=lambda a: a[0]) if safe else (0.0, "clear")
    if tgt is not None and ps > SHOOT_P and best[1] != "shoot":
        best = (shot_ev, "shoot", tgt, one)
    elif best[1] != "shoot":
        p2, t2, o2 = _spec_shot(agent, s)
        if t2 is not None and p2 > SPEC_P:
            best = (0.0, "shoot", t2, o2)
            note(agent, "spec_shot", p=round(p2, 2))
    k = best[1]
    if k == "shoot":
        note(agent, "shoot", p=round(ps, 2))
        if best[3]:
            Action.kick_one_step(agent, Vector2D(best[2][0], best[2][1]))
        else:
            Action.kick(agent, Vector2D(best[2][0], best[2][1]), 1, accept_late=10)
    elif k == "pass":
        note(agent, "pass", p=round(best[4], 2))
        Action.kick(agent, Vector2D(best[2][0], best[2][1]), best[3], accept_late=3)
    elif k == "dribble":
        note(agent, "dribble", p=round(best[3], 2))
        Action.dribble(agent, Vector2D(best[2][0], best[2][1]))
    elif k == "clear":
        note(agent, "clear")
        Action.clear(agent)
    else:
        note(agent, "hold")
    Action.hold(agent)          # fallback (ignored if something was emitted)


# ── off ball ──────────────────────────────────────────────────────────────
def _dash(agent, urgent):
    st = agent.wm.self.stamina / agent.server_params.stamina_max
    if urgent:
        return 100.0 if st > 0.25 else 70.0
    if st > 0.7:
        return 90.0
    if st > 0.5:
        return 65.0
    return 40.0


def _tackle_dir(agent, s):
    """Tackle direction relative to body: push the ball upfield / wide."""
    tx = s.half
    ty = s.ball[1] * 1.6
    want = math.degrees(math.atan2(ty - s.ball[1], tx - s.ball[0]))
    rel = _norm180(want - s.body)
    return _clamp(rel, -90.0, 90.0)


def _field(agent, s):
    wm = agent.wm
    out = [(s.unum, s.me, wm.intercept_table.self_reach_steps)]
    for t in wm.teammates:
        if t.uniform_number > 0 and not t.is_goalie:
            r = getattr(t, "ball_reach_steps", None)
            out.append((t.uniform_number, _xy(t.position), 99 if r is None else r))
    return out


def _assign(players, targets):
    """Exhaustive min-cost assignment (<= 4! permutations)."""
    best, best_c = None, INF
    n = min(len(players), len(targets))
    for perm in itertools.permutations(range(len(players)), n):
        c = 0.0
        for j in range(n):
            c += _d(players[perm[j]][1], targets[j][1]) * targets[j][2]
            if c >= best_c:
                break
        if c < best_c:
            best_c, best = c, perm
    res = {}
    if best is not None:
        for j in range(n):
            res[players[best[j]][0]] = targets[j]
    return res


def _defend(agent, s, field, opp_kick):
    wm = agent.wm
    half = s.half
    G = (-half, 0.0)
    it = wm.intercept_table
    opp_steps = it.first_opponent_reach_steps
    bp = _xy(Tools.inertia_point(wm.ball.position, wm.ball.velocity,
                                 min(opp_steps, 20), s.decay))
    tp = wm.self.tackle_probability
    fp = getattr(wm.self, "foul_probability", 0.0) or 0.0

    # dangerous opponents (not the one on the ball), ranked by goal threat
    carrier = min(s.opps, key=lambda o: _d(o[1], bp), default=None)
    others = [o for o in s.opps if carrier is None or o[0] != carrier[0]]
    others.sort(key=lambda o: _d(o[1], G) - 0.3 * max(0.0, bp[0] - o[1][0]))

    ug = _unit(G[0] - bp[0], G[1] - bp[1])
    dbg = _d(bp, G)
    box = bp[0] < -half + DANGER_X
    if box:
        # danger mode: block the shot line, mark central runners ball-side
        press_pt = (bp[0] + ug[0] * 0.6, bp[1] + ug[1] * 0.6)
        cover_pt = (bp[0] + ug[0] * 2.8, bp[1] + ug[1] * 2.8)
        targets = [("press", press_pt, 1.6), ("block", cover_pt, 1.2)]
        cen = [o for o in others if o[1][0] < -half + 30.0 and abs(o[1][1]) < 16.0]
        cen.sort(key=lambda o: _d(o[1], G))
        for o in cen[:2]:
            p = o[1]
            uo = _unit(G[0] - p[0], G[1] - p[1])
            ub = _unit(bp[0] - p[0], bp[1] - p[1])
            dx, dy = 0.45 * uo[0] + 0.55 * ub[0], 0.45 * uo[1] + 0.55 * ub[1]
            nn = math.hypot(dx, dy) or 1.0
            targets.append(("mark", (p[0] + 1.1 * dx / nn, p[1] + 1.1 * dy / nn), 0.9))
        if len(targets) < 4:
            targets.append(("guard", (-half + 6.0, _clamp(bp[1] * 0.2, -3.0, 3.0)), 0.8))
        if len(targets) < 4:
            targets.append(("guard2", (-half + 10.0, _clamp(-bp[1] * 0.3, -6.0, 6.0)), 0.7))
    else:
        press_pt = (bp[0] + ug[0] * 1.0, bp[1] + ug[1] * 1.0)
        cov = _clamp(dbg * 0.3, 3.0, 7.0)
        cover_pt = (bp[0] + ug[0] * cov, bp[1] + ug[1] * cov)
        targets = [("press", press_pt, 1.6), ("cover", cover_pt, 1.0)]
        for o in others[:2]:
            p = o[1]
            uo = _unit(G[0] - p[0], G[1] - p[1])
            ub = _unit(bp[0] - p[0], bp[1] - p[1])
            off = _clamp(1.2 + 0.08 * (_d(p, G) - 12.0), 1.2, 3.5)
            mx = p[0] + off * (0.7 * uo[0] + 0.3 * ub[0])
            my = p[1] + off * (0.7 * uo[1] + 0.3 * ub[1])
            targets.append(("mark", (mx, my), 0.8))
    while len(targets) < len(field):
        targets.append(("sweep", (max(-half + 6.0, min(bp[0] - 12.0, -half + 22.0)),
                                  bp[1] * 0.3), 0.6))

    for i, (lab, p, w) in enumerate(targets):
        targets[i] = (lab, (_clamp(p[0], -half + 1.5, half - 1.0),
                            _clamp(p[1], -s.hw + 1.0, s.hw - 1.0)), w)

    roles = _assign(field, targets)
    lab, tgt, _w = roles.get(s.unum, ("sweep", cover_pt, 1.0))

    if opp_kick and fp < 0.5:
        thr = TACKLE_P
        if box and lab in ("press", "block"):
            thr = TACKLE_P_PRESS
        if tp >= thr:
            note(agent, "tackle", tp=round(tp, 2))
            Action.tackle(agent, _tackle_dir(agent, s), False)
            return

    if lab == "press":
        db = _d(s.me, s.ball)
        my_steps = it.self_reach_steps
        if not opp_kick and my_steps <= opp_steps + 1:
            note(agent, "press_int")
            Action.intercept(agent)
            return
        if opp_kick and db < 2.5:
            note(agent, "press_close")
            Action.go_to_point(agent, Vector2D(s.ball[0], s.ball[1]), 100.0, 0.3)
            return
        note(agent, "press")
        Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]), 100.0, 0.4)
        return

    note(agent, lab)
    Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]),
                       _dash(agent, _d(s.me, tgt) > 3.0), 0.6)


def _support(agent, s, field):
    """Attack: sample spots round the formation slot, pick the best open,
    onside one, keeping spacing from teammates.  The rearmost player is the
    safety."""
    half = s.half
    c = s.ball
    home = Tools.home_position(agent)
    hx, hy = home.x(), home.y()
    order = sorted(field, key=lambda f: (f[1][0], f[0]))
    if order[0][0] == s.unum and c[0] > -25.0:
        tx = _clamp(min(hx, c[0] - 12.0), -half + 10.0, 5.0)
        ty = _clamp(c[1] * 0.4, -12.0, 12.0)
        note(agent, "safety")
        Action.go_to_point(agent, Vector2D(tx, ty), _dash(agent, False), 1.0)
        return
    others = [f[1] for f in field if f[0] != s.unum]
    cands = [(hx, hy)]
    for r in (5.0, 10.0):
        for q in Tools.points_around(Vector2D(hx, hy), r, 8):
            cands.append((q.x(), q.y()))
    for q in Tools.points_around(Vector2D(c[0], c[1]), 12.0, 10):
        cands.append((q.x(), q.y()))
    best, bp = -INF, (hx, hy)
    for p in cands:
        if abs(p[0]) > half - 2.0 or abs(p[1]) > s.hw - 2.0:
            continue
        if p[0] > s.off_x - 1.0:
            continue
        dd = _d(p, c)
        if dd < 4.0:
            continue
        lane = min((_seg(o, c, p) for o in s.opp_pos), default=10.0)
        near = s.nearest_opp(p)
        sc = 0.9 * min(lane, 5.0) / 5.0 + 0.6 * min(near, 8.0) / 8.0
        sc += SUP_FWD * (p[0] - c[0]) / 20.0
        sc += 1.5 * s.shot_feature(p)
        sc -= abs(dd - 14.0) / 20.0
        sc -= 0.04 * _d(p, s.me)
        for q in others:
            dq = _d(p, q)
            if dq < 8.0:
                sc -= 0.8 * (8.0 - dq) / 8.0
        if sc > best:
            best, bp = sc, p
    note(agent, "support")
    Action.go_to_point(agent, Vector2D(bp[0], bp[1]), _dash(agent, False), 1.0)


def _off_ball(agent):
    wm = agent.wm
    s = _S(agent)
    it = wm.intercept_table
    opp_kick = wm.kickable_opponent_existance
    mate_kick = wm.kickable_teammate_existance
    opp_steps = it.first_opponent_reach_steps
    field = _field(agent, s)

    if opp_kick and not mate_kick and wm.self.tackle_probability >= 0.9:
        note(agent, "tackle", tp=round(wm.self.tackle_probability, 2))
        Action.tackle(agent, _tackle_dir(agent, s), False)
        return

    # chaser: the fastest of us, if we reach the loose ball first
    if not mate_kick and not opp_kick:
        f = min(field, key=lambda x: (x[2], x[0]))
        if f[2] <= opp_steps or f[2] <= 2:
            if f[0] == s.unum:
                note(agent, "intercept")
                Action.intercept(agent)
                return
            # second-fastest also runs when the race is close
            rest = sorted(field, key=lambda x: (x[2], x[0]))
            if (len(rest) > 1 and rest[1][0] == s.unum
                    and rest[1][2] <= opp_steps + 1 and f[2] >= opp_steps - 1):
                note(agent, "intercept2")
                Action.intercept(agent)
                return

    our = min(it.self_reach_steps, it.first_teammate_reach_steps)
    if mate_kick or (not opp_kick and our < opp_steps):
        _support(agent, s, field)
    else:
        _defend(agent, s, field, opp_kick)


def _err(agent, e):
    tb = e.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    note(agent, "ERR %s L%d %s" % (type(e).__name__,
                                   tb.tb_lineno if tb else -1, str(e)[:60]))


class Agent1(StarterAgent):
    def on_ball(self, agent) -> None:
        try:
            _on_ball(agent)
        except Exception as e:
            _err(agent, e)
            Action.hold(agent)

    def off_ball(self, agent) -> None:
        try:
            _off_ball(agent)
        except Exception as e:
            _err(agent, e)
            Action.go_to_point(agent, Tools.home_position(agent), 80.0)


class Agent2(StarterAgent):
    def on_ball(self, agent) -> None:
        return None

    def off_ball(self, agent) -> None:
        return None
