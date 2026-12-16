# Your agent goes here. The Agent1 class must hold your final submission.
#
# Design summary (for report.txt)
# --------------------------------
# ON BALL  : depth-limited H-minimax + alpha-beta over a small forward model
#            (course: adversarial search / depth-limited eval / iterative
#            deepening / move ordering).
#            MAX = {shoot, forward-biased pass, dribble+escape, hold, clear}.
#            MIN = intercept on flight path, else press/cover reply.
#            Leaves = quiescence (take the shot / model tackle risk).
#            Critical fix: hold must NOT inherit Eval's shot-chance term
#            (that made "stand in the box" beat actually shooting).
#            Root overrides: force shoot when P(shot) is real; never hold
#            with space — advance/dribble instead; refuse searched back-passes
#            when free.
# OFF BALL : identical joint role assignment from full state (no comms).
#            Defence roles: PRESS / BLOCK (carrier->open post) / COVER /
#            SWEEP / MARK — only one presses; others hold the goal side
#            (Helios/Cyrus block idea). Attack: one anchor stays; the rest
#            unmark into forward channels with dodge=True so markers do not
#            freeze them; spacing penalty stops ball-side clumping.

import itertools
import math
import random

from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

INF = float("inf")

CATCH_R = 1.08         # realistic kickable radius (~1.085m in rcssserver)
SAFETY = 0.15          # small margin so open passes aren't hallucinated as turnovers
FOUL_MAX = 2           # deliberate last-man fouls allowed per player (0 = never)
FOUL_COOLDOWN = 40     # cycles between two deliberate fouls by one player
SEARCH_CAP_MS = 220.0  # absolute cap on one on-ball search (wall clock)
MAX_DEPTH = 4          # my-action plies searched at most (time guard stops earlier)
BEAM = 6               # default candidate actions kept below the root

RECEIVE_R = 1.6        # receiver reach margin when running onto a pass
TURN_DEG = 60.0        # degrees a player can turn per cycle (conservative)
POSCOUNT_GAIN = 0.4    # metres of extra opponent reach per unseen cycle ...
POSCOUNT_MAX = 4.0     # ... capped here
Q_TACKLE = 2.2         # opponent this close to the carrier = volatile leaf
FORECAST_MS = 12.0     # cap for the off-ball pass forecast (wall clock)
FORECAST_EVERY = 4     # cycles between forecasts (cached in between)

# transposition-table bound flags
_EXACT, _LOWER, _UPPER = 0, 1, 2

# pass target offsets around a teammate (metres)
_OFFS = ((0.0, 0.0), (3.0, 0.0), (0.0, 3.0), (0.0, -3.0))

# sample offsets used for Voronoi-style spatial dominance around a point
_VOR = ((5.0, 0.0), (3.0, 3.5), (3.0, -3.5), (-2.0, 0.0))

# Zobrist table shared by all planners (cells of 1 m, so near-identical
# states reached through different move orders hash to the same key)
_ZRNG = random.Random(20240607)
_ZT = {}


def _zob(kind, p):
    k = (kind, int(round(p[0])), int(round(p[1])))
    z = _ZT.get(k)
    if z is None:
        z = _ZRNG.getrandbits(64)
        _ZT[k] = z
    return z


def _hkey(a):
    """History-heuristic key: action kind + coarse (6 m) target cell."""
    k = a[0]
    if k == "pass":
        return ("p", int(a[2][0] // 6.0), int(a[2][1] // 6.0))
    if k == "dribble":
        return ("d", int(a[1][0] // 6.0), int(a[1][1] // 6.0))
    return (k,)


def _norm180(a):
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


def _body_deg(bd):
    """Student WM exposes body_direction as a float (degrees), not AngleDeg."""
    if bd is None:
        return 0.0
    if isinstance(bd, (int, float)):
        return float(bd)
    deg = getattr(bd, "degree", None)
    if callable(deg):
        return float(deg())
    return float(bd)


def _bag(agent):
    """Per-player dict on the framework Memory object (it is NOT a dict).

    interface.py says agent.memory is a dict; the real object only has
    dash_distance_tables.  We hang a private dict on it with setattr."""
    m = agent.memory
    b = getattr(m, "_a3bag", None)
    if b is None:
        b = {}
        try:
            setattr(m, "_a3bag", b)
        except Exception:
            return {}
    return b


# ── small geometry helpers on plain (x, y) tuples (fast inside the search) ───

def _xy(p):
    return (p.x(), p.y())


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _unit(v):
    d = math.hypot(v[0], v[1])
    if d < 1e-9:
        return (0.0, 0.0)
    return (v[0] / d, v[1] / d)


def _seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    den = dx * dx + dy * dy
    if den < 1e-9:
        return _dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / den))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def _toward(p, q, step, stop=0.0):
    d = _dist(p, q)
    if d <= stop + 1e-9:
        return p
    m = min(step, d - stop)
    return (p[0] + (q[0] - p[0]) * m / d, p[1] + (q[1] - p[1]) * m / d)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ── shot model ────────────────────────────────────────────────────────────────

def _shot(p, gk, opps, half, gw):
    """Return (probability of scoring, aim point) for a shot from p.

    Aim at the post FARTHEST from the goalkeeper. Probability falls with
    distance, grows with the angle the goal subtends, shrinks when the
    keeper is close to the aim point or an opponent stands in the lane."""
    post = gw / 2.0 - 0.6
    if gk is not None:
        aim = (half, -post) if gk[1] >= 0.0 else (half, post)
        gap = abs(gk[1] - aim[1])
    else:
        aim = (half, -post) if p[1] >= 0.0 else (half, post)
        gap = gw / 2.0
    dist = _dist(p, (half, 0.0))
    if dist > 21.5:
        return 0.0, aim
    angle = 2.0 * math.atan((gw / 2.0) / max(dist, 0.5))
    p_angle = min(1.0, angle / 1.3)
    p_dist = max(0.0, 1.0 - dist / 24.0)
    gk_f = 0.35 + 0.65 * min(1.0, gap / (gw * 0.5))
    prob = p_angle * p_dist * gk_f
    if dist > 16.5 and gap < 4.2:
        prob *= 0.45                     # carry into the box if unguarded!
    for o in opps:
        if _seg_dist(o, p, aim) < 1.5:
            prob *= 0.25
            break
    return prob, aim


# ── forward model + alpha-beta ────────────────────────────────────────────────

class _Timeout(Exception):
    pass


class _Planner:
    """Minimax with alpha-beta pruning over a lightweight forward model.

    State s = (carrier_xy, teammates_xy_tuple, opponents_xy_tuple)
    with my team always attacking +x."""

    def __init__(self, agent, gk, off_x, allow_ms, max_depth=MAX_DEPTH,
                 beam=BEAM, body_deg=None, mvel=None, ounc=None):
        sp = agent.server_params
        self.half = sp.pitch_half_length
        self.w = sp.pitch_half_width
        self.gw = sp.goal_width
        self.decay = sp.ball_decay
        self.vmax = sp.ball_speed_max
        ps = getattr(sp, "player_speed_max", 1.05)
        self.v_opp = 0.85 * ps       # realistic average sprint speed with turns
        self.v_me = 0.90 * ps
        self.gk = gk
        self.off_x = off_x
        self.budget = agent.budget
        self.start = self.budget.decision_remaining_ms
        self.allow = allow_ms
        self.nodes = 0
        self.dpow = [self.decay ** t for t in range(0, 90)]
        self.pv = None
        self.depth_done = 0
        self.max_depth = min(MAX_DEPTH, max_depth)
        self.beam = beam
        self.body_deg = body_deg          # my body angle (root dribble turns)
        self.mvel = mvel or {}            # teammate pos -> velocity (lead passes)
        self.ounc = dict(ounc) if ounc else {}   # opponent pos -> extra reach (pos_count)
        self.tt = {}                      # Zobrist transposition table
        self.tt_hits = 0
        self.hist = {}                    # history heuristic (beta-cutoff counts)

    # -- time control ---------------------------------------------------------
    def tick(self):
        self.nodes += 1
        if (self.nodes & 3) == 0:
            rem = self.budget.decision_remaining_ms
            if self.start - rem > self.allow or rem < 80.0:
                raise _Timeout()

    # -- ball / player physics ------------------------------------------------
    def pass_steps(self, dist):
        """Quicker controllable pass. The old ~1.7 m/cycle pace let a pressing
        opponent step onto the flight; launch still stays under ball_speed_max
        and arrival stays <= 1.22 m/s so the receiver can trap it."""
        d = self.decay
        cap = min(2.65, 1.05 + 0.07 * dist)
        n = max(2, int(round(dist / 2.35)))
        while n < 40:
            v0 = dist * (1.0 - d) / (1.0 - self.dpow[n])
            vn = v0 * self.dpow[n]
            if v0 <= min(cap, 0.95 * self.vmax) and vn <= 1.22:
                break
            n += 1
        return n

    def intercept(self, o, src, dst, n, rec):
        """(t, point) if opponent o wins the ball before the receiver at rec.
        A body on the path is not a steal when our player reaches that same
        point in time — that old test marked every pressured pass a turnover
        and the search stopped passing."""
        ox, oy = o
        sx, sy = src
        dx, dy = dst[0] - sx, dst[1] - sy
        dn = 1.0 - self.dpow[n]
        if dn < 1e-6:
            return None
        v = self.v_opp
        vm = self.v_me
        ex = self.ounc.get(o, 0.0) if self.ounc else 0.0
        rx, ry = rec
        for t in range(1, n + 1):
            f = (1.0 - self.dpow[t]) / dn
            bx, by = sx + dx * f, sy + dy * f
            od = math.hypot(ox - bx, oy - by)
            if od > v * t + CATCH_R + 0.05 + ex:
                continue
            rd = math.hypot(rx - bx, ry - by)
            rec_reach = vm * t + RECEIVE_R
            if t >= n - 1 and rd <= rec_reach + 0.35:
                continue
            if rd > rec_reach + 0.25 and od + 0.35 < rd:
                return t, (bx, by)
        return None

    # -- evaluation -----------------------------------------------------------
    def turnover(self, bp):
        """Value when the opponent wins the ball at bp (worse near my goal,
        and worse still in the central lane in front of my box)."""
        frac = (bp[0] + self.half) / (2.0 * self.half)
        v = -0.6 - 1.4 * (1.0 - frac)
        if bp[0] < -self.half + 18.0:
            v -= 1.0
        if bp[0] < -self.half + 26.0:
            v -= 0.8 * max(0.0, 1.0 - abs(bp[1]) / 16.0)   # central turnover
        return v

    def vor(self, p, friends, opps):
        """Spatial dominance: fraction of sample points around p that are
        nearer to one of my players than to any opponent (cheap Voronoi)."""
        if not opps:
            return 1.0
        px, py = p
        cnt = 0
        for ox, oy in _VOR:
            qx, qy = px + ox, py + oy
            df = min((qx - f[0]) ** 2 + (qy - f[1]) ** 2 for f in friends)
            do = min((qx - o[0]) ** 2 + (qy - o[1]) ** 2 for o in opps)
            if df < do:
                cnt += 1
        return cnt / float(len(_VOR))

    def evaluate(self, s, p=None):
        """Region-conditioned evaluation.
        * defensive third: progress slope cut to a third, pressure weight up
          to double, central positions under pressure penalised (secure the
          ball / go wide instead of forcing play forward);
        * attacking third: heavier shot weight and a penalty-box bonus;
        * everywhere: Voronoi dominance around the carrier."""
        c, mates, opps = s
        half = self.half
        third = half / 3.0
        t = c[0] / half
        if p is None:
            p, _ = _shot(c, self.gk, opps, half, self.gw)
        dmin = min((_dist(c, o) for o in opps), default=20.0)
        pressure = max(0.0, 4.0 - dmin) / 4.0

        if c[0] < -third:
            # still value forward progress in our third (was too flat -> forever back)
            e = 1.2 * (-1.0 / 3.0) + 0.85 * (t + 1.0 / 3.0)
            f = _clamp((-third - c[0]) / third, 0.0, 1.0)
            press_w = 1.2 + 1.0 * f
            e -= 0.6 * f * max(0.0, 1.0 - abs(c[1]) / 14.0) * (0.3 + pressure)
        else:
            e = 1.4 * t                                          # reward territory
            press_w = 1.2
        shot_w = 6.0
        if c[0] > third:
            shot_w = 9.0
            if c[0] > half - 16.5 and abs(c[1]) < 20.16:
                e += 0.8                                          # inside the box
        e += shot_w * p
        e -= press_w * pressure
        free = 0
        for m in mates:
            if m[0] <= self.off_x - 0.5 and \
                    min((_dist(m, o) for o in opps), default=20.0) > 3.0:
                free += 1
        e += 0.15 * min(2, free)
        e += 0.5 * self.vor(c, (c,) + mates, opps)
        lim = -self.half + 16.0
        if c[0] < lim:
            e -= 0.5 * (lim - c[0]) / 16.0
        return e

    def quiesce(self, s):
        """Resolve volatile leaves instead of trusting a static value:
        * an opponent within tackle reach wins the ball with some probability;
        * a real shooting chance can simply be taken by MAX."""
        c, _, opps = s
        p, _ = _shot(c, self.gk, opps, self.half, self.gw)
        v = self.evaluate(s, p)
        dmin = min((_dist(c, o) for o in opps), default=20.0)
        if dmin < Q_TACKLE:
            pt = min(0.7, 0.25 + 0.5 * (Q_TACKLE - dmin) / Q_TACKLE)
            v = (1.0 - pt) * v + pt * self.turnover(c)
        if p > 0.08:
            sv = 14.0 * p - 0.4 * (1.0 - p)
            if sv > v:
                v = sv
        return v

    def hold_value(self, s):
        """Holding must NOT inherit shot-chance credit from evaluate().
        That bug made 'stand near goal' score higher than actually shooting."""
        c, _, opps = s
        dmin = min((_dist(c, o) for o in opps), default=20.0)
        p, _ = _shot(c, self.gk, opps, self.half, self.gw)
        # score the held state with p=0 so we do not pretend a shot is taken
        v = self.evaluate(s, p=0.0) - 1.6
        if p > 0.08:
            v -= 2.5                         # never prefer hold over a real shot
        if dmin < 2.5:
            v = min(v, -2.0)
        elif dmin > 3.5 and c[0] < self.half - 18.0:
            v -= 1.2                         # free space: do not freeze on the ball
        if c[0] < -10.0:
            v -= 0.8                         # own half: holding invites the press
        return v

    # -- move generation ------------------------------------------------------
    def lead_targets(self, m, c, opps=()):
        """Generate smart lead targets:
        - short lead targets ahead of teammate's motion
        - safe-side leads (away from nearest opponent marker)
        - space-seeking channel runs"""
        v = self.mvel.get(m)
        if v is not None and math.hypot(v[0], v[1]) > 0.25:
            d = _unit(v)
        else:
            d = _unit((self.half - m[0], -0.3 * m[1]))
            if d == (0.0, 0.0):
                d = (1.0, 0.0)
        out = [(m[0] + 2.0 * d[0], m[1] + 2.0 * d[1]),
               (m[0] + 3.8 * d[0], m[1] + 3.8 * d[1]),
               (m[0] + 5.5 * d[0], m[1] + 5.5 * d[1])]
        for ang in (0.55, -0.55):
            ca, sa = math.cos(ang), math.sin(ang)
            dx, dy = d[0] * ca - d[1] * sa, d[0] * sa + d[1] * ca
            out.append((m[0] + 3.0 * dx, m[1] + 3.0 * dy))
        # Pass to teammate's safe side (away from nearest opponent marker)
        if opps:
            closest_o = min(opps, key=lambda o: _dist(o, m))
            if _dist(closest_o, m) < 5.0:
                away = _unit((m[0] - closest_o[0], m[1] - closest_o[1]))
                out.append((m[0] + 2.8 * away[0], m[1] + 2.8 * away[1]))
                out.append((m[0] + 4.5 * away[0], m[1] + 4.5 * away[1]))
        return out

    def actions(self, s, root):
        c, mates, opps = s
        half, w = self.half, self.w
        acts = []

        p, aim = _shot(c, self.gk, opps, half, self.gw)
        if p > 0.0:
            # high terminal reward so shoot beats pass/hold near the box
            acts.append((14.0 * p - 0.4 * (1.0 - p) + 2.0, ("shoot", aim, p)))

        dmin_c = min((_dist(c, o) for o in opps), default=20.0)

        for i, m in enumerate(mates):
            cands = [(m[0] + ox * 0.5, m[1] + oy * 0.5) for ox, oy in _OFFS]
            cands += self.lead_targets(m, c, opps)
            # Add cross-pitch switch candidates if teammate is on the weak side
            if c[1] * m[1] < -10.0 or abs(m[1] - c[1]) > 16.0:
                cands.append(m)
                cands.append((m[0] + 2.0, m[1]))
            for t in cands:
                if abs(t[0]) > half - 1.5 or abs(t[1]) > w - 1.5:
                    continue
                if t[0] > self.off_x - 0.5:
                    continue
                # NEVER pass into our own penalty box -> prevents back_pass_r!
                if t[0] < -28.0 and abs(t[1]) < 18.0:
                    continue
                dist = _dist(c, t)
                if dist < 2.5 or dist > 34.0:
                    continue
                near = min((_dist(t, o) for o in opps), default=20.0)
                # do not lead-pass into a contested zone where no teammate stands
                if _dist(m, t) > 2.2 and near < 2.8:
                    continue
                if near < 1.6:
                    continue
                n = self.pass_steps(dist)
                if _dist(m, t) > self.v_me * n + RECEIVE_R:
                    continue          # receiver must comfortably reach it
                clear = min((_seg_dist(o, c, t) for o in opps), default=10.0)
                if clear < 1.4:
                    continue
                area = self.vor(t, (t,), opps)
                pshot = _shot(t, self.gk, opps, half, self.gw)[0]
                prog = (t[0] - c[0]) / half          # forward progress of the pass

                # Base pass score
                sc = (1.0 * t[0] / half + 1.2 * prog
                      + 0.8 * min(8.0, near) / 8.0
                      + 0.8 * area + 2.5 * pshot
                      + 0.6 * min(1.0, clear / 5.0))

                # Large reward for open forward or switch pass (passing beats dribbling!)
                if near > 3.2 and clear > 2.0:
                    sc += 1.2
                # Cross-pitch switch bonus: switching play to open wing
                if abs(t[1] - c[1]) > 16.0 and clear > 2.2 and near > 3.0:
                    sc += 1.4
                # Safe recycle pass: under pressure, passing backward/square to an open teammate is great!
                if dmin_c < 2.5 and near > 3.0 and clear > 2.0:
                    sc += 1.0

                if t[0] < c[0] - 5.0 and c[0] < -18.0:
                    sc -= 1.0                        # avoid deep back-passes in defensive third
                acts.append((sc, ("pass", i, t, n)))

        # dribbles incl. Move-Action-Dribble timing: turn cycles to face the
        # direction (known only for my own current body angle, i.e. at the root)
        base = math.atan2(-c[1], half - c[0])
        for off, dist_q in ((-0.5, 5.0), (0.0, 5.0), (0.5, 5.0),
                            (0.0, 2.5), (0.9, 2.5), (-0.9, 2.5),
                            (-1.2, 4.0), (1.2, 4.0)):   # sideways escape when blocked
            a = base + off
            q = (c[0] + dist_q * math.cos(a), c[1] + dist_q * math.sin(a))
            if abs(q[0]) > half - 1.5 or abs(q[1]) > w - 1.5:
                continue
            turn = 0
            if root and self.body_deg is not None:
                diff = abs(_norm180(math.degrees(a) - self.body_deg))
                if diff > 25.0:
                    turn = int(math.ceil(diff / TURN_DEG))
            near = min((_dist(q, o) for o in opps), default=20.0)
            lane = min((_seg_dist(o, c, q) for o in opps), default=10.0)
            sc = (1.2 * q[0] / half + 0.8 * (q[0] - c[0]) / half
                  + 0.5 * min(8.0, near) / 8.0
                  + 0.8 * self.vor(q, (q,), opps) - 0.1 - 0.1 * turn)
            if lane < 1.4:
                sc -= 0.8                            # do not dribble into a body
            elif near > 3.0 and q[0] > c[0]:
                sc += 0.4                            # open forward lane
            if dist_q < 4.0:
                sc -= 0.1
            acts.append((sc, ("dribble", q, turn)))

        acts.sort(key=lambda x: -x[0])
        if not root:
            acts = acts[:self.beam]
        out = [a for _, a in acts]
        if self.hist:
            out.sort(key=lambda a: -self.hist.get(_hkey(a), 0))   # stable
        return out

    # -- opponent replies -----------------------------------------------------
    def respond(self, mode, opps, c_new, mates, n):
        step = self.v_opp * n
        if mode == 0:                 # everybody closes the carrier down
            out = tuple(_toward(o, c_new, step, 1.0) for o in opps)
        elif not opps:                # nearest presses, others cover mates
            return opps
        else:
            k = min(range(len(opps)), key=lambda j: _dist(opps[j], c_new))
            lst = []
            for j, o in enumerate(opps):
                if j == k or not mates:
                    lst.append(_toward(o, c_new, step, 1.0))
                else:
                    m = min(mates, key=lambda mm: _dist(o, mm))
                    lst.append(_toward(o, m, step, 1.5))
            out = tuple(lst)
        if self.ounc:                 # an unseen opponent stays unseen
            for o, no in zip(opps, out):
                ex = self.ounc.get(o)
                if ex is not None and no not in self.ounc:
                    self.ounc[no] = ex
        return out

    def reply(self, c_new, mates, opps, n, depth, alpha, beta):
        """MIN node: opponent picks the reply that is worst for me."""
        v = INF
        for mode in (0, 1):
            nopps = self.respond(mode, opps, c_new, mates, n)
            ns = (c_new, mates, nopps)
            if depth > 1:
                val = self.max_value(ns, depth - 1, alpha, beta)
            else:
                val = self.quiesce(ns)            # volatile leaves are resolved
            if val < v:
                v = val
            if v <= alpha:
                return v                  # alpha cut-off
            if v < beta:
                beta = v
        return v

    def act_value(self, s, a, depth, alpha, beta):
        self.tick()                       # root has ~100 candidates: check often
        c, mates, opps = s
        kind = a[0]
        if kind == "shoot":
            p = a[2]
            return 14.0 * p - 0.4 * (1.0 - p)

        if kind == "pass":
            _, i, t, n = a[0], a[1], a[2], a[3]
            v = INF
            for o in opps:
                r = self.intercept(o, c, t, n, mates[i])
                if r is not None:
                    tv = self.turnover(r[1])
                    if tv < v:
                        v = tv
            if v < INF:
                return v                  # MIN simply takes the ball
            new_mates = tuple(m for j, m in enumerate(mates) if j != i) + (c,)
            landed = (t, new_mates, opps)
            # A pass nobody can touch is worth the receive, not a full opponent
            # collapse over the flight time (that made every pass lose to hold).
            floor = self.evaluate(landed) + 0.55 + 0.2 * max(0.0, t[0] - c[0]) / 10.0
            # Intercept already failed, so this pass is kept. A second MIN over
            # the flight was scoring every pass below "hold".
            return floor

        # dribble: dribble_cycles = turn_cycles + dash_cycles + 1
        q = a[1]
        turn = a[2]
        dash = max(1, int(math.ceil(_dist(c, q) / 0.7)))
        k = turn + dash + 1
        for t in range(1, k + 1):
            if t <= turn:
                pt = c                                    # still turning on the spot
            else:
                f = float(t - turn) / (k - turn)
                pt = (c[0] + (q[0] - c[0]) * f, c[1] + (q[1] - c[1]) * f)
            hit = INF
            for o in opps:
                ex = self.ounc.get(o, 0.0) if self.ounc else 0.0
                if _dist(o, pt) <= self.v_opp * t + CATCH_R + ex:
                    hit = min(hit, self.turnover(pt))
            if hit < INF:
                return hit
        return self.reply(q, mates, opps, k, depth, alpha, beta)

    # -- MAX node -------------------------------------------------------------
    def max_value(self, s, depth, alpha, beta, root=False):
        self.tick()
        c, mates, opps = s
        key = None
        tt_best = None
        alpha0 = alpha
        if not root:
            key = self._zkey(s)
            e = self.tt.get(key)
            if e is not None:
                tt_best = e[3]
                if e[0] >= depth:                 # stored search at least as deep
                    self.tt_hits += 1
                    flag, val = e[1], e[2]
                    if flag == _EXACT:
                        return val
                    if flag == _LOWER:
                        alpha = max(alpha, val)
                    else:
                        beta = min(beta, val)
                    if alpha >= beta:
                        return val
        v = self.hold_value(s)
        best = ("hold",)
        if root:
            # clear gives away the ball: only prefer it over a turnover in our box
            cv = -1.6 if c[0] < -28.0 else -2.6
            if cv > v:
                v, best = cv, ("clear",)
        if v < beta:
            alpha = max(alpha, v)
        elif root:
            return v, best
        else:
            return v

        acts = self.actions(s, root)
        first = self.pv if root else tt_best
        if first is not None and first in acts:
            acts.remove(first)
            acts.insert(0, first)         # PV / transposition-table move first
        for a in acts:
            val = self.act_value(s, a, depth, alpha, beta)
            if val > v:
                v, best = val, a
            if v >= beta:
                hk = _hkey(a)                 # history heuristic: reward cutoffs
                self.hist[hk] = self.hist.get(hk, 0) + depth * depth
                break                     # beta cut-off
            alpha = max(alpha, v)
        if not root:
            if v <= alpha0:
                flag = _UPPER
            elif v >= beta:
                flag = _LOWER
            else:
                flag = _EXACT
            old = self.tt.get(key)
            if old is None or old[0] <= depth:
                self.tt[key] = (depth, flag, v, best)
        return (v, best) if root else v

    def _zkey(self, s):
        c, mates, opps = s
        h = _zob(0, c)
        for m in mates:
            h ^= _zob(1, m)
        for o in opps:
            h ^= _zob(2, o)
        return h

    def solve(self, c, mates, opps):
        s = (c, tuple(mates), tuple(opps))
        best = None
        for depth in range(1, self.max_depth + 1):
            try:
                _, act = self.max_value(s, depth, -INF, INF, root=True)
            except _Timeout:
                break
            best = act
            self.pv = act
            self.depth_done = depth
        return best

    def commit_pass(self, c, mates, opps):
        """Best forward pass nobody can take before our receiver, or None."""
        best_a, best_sc = None, 0.15
        mates_t = tuple(mates)
        opps_t = tuple(opps)
        for a in self.actions((c, mates_t, opps_t), root=True):
            if a[0] != "pass":
                continue
            i, t, n = a[1], a[2], a[3]
            if t[0] < c[0] - 3.0:
                continue
            stolen = False
            for o in opps_t:
                if self.intercept(o, c, t, n, mates_t[i]) is not None:
                    stolen = True
                    break
            if stolen:
                continue
            near = min((_dist(t, o) for o in opps_t), default=20.0)
            prog = t[0] - c[0]
            sc = prog / max(self.half, 1.0) + 0.08 * min(near, 8.0)
            sc += 1.4 * _shot(t, self.gk, opps_t, self.half, self.gw)[0]
            if near > 4.0 and prog > 1.0:
                sc += 0.25
            if sc > best_sc:
                best_sc, best_a = sc, a
        return best_a


# ── on-ball ───────────────────────────────────────────────────────────────────

def _allowance_ms(agent, cap=SEARCH_CAP_MS, frac=0.02):
    """Per-decision search time, derived from the whole-match budget: at most
    `frac` of what is left, so it can never exhaust the budget."""
    b = agent.budget
    share = (b.remaining_ms - 2000.0) * frac
    return max(0.0, min(cap, share, b.decision_remaining_ms - 150.0))


def _search_params(allow, c, opps, half):
    """(max_depth, beam) from the time allowance and how dangerous the spot is.
      high threat (either penalty box / opponent on top of me) and > 150 ms: 4 / 8
      standard play, 50..150 ms                                          : 3 / 5
      low budget, < 50 ms                                                : 2 / 3
    (extra cases: threat with 50..150 ms -> 3 / 8; calm with > 150 ms -> 4 / 5)"""
    if allow < 50.0:
        return 2, 3
    dmin = min((_dist(c, o) for o in opps), default=20.0)
    threat = ((c[0] > half - 18.0 and abs(c[1]) < 24.0)
              or c[0] < -half + 18.0 or dmin < 3.0)
    depth = 4 if allow > 150.0 else 3
    return depth, (8 if threat else 5)


def _on_ball(agent):
    wm = agent.wm
    c = _xy(wm.ball.position)
    mates = [_xy(t.position) for t in wm.teammates
             if t.uniform_number > 0 and not t.is_goalie]
    opps = [_xy(o.position) for o in wm.opponents
            if o.uniform_number > 0 and not o.is_goalie]
    g = Tools.get_opponent_goalie(agent)
    gk = _xy(g.position) if g is not None else None
    nearest = min((o.dist_from_self for o in wm.opponents
                   if o.uniform_number > 0), default=1000.0)
    half = agent.server_params.pitch_half_length

    half = agent.server_params.pitch_half_length
    w = agent.server_params.pitch_half_width
    gw = agent.server_params.goal_width
    p_shot, aim = _shot(c, gk, opps, half, gw)

    # 1. LETHAL SHOOTING: do NOT waste unguarded breakaways on weak 28m rollers
    #    that the goalkeeper catches easily! Carry the ball into the box
    #    (<= 16.5m) when unguarded, or shoot from <= 22m if pressured / open net.
    dist_goal = _dist(c, (half, 0.0))
    shot_lane_clear = min((_seg_dist(o, c, aim) for o in opps), default=10.0) > 1.25
    if c[0] > 20.0 and abs(c[1]) < 20.0 and shot_lane_clear and (
            dist_goal <= 16.5
            or p_shot > 0.22
            or (dist_goal <= 22.0 and nearest < 3.0)):
        note(agent, "shoot_fast", p=round(p_shot, 2), dg=round(dist_goal, 1))
        if nearest > 2.2:
            # arrive_in=1 blasts at full ball_speed_max (3.0 m/s) and never refuses!
            Action.kick(agent, Vector2D(aim[0], aim[1]), 1, accept_late=10)
        else:
            Action.kick_one_step(agent, Vector2D(aim[0], aim[1]))
        return

    # 2. EMERGENCY CLEAR only when tackled inside our own defensive third
    if nearest < 1.6 and c[0] < -22.0:
        note(agent, "clear_panic")
        Action.clear(agent)
        return

    # 3. TRUE BREAKAWAY SPRINT: only when completely unguarded (nearest > 6.5m
    #    and destination > 10m clear of opponents), kick 4.5m ahead and sprint!
    #    (When nearest <= 6.5m against FULL, keeping the ball at our feet with
    #     Action.dribble avoids midfield turnovers and gives 3x more possession.)
    if nearest > 6.5 and c[0] > -10.0:
        base = math.atan2(-0.55 * c[1], half - c[0])
        sx, sy = c[0] + 4.5 * math.cos(base), c[1] + 4.5 * math.sin(base)
        if abs(sx) < half - 2.0 and abs(sy) < w - 2.0:
            lane_d = min((_seg_dist(o, c, (sx, sy)) for o in opps), default=20.0)
            end_d = min((_dist((sx, sy), o) for o in opps), default=20.0)
            has_fwd_mate = any(m[0] > c[0] + 4.0 and min((_dist(m, o) for o in opps), default=20.0) > 4.0
                               for m in mates)
            if lane_d > 4.5 and end_d > 10.0 and not has_fwd_mate:
                note(agent, "sprint_dribble")
                Action.kick(agent, Vector2D(sx, sy), 5, accept_late=20)
                return

    # teammate velocities (lead passes) and opponent staleness (pos_count)
    mvel, ounc = {}, {}
    for t in wm.teammates:
        if t.uniform_number > 0 and not t.is_goalie:
            try:
                v = t.velocity
                mvel[_xy(t.position)] = (v.x(), v.y())
            except Exception:
                pass
    for o in wm.opponents:
        if o.uniform_number > 0 and not o.is_goalie:
            pc = getattr(o, "pos_count", 0) or 0
            if pc > 0:
                ounc[_xy(o.position)] = min(POSCOUNT_MAX, POSCOUNT_GAIN * pc)
    body_deg = _body_deg(wm.self.body_direction)

    allow = _allowance_ms(agent)
    act = None
    info = {"d": 0, "n": 0}
    if allow > 3.0:
        depth, beam = _search_params(allow, c, opps, half)
        pl = _Planner(agent, gk, wm.offside_line_x, allow, depth, beam,
                      body_deg=body_deg, mvel=mvel, ounc=ounc)
        act = pl.solve(c, mates, opps)
        info = {"d": pl.depth_done, "n": pl.nodes, "tt": pl.tt_hits}
        # Under a press, a clean pass beats shielding or walking into a tackle.
        # In open grass the searched dribble/sprint still stands.
        if act is None or act[0] in ("hold", "clear") or (
                act[0] == "dribble" and nearest < 5.5):
            alt = pl.commit_pass(c, mates, opps)
            if alt is not None:
                act = alt

    if act is None or act[0] in ("hold", "clear"):
        if c[0] < -20.0 and nearest < 2.4:
            note(agent, "clear")
            Action.clear(agent)
            return
        best_d, best_q = -INF, (min(half - 2.0, c[0] + 4.5), c[1])
        base = math.atan2(-c[1], half - c[0])
        for off in (-0.8, -0.4, 0.0, 0.4, 0.8):
            a = base + off
            qx, qy = c[0] + 4.5 * math.cos(a), c[1] + 4.5 * math.sin(a)
            if abs(qx) > half - 1.5 or abs(qy) > w - 1.5:
                continue
            d_opp = min((_dist((qx, qy), o) for o in opps), default=20.0)
            sc = d_opp + 0.4 * (qx - c[0])
            if sc > best_d:
                best_d, best_q = sc, (qx, qy)
        note(agent, "dribble_keep", **info)
        Action.dribble(agent, Vector2D(best_q[0], best_q[1]))
        return

    kind = act[0]
    if kind == "shoot":
        note(agent, "shoot", p=round(act[2], 2), **info)
        if nearest > 2.2:
            Action.kick(agent, Vector2D(act[1][0], act[1][1]), 1, accept_late=10)
        else:
            Action.kick_one_step(agent, Vector2D(act[1][0], act[1][1]))
    elif kind == "pass":
        t = act[2]
        note(agent, "pass", **info)
        # accept_late=12 prevents SmartKick from refusing into Body_HoldBall
        Action.kick(agent, Vector2D(t[0], t[1]), act[3], accept_late=12)
    elif kind == "dribble":
        bag = _bag(agent)
        prev = bag.get("drib")
        qx, qy = act[1][0], act[1][1]
        if prev is not None and wm.cycle - prev[0] <= 2:
            px, py = prev[1]
            if _dist(c, (px, py)) > 1.5 and min((_dist((px, py), o) for o in opps), default=20.0) > 2.2:
                qx, qy = px, py
        else:
            bag["drib"] = (wm.cycle, (qx, qy))
        q = Vector2D(qx, qy)
        if nearest < 1.8:
            note(agent, "dribble_kick", **info)
            Action.kick(agent, q, 2, accept_late=12)
        else:
            note(agent, "dribble", **info)
            Action.dribble(agent, q)
    else:
        note(agent, "clear", **info)
        Action.clear(agent)


# ── off-ball ──────────────────────────────────────────────────────────────────

def _dash_power(agent) -> float:
    """Keep stamina above effort_inc_thr (60%) so rcssserver never decays our
    player's effort/max speed in the second half!"""
    ratio = agent.wm.self.stamina / agent.server_params.stamina_max
    if ratio > 0.65:
        return 100.0
    if ratio < 0.48:
        return 50.0
    return 75.0


def _field(agent):
    """[(unum, (x, y), steps_to_ball)] for me and my non-goalie teammates."""
    wm = agent.wm
    out = [(wm.self.uniform_number, _xy(wm.self.position),
            wm.intercept_table.self_reach_steps)]
    for t in wm.teammates:
        if t.uniform_number > 0 and not t.is_goalie:
            s = getattr(t, "ball_reach_steps", None)
            out.append((t.uniform_number, _xy(t.position),
                        99 if s is None else s))
    return out


def _mark_point(o, carrier, half, ball_x):
    """Goal-side of opponent o, leaning toward the passing lane from the
    carrier, so we both block the shot route and cut the pass."""
    u1 = _unit((-half - o[0], -o[1]))
    u2 = _unit((carrier[0] - o[0], carrier[1] - o[1]))
    ux, uy = 0.6 * u1[0] + 0.4 * u2[0], 0.6 * u1[1] + 0.4 * u2[1]
    n = math.hypot(ux, uy) or 1.0
    # dynamic ray scaling: tight near the box, loose far from it, and a bit
    # looser on the wings so wide, harmless attackers do not drag us out
    dg = math.hypot(o[0] + half, o[1])
    off = _clamp(1.5 + 0.1 * (dg - 14.0), 1.5, 4.5)
    if abs(o[1]) > 22.0:
        off += 1.0
    px, py = o[0] + off * ux / n, o[1] + off * uy / n
    return (min(px, ball_x + 12.0), py)


def _press(agent, field, ball, cpos, u, opp_kick):
    """The player contesting the carrier: tackle if it will probably win the
    ball, deliberately foul only as the last man outside the box, otherwise
    close straight onto the ball (NO dodge — dodge steers around the carrier
    and we never get a tackle opportunity)."""
    wm = agent.wm
    half = agent.server_params.pitch_half_length
    me = wm.self.uniform_number
    me_pos = _xy(wm.self.position)
    d = _dist(me_pos, ball)

    # tackle direction is RELATIVE to body; aim absolute +x (attack direction)
    ang = _norm180(0.0 - _body_deg(wm.self.body_direction))

    tp = wm.self.tackle_probability
    fp = getattr(wm.self, "foul_probability", 0.0) or 0.0
    # Agent2 (and stalled carriers) keep the ball forever unless we tackle.
    if opp_kick and tp >= 0.15 and fp < 0.55:
        note(agent, "tackle", tp=round(tp, 2))
        Action.tackle(agent, direction=ang, foul=False)
        return

    # last man, carrier through on goal, outside my penalty area -> stop it
    if (FOUL_MAX > 0 and opp_kick and d < 2.5
            and -half + 17.0 < ball[0] < -half + 32.0):
        nobody_behind = not any(f[0] != me and f[1][0] < cpos[0] - 0.5
                                for f in field)
        bag = _bag(agent)
        n = bag.get("fouls", 0)
        if nobody_behind and n < FOUL_MAX and \
                wm.cycle - bag.get("foul_cyc", -999) > FOUL_COOLDOWN:
            bag["fouls"] = n + 1
            bag["foul_cyc"] = wm.cycle
            note(agent, "foul")
            Action.tackle(agent, direction=ang, foul=True)
            return

    if opp_kick and d < 3.0:
        # walk onto the ball; face it if tackle odds are still tiny
        if tp < 0.10:
            note(agent, "press_face")
            Action.turn_to_ball(agent)
            return
        note(agent, "press_close")
        Action.go_to_point(agent, Vector2D(ball[0], ball[1]),
                           max_dash_power=100.0, distance_threshold=0.35)
        return

    if d < 5.0:                                   # jockey: stay goal-side
        tgt = (cpos[0] + 1.2 * u[0], cpos[1] + 1.2 * u[1])
    else:                                         # run to where the ball is going
        v = wm.ball.velocity
        tgt = (ball[0] + 2.0 * v.x(), ball[1] + 2.0 * v.y())
    note(agent, "press")
    Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]),
                       max_dash_power=100.0, distance_threshold=0.4)


def _helios_block_point(agent, field):
    """HELIOS/Marlik cycle-accurate block (cf. Bhv_Block in this repo):
    predict where the opponent will get the ball, step along their dribble
    path toward our goal at 0.7 m/cycle, and return the earliest point that
    THIS player can reach first among all teammates (or None if a teammate
    can block earlier, so the closest player falls back to tight press)."""
    wm = agent.wm
    sp = agent.server_params
    half, w = sp.pitch_half_length, sp.pitch_half_width
    opp_min = min(wm.intercept_table.first_opponent_reach_steps, 30)
    bpos = Tools.inertia_point(wm.ball.position, wm.ball.velocity,
                               opp_min, sp.ball_decay)
    bx, by = bpos.x(), bpos.y()
    dx, dy = -half - bx, 0.0 - by
    dn = math.hypot(dx, dy)
    if dn < 1e-6:
        return None
    vx, vy = 0.7 * dx / dn, 0.7 * dy / dn
    me = wm.self.uniform_number
    def_x = wm.our_defense_line_x

    fx, fy = bx, by
    ordered = sorted(field, key=lambda x: x[0])
    for cyc in range(opp_min + 1, opp_min + 40):
        fx += vx
        fy += vy
        if abs(fx) > half - 1.0 or abs(fy) > w - 1.0:
            return None
        if me <= 3 and fx > def_x + 12.0:
            continue
        winner = None
        best_s = 999
        for u, p, _ in ordered:
            s = int(_dist(p, (fx, fy)))
            if s <= cyc and s < best_s:
                best_s = s
                winner = u
        if winner is not None:
            if winner == me:
                return (fx, fy)
            return None
    return None


def _can_tackle_now(wm):
    """Aggressive tackle check:
    - clean high-prob tackle at >= 0.45 so we challenge confidently
    - vs any opponent kicking/holding ball: trigger at >= 0.08! Snatch the ball!
    - vs ball moving toward us: trigger at >= 0.20 to intercept passes
    Always skip if foul probability > 0.40."""
    tp = wm.self.tackle_probability
    fp = getattr(wm.self, "foul_probability", 0.0) or 0.0
    if fp >= 0.40:
        return False
    if tp >= 0.45:
        return True
    if wm.kickable_opponent_existance and tp >= 0.08:
        return True
    if tp >= 0.20 and wm.ball.velocity.r() > 0.05:
        bv = wm.ball.velocity
        bp = wm.ball.position
        me_p = wm.self.position
        dx, dy = me_p.x() - bp.x(), me_p.y() - bp.y()
        if bv.x() * dx + bv.y() * dy > 0.0:
            return True
    return False


def _defend(agent, field, chaser, ball, opp_kick):
    """5-a-side aggressive pincer defence:
    * 1 Primary Presser (`pool[0]`): CHARGES DIRECTLY ONTO THE CARRIER AT 100 POWER!
      Never retreats! Tackles instantly when in range (tp >= 0.08).
    * 1 Secondary Presser (`pool[1]`): Cuts the nearest passing lane between carrier
      and their closest outlet to trap the carrier and intercept passes.
    * 2 Structured Defenders:
      1. Sweeper: 7.0m goal-side screening our penalty box.
      2. Marker: Tight goal-side mark on the most dangerous non-carrier attacker."""
    wm = agent.wm
    sp = agent.server_params
    me = wm.self.uniform_number
    me_pos = _xy(wm.self.position)
    half, w = sp.pitch_half_length, sp.pitch_half_width
    tp = wm.self.tackle_probability
    fp = getattr(wm.self, "foul_probability", 0.0) or 0.0
    d = _dist(me_pos, ball)

    # 1. IMMEDIATE BALL-SNATCHING TACKLE whenever in range!
    if opp_kick and d <= 2.3 and tp >= 0.08 and fp < 0.45:
        ang = _norm180(0.0 - _body_deg(wm.self.body_direction))
        note(agent, "tackle_snatch", tp=round(tp, 2))
        Action.tackle(agent, direction=ang, foul=False)
        return

    # 2. General tackle check
    if opp_kick and _can_tackle_now(wm):
        ang = _norm180(0.0 - _body_deg(wm.self.body_direction))
        note(agent, "tackle", tp=round(tp, 2))
        Action.tackle(agent, direction=ang, foul=False)
        return

    # Last man deliberate foul if carrier through on goal outside our box
    if (FOUL_MAX > 0 and opp_kick and d < 2.5
            and -half + 17.0 < ball[0] < -half + 32.0):
        nobody_behind = not any(f[0] != me and f[1][0] < ball[0] - 0.5
                                for f in field)
        bag = _bag(agent)
        n = bag.get("fouls", 0)
        if nobody_behind and n < FOUL_MAX and \
                wm.cycle - bag.get("foul_cyc", -999) > FOUL_COOLDOWN:
            bag["fouls"] = n + 1
            bag["foul_cyc"] = wm.cycle
            ang = _norm180(0.0 - _body_deg(wm.self.body_direction))
            note(agent, "foul")
            Action.tackle(agent, direction=ang, foul=True)
            return

    u = _unit((-half - ball[0], 0.0 - ball[1]))
    if u == (0.0, 0.0):
        u = (-1.0, 0.0)

    def press_score(f):
        behind = 5.0 if f[1][0] > ball[0] + 1.0 else 0.0
        return (_dist(f[1], ball) + behind, f[0])

    pool = sorted([f for f in field if f[0] != chaser], key=press_score)
    presser_u = pool[0][0] if pool else None
    second_u = pool[1][0] if len(pool) > 1 else None

    # PRIMARY PRESSER: Sprints straight at the carrier, zero hesitation!
    if presser_u == me:
        if opp_kick and d <= 2.2:
            if tp < 0.08:
                note(agent, "press_face")
                Action.turn_to_ball(agent)
                return
            else:
                ang = _norm180(0.0 - _body_deg(wm.self.body_direction))
                note(agent, "tackle_press", tp=round(tp, 2))
                Action.tackle(agent, direction=ang, foul=False)
                return
        note(agent, "press_charge")
        Action.go_to_point(agent, Vector2D(ball[0], ball[1]),
                           max_dash_power=100.0, distance_threshold=0.15)
        return

    # SECONDARY PRESSER: Traps the carrier by cutting the nearest passing lane!
    opps = [_xy(o.position) for o in wm.opponents
            if o.uniform_number > 0 and not o.is_goalie]
    non_carrier = [o for o in opps if _dist(o, ball) > 2.2]

    def cl(p):
        return (_clamp(p[0], -half + 3.5, half - 2.0),
                _clamp(p[1], -w + 2.5, w - 2.5))

    # Identify the most dangerous passing outlet for the carrier
    if non_carrier:
        pass_outlet = min(non_carrier, key=lambda o: _dist(o, ball))
        lane_vec = _unit((pass_outlet[0] - ball[0], pass_outlet[1] - ball[1]))
        cut_point = cl((ball[0] + 2.8 * lane_vec[0], ball[1] + 2.8 * lane_vec[1]))
    else:
        cut_point = cl((ball[0] + 2.8 * u[0], ball[1] + 2.8 * u[1]))

    if second_u == me:
        note(agent, "cut_lane")
        Action.go_to_point(agent, Vector2D(cut_point[0], cut_point[1]),
                           max_dash_power=100.0, distance_threshold=0.35)
        return

    # Remaining 2 defenders: 1 Sweeper + 1 Danger Marker
    others_pool = [f for f in pool if f[0] not in (presser_u, second_u)]

    # Sweeper: covers penalty arc centrally
    sweeper = cl((max(-half + 7.5, min(-18.0, ball[0] + 7.0 * u[0])),
                  _clamp(ball[1] * 0.35, -7.0, 7.0)))

    # Marker: marks the most dangerous forward runner
    if non_carrier:
        d_o = min(non_carrier, key=lambda o: _dist(o, (-half, 0.0)) + 0.25 * abs(o[1]))
        mark_pt = cl(_mark_point(d_o, ball, half, ball[0]))
    else:
        side = -5.5 if ball[1] >= 0.0 else 5.5
        mark_pt = cl((max(-half + 7.0, ball[0] + 5.5 * u[0]),
                      _clamp(ball[1] + side, -13.0, 13.0)))

    spots = [("sweep", sweeper), ("mark", mark_pt)][:len(others_pool)]
    best_cost, best_perm = INF, ()
    for perm in itertools.permutations(others_pool, len(spots)):
        cost = sum(_dist(perm[j][1], spots[j][1]) for j in range(len(spots)))
        if cost < best_cost:
            best_cost, best_perm = cost, perm
    assigned = {best_perm[j][0]: spots[j] for j in range(len(spots))}

    label, tgt = assigned.get(me, ("sweep", sweeper))
    note(agent, label)
    Action.go_to_point(agent, Vector2D(tgt[0], tgt[1]),
                       max_dash_power=100.0, distance_threshold=0.6)


def _score_spot(p, c, opps, others, gk, half, gw):
    # 1. Strictly check passing lane clearance (c -> p)
    lane_clear = min((_seg_dist(o, c, p) for o in opps), default=20.0)
    if lane_clear < 1.6:
        return -100.0  # Pass lane is blocked!

    # 2. Distance to nearest opponent at target
    near_opp = min((_dist(p, o) for o in opps), default=20.0)
    if near_opp < 2.2:
        return -50.0   # Receiver is marked tightly!

    # 3. Spacing between teammates to eliminate clumping
    min_mate_dist = min((_dist(p, q) for q in others), default=20.0)
    if min_mate_dist < 5.5:
        return -30.0   # Clumping with teammate!

    # Distance to ball: 8m to 18m is optimal
    dist_ball = _dist(p, c)
    dist_score = max(0.0, 1.0 - abs(dist_ball - 12.0) / 10.0)
    fwd_prog = (p[0] - c[0]) / 20.0
    openness = min(8.0, near_opp) / 8.0
    lane_bonus = min(6.0, lane_clear) / 6.0
    pshot = _shot(p, gk, opps, half, gw)[0] if p[0] > 10.0 else 0.0

    # Cross-pitch switch reward: reward finding space on the opposite flank
    switch_bonus = 1.0 if (c[1] * p[1] < -10.0 and openness > 0.5) else 0.0

    return (3.0 * lane_bonus + 2.5 * openness + 1.5 * fwd_prog
            + 1.5 * dist_score + 4.0 * pshot + switch_bonus
            + 0.5 * min(10.0, min_mate_dist) / 10.0)


def _forecast(agent, field, carrier, ball, opps, gk):
    """Anticipatory unmarking: run a tiny, time-capped search from the
    carrier's point of view and return (receiver_unum, target) of the pass it
    would most likely make, or None.  Cached for a few cycles, and its time
    allowance is a fraction of the normal one so on-ball search is not starved."""
    wm = agent.wm
    bag = _bag(agent)
    cyc = wm.cycle
    cached = bag.get("fc")
    if cached is not None and cached[1] == carrier and cyc - cached[0] < FORECAST_EVERY:
        return cached[2]
    result = None
    try:
        allow = _allowance_ms(agent, cap=FORECAST_MS, frac=0.004)
        if agent.budget.remaining_ms > 15000.0 and allow > 3.0:
            pos = {f[0]: f[1] for f in field}
            unums = sorted(u for u in pos if u != carrier)
            mates = [pos[u] for u in unums]
            pl = _Planner(agent, gk, wm.offside_line_x, allow, 2, 4)
            act = pl.solve(ball, mates, opps)
            if act is not None and act[0] == "pass":
                result = (unums[act[1]], act[2])
    except Exception:
        result = None
    bag["fc"] = (cyc, carrier, result)
    return result


def _support(agent, field, chaser, ball):
    """Dynamic triangular and cross-pitch unmarking:
    Creates clear passing triangles at 8m-16m around the ball carrier with open
    passing lanes, plus cross-field switch options and marker evasion."""
    wm = agent.wm
    sp = agent.server_params
    me = wm.self.uniform_number
    half, w = sp.pitch_half_length, sp.pitch_half_width
    off_x = wm.offside_line_x
    opps = [_xy(o.position) for o in wm.opponents
            if o.uniform_number > 0 and not o.is_goalie]
    g = Tools.get_opponent_goalie(agent)
    gk = _xy(g.position) if g is not None else None

    home_v = Tools.home_position(agent)
    hx, hy = home_v.x(), home_v.y()
    pos = {f[0]: f[1] for f in field}
    order = sorted(pos.keys(), key=lambda u: (pos[u][0], u))

    # Rearmost non-carrier stays as rest-defence anchor
    if me == order[0]:
        rx = _clamp(min(hx, ball[0] - 8.0), -half + 6.0, 2.0)
        ry = _clamp(hy * (0.45 if ball[0] > 0.0 else 0.8), -14.0, 14.0)
        note(agent, "anchor")
        Action.go_to_point(agent, Vector2D(rx, ry), max_dash_power=_dash_power(agent))
        return

    # Check if carrier is about to pass:
    carrier = min(field, key=lambda f: (_dist(f[1], ball), f[0]))[0]
    if carrier != me:
        fc = _forecast(agent, field, carrier, ball, opps, gk)
        if fc is not None and fc[0] == me:
            note(agent, "show")
            Action.go_to_point(agent, Vector2D(fc[1][0], fc[1][1]),
                               max_dash_power=100.0, distance_threshold=0.8)
            return

    # Dynamic tactical unmarking candidates:
    cands = [(hx, hy), (min(off_x - 1.2, hx + 5.0), hy)]

    # 1. Triangles around ball carrier: 8m, 12m, 16m
    for r in (8.0, 12.0, 16.0):
        for deg in (-60.0, -35.0, 0.0, 35.0, 60.0, 90.0, -90.0):
            rad = math.radians(deg)
            px = ball[0] + r * math.cos(rad)
            py = ball[1] + r * math.sin(rad)
            cands.append((px, py))

    # 2. Cross-pitch switch candidate: drift wide on opposite flank
    switch_y = -22.0 if ball[1] >= 0.0 else 22.0
    cands.append((_clamp(ball[0] + 2.0, -half + 10.0, off_x - 1.5), switch_y))
    cands.append((_clamp(ball[0] + 8.0, -half + 10.0, off_x - 1.5), switch_y * 0.7))

    # 3. Penetrating forward run into the channel
    cands.append((min(off_x - 1.2, ball[0] + 12.0), _clamp(ball[1] * 0.6, -14.0, 14.0)))

    # 4. Marker evasion: step away from nearest opponent marker
    my_p = pos.get(me, (hx, hy))
    if opps:
        near_marker = min(opps, key=lambda o: _dist(o, my_p))
        if _dist(near_marker, my_p) < 3.5:
            evade_dir = _unit((my_p[0] - near_marker[0], my_p[1] - near_marker[1]))
            cands.append((my_p[0] + 4.5 * evade_dir[0], my_p[1] + 4.5 * evade_dir[1]))

    others = [q for u, q in pos.items() if u != me]
    best, best_p = -INF, (hx, hy)
    for p in cands:
        if abs(p[0]) > half - 2.0 or abs(p[1]) > w - 2.0:
            continue
        if p[0] > off_x - 0.8:
            continue
        sc = _score_spot(p, ball, opps, others, gk, half, gw=sp.goal_width)
        # Small anchor to formation slot for team balance
        sc -= 0.04 * _dist(p, (hx, hy))
        if sc > best:
            best, best_p = sc, p

    note(agent, "support")
    Action.go_to_point(agent, Vector2D(best_p[0], best_p[1]),
                       max_dash_power=_dash_power(agent),
                       distance_threshold=0.8, dodge=True)


def _off_ball(agent):
    wm = agent.wm
    it = wm.intercept_table
    me = wm.self.uniform_number
    ball = _xy(wm.ball.position)
    field = _field(agent)
    opp_kick = wm.kickable_opponent_existance
    mate_kick = wm.kickable_teammate_existance
    opp_steps = it.first_opponent_reach_steps
    my_steps = it.self_reach_steps
    mate_steps = it.first_teammate_reach_steps

    # 1. IMMEDIATE BALL-SNATCHING TACKLE if opponent is holding/kicking the ball
    if opp_kick and not mate_kick and _can_tackle_now(wm):
        ang = _norm180(0.0 - _body_deg(wm.self.body_direction))
        note(agent, "tackle", tp=round(wm.self.tackle_probability, 2))
        Action.tackle(agent, direction=ang, foul=False)
        return

    # 2. Intercept loose balls and commit earlier when the ball is a pass
    #    in flight. A second player cuts that pass if they are almost as close.
    spd = wm.ball.velocity.r()
    margin = 4 if (spd > 0.4 and not opp_kick) else 2
    chaser = None
    ranked = sorted(field, key=lambda f: (f[2], f[0]))
    if not mate_kick and not (opp_kick and spd < 0.15):
        best = ranked[0]
        if (best[2] <= 4
                or best[2] <= opp_steps + margin
                or (not opp_kick and opp_steps > 8 and best[2] <= 18)):
            chaser = best[0]
        if (chaser is not None and chaser != me and spd > 0.5 and not opp_kick
                and len(ranked) > 1 and ranked[1][0] == me
                and ranked[1][2] <= opp_steps + 2):
            note(agent, "cut_pass")
            Action.intercept(agent)
            return
    if chaser == me:
        note(agent, "intercept")
        Action.intercept(agent)
        return

    # 3. Defend unless our team is clearly first to the ball
    our_min = min(my_steps, mate_steps)
    if opp_kick or (not mate_kick and opp_steps <= our_min + 2):
        _defend(agent, field, chaser, ball, opp_kick)
    else:
        _support(agent, field, chaser, ball)


def _err_label(e):
    """Label that shows up in `why`: exception type, source line, message."""
    tb = e.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    line = tb.tb_lineno if tb is not None else -1
    return "ERR %s L%d %s" % (type(e).__name__, line, str(e)[:50])


# ── Main Agent Class ──────────────────────────────────────────────────────────

class Agent1(StarterAgent):
    def on_ball(self, agent) -> None:
        try:
            _on_ball(agent)
        except Exception as e:                       # never leave a cycle empty
            note(agent, _err_label(e))
            Action.clear(agent)

    def off_ball(self, agent) -> None:
        try:
            _off_ball(agent)
        except Exception as e:
            note(agent, _err_label(e))
            Action.go_to_point(agent, Tools.home_position(agent),
                               max_dash_power=_dash_power(agent))


# ── Dummy Agent2 ──────────────────────────────────────────────────────────────

class Agent2(StarterAgent):
    def on_ball(self, agent) -> None:
        return None

    def off_ball(self, agent) -> None:
        return None

# STARTER CODE ENDS HERE #