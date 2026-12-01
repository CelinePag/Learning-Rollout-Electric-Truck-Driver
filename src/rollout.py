"""Decisive-state rollout of a learned policy, and the same rollout with the
greedy heuristic as the base policy.

At a decisive stop -- the best rest is at most 2 h worse than the best action
without rest in predicted regret, or the two best actions are within 0.25 h of
each other -- the four candidates with the lowest predicted regret (always the
best rest and the best non-rest) are each executed and the policy drives on to
the destination under the same 32 sampled travel-time futures.  Futures come
in rounds of 8; after each round a candidate whose mean extra cost over the
policy's own action exceeds two standard errors is dropped.  The candidate with
the lowest mean cost is applied.  No solver is called.
"""
from __future__ import annotations

import time
import zlib

import numpy as np

from . import greedy
from .features import action_key
from .policy import BETA, ForceFirst, drive, summary
from .rules import action_passes, compute_flags, enumerate_actions
from .settings import draw_scenarios
from .vehicle import Vehicle, norm

FAIL_H = 24.0       # extra cost of a simulated run that breaks a rule
EVERY = 1e9         # decisive thresholds of the rollout at every stop


def fresh_draws(fd, cv, n, tag):
    """n full-route travel-time draws seeded by the string `tag`."""
    return draw_scenarios(fd, 0, fd["N"], n, cv, zlib.crc32(tag.encode()))


def realised(D_real, E_real):
    return dict(D=dict(enumerate(map(float, D_real))), E=dict(enumerate(map(float, E_real))))


def _is_rest(a):
    return norm(a.get("rest_type")) is not None


def decisive(legal, score, contest=2.0, margin=0.25):
    """("rest" | "close" | None, actions predicted feasible ordered by score).
    contest = margin = EVERY makes every stop with two candidates decisive."""
    ok = np.where(score < 1e5)[0]
    order = ok[np.argsort(score[ok], kind="stable")]
    if len(order) < 2:
        return None, order
    r = [j for j in order if _is_rest(legal[j])]
    n = [j for j in order if not _is_rest(legal[j])]
    if r and n and score[r[0]] - score[n[0]] < contest:
        return "rest", order
    if score[order[1]] - score[order[0]] < margin:
        return "close", order
    return None, order


def candidates(legal, order, topk=4):
    """The topk best actions, including the best rest and the best non-rest."""
    pick = list(order[:topk])
    for want in (_is_rest, lambda a: not _is_rest(a)):
        if not any(want(legal[j]) for j in pick):
            extra = [j for j in order if want(legal[j])]
            if extra:
                pick[-1] = extra[0]
    return [int(j) for j in dict.fromkeys(pick)]


class Rollout:
    """A chooser for policy.drive.  Set .route and .cv before each route.
    record: list that receives every evaluated stop (expert-iteration labels);
    follow="student" then executes the policy's own action.  every_stop: the
    rollout at every stop with two candidates or more."""

    def __init__(self, student, futures=32, race=8, race_z=2.0, topk=4, seed=0,
                 record=None, follow="rollout", every_stop=False):
        self.student, self.futures, self.race, self.race_z = student, futures, race, race_z
        self.topk, self.seed, self.record, self.follow = topk, seed, record, follow
        self.contest, self.margin = (EVERY, EVERY) if every_stop else (2.0, 0.25)
        self.route, self.cv = "", 0.15
        self.calls, self.seconds = 0, []

    def _costs(self, fd, pre, veh, keys, fut):
        jobs = [(ForceFirst(k), w) for k in keys for w in fut]
        res = drive(self.student, fd, self.cv, jobs, pre=pre,
                    start=[veh.clone() for _ in jobs])
        M = len(fut)
        return np.array([[np.nan if r["failed"] else r["cost"] for r in res[a * M:(a + 1) * M]]
                         for a in range(len(keys))])

    def choose(self, fd, pre, veh, legal, rows, score, flags):
        kind, order = decisive(legal, score, self.contest, self.margin)
        j0 = int(np.argmin(score))
        if kind is None:
            return j0
        cand = [j0] + [j for j in candidates(legal, order, self.topk) if j != j0]
        if len(cand) < 2:
            return j0
        t0 = time.perf_counter()
        keys = [action_key(legal[j]) for j in cand]
        tag = f"{self.route}|dsr|{self.seed}|{veh.stop}|{veh.t_arr:.4f}|{veh.e_arr:.2f}"
        fut = fresh_draws(fd, self.cv, self.futures, tag)
        self.calls += 1
        alive = list(range(1, len(keys)))
        d = {a: [] for a in alive}
        for b0 in range(0, len(fut), self.race):
            cost = self._costs(fd, pre, veh, [keys[a] for a in [0] + alive], fut[b0:b0 + self.race])
            fail = np.isnan(cost)
            ref = np.nanmean(cost[0]) if (~fail[0]).any() else np.nanmean(cost)
            cost = np.where(fail, ref + FAIL_H, cost)
            for r, a in enumerate(alive, 1):
                d[a] += list(cost[r] - cost[0])
            if b0 + self.race >= len(fut):
                break
            alive = [a for a in alive if np.mean(d[a]) - self.race_z * (
                np.std(d[a], ddof=1) / np.sqrt(len(d[a])) if len(d[a]) > 1 else np.inf) <= 0]
            if not alive:
                break
        best = min(alive, key=lambda a: np.mean(d[a]), default=None)
        choice = cand[best] if best is not None and np.mean(d[best]) < 0 else j0
        if self.record is not None:
            self.record.append(dict(
                stop=int(veh.stop), keys=keys, rows=np.asarray(rows[cand], dtype=np.float32),
                score=np.asarray(score[cand], dtype=np.float32),
                d_mean=np.array([0.0] + [np.mean(d[a]) for a in range(1, len(keys))],
                                dtype=np.float32),
                n_fut=np.array([0] + [len(d[a]) for a in range(1, len(keys))], dtype=np.int16),
                choice=cand.index(choice)))
        self.seconds.append(time.perf_counter() - t0)
        return j0 if self.follow == "student" else choice


# -- the greedy heuristic as the base policy ------------------------------------------


def greedy_step(fd, veh, action, D, E):
    """One stop of the greedy heuristic's plan (a charge goes to full)."""
    veh.advance(action, D, E, greedy.durations(fd, veh.stop, action, veh))


def greedy_finish(fd, veh, cv, draw):
    """The greedy drives to the destination; its cost (h), None if it breaks a rule."""
    while not veh.is_halted and veh.stop < fd["N"]:
        s = veh.stop
        greedy_step(fd, veh, greedy.decide(fd, s, veh, cv), draw["D"][s], draw["E"][s])
    if veh.is_halted:
        return None
    return veh.t_arr - fd["T_START"] + BETA * len(veh.tw_misses)


class GreedyRollout:
    """The rollout of the greedy heuristic.  The greedy has no scores, so the
    rollout runs at every stop with two candidates or more: the greedy's action
    and every action that passes the safety filter, a charge going to full as
    in the greedy.  Futures, rounds and the two-standard-error rule as in
    Rollout; a future on which the candidate or the greedy's action breaks a
    rule is left out of that candidate's comparison.  Set .route before each
    route."""

    def __init__(self, futures=32, race=8, race_z=2.0, guard_q=0.99):
        self.futures, self.race, self.race_z, self.guard_q = futures, race, race_z, guard_q
        self.route = ""
        self.seconds = []

    def candidates(self, fd, veh, cv, g):
        flags = compute_flags(fd, veh.stop, veh, cv, self.guard_q)
        out, seen = [g], {action_key(g)}
        for a in enumerate_actions(veh.stop, veh, fd):
            if action_passes(fd, veh.stop, veh, a, flags) and action_key(a) not in seen:
                seen.add(action_key(a))
                out.append(a)
        return out

    def choose(self, fd, veh, cv):
        g = greedy.decide(fd, veh.stop, veh, cv)
        cand = self.candidates(fd, veh, cv, g)
        if len(cand) < 2:
            return g
        t0 = time.perf_counter()
        s = veh.stop
        fut = fresh_draws(fd, cv, self.futures,
                          f"{self.route}|grd|0|{s}|{veh.t_arr:.4f}|{veh.e_arr:.2f}")
        alive = list(range(1, len(cand)))
        d = {a: [] for a in alive}
        for b0 in range(0, len(fut), self.race):
            batch = fut[b0:b0 + self.race]
            cost = np.full((1 + len(alive), len(batch)), np.nan)
            for r, a in enumerate([0] + alive):
                for c, w in enumerate(batch):
                    v = veh.clone()
                    greedy_step(fd, v, cand[a], w["D"][s], w["E"][s])
                    x = greedy_finish(fd, v, cv, w)
                    if x is not None:
                        cost[r, c] = x
            for r, a in enumerate(alive, 1):
                d[a] += [float(x) for x in cost[r] - cost[0] if np.isfinite(x)]
            if b0 + self.race >= len(fut):
                break
            alive = [a for a in alive if d[a] and np.mean(d[a]) - self.race_z * (
                np.std(d[a], ddof=1) / np.sqrt(len(d[a])) if len(d[a]) > 1 else np.inf) <= 0]
            if not alive:
                break
        best = min((a for a in alive if d[a]), key=lambda a: np.mean(d[a]), default=None)
        self.seconds.append(time.perf_counter() - t0)
        return cand[best] if best is not None and np.mean(d[best]) < 0 else g


def drive_greedy(fd, cv, draw, chooser=None, charged=False):
    """The greedy heuristic (chooser None) or its rollout on one draw."""
    veh, n_dec, changed = Vehicle(fd), 0, 0
    while not veh.is_halted and veh.stop < fd["N"]:
        s = veh.stop
        g = greedy.decide(fd, s, veh, cv)
        a = g if chooser is None else chooser.choose(fd, veh, cv)
        changed += int(action_key(a) != action_key(g))
        n_dec += 1
        greedy_step(fd, veh, a, draw["D"][s], draw["E"][s])
    return summary(fd, veh, n_dec, changed, draw["E"] if charged else None)
