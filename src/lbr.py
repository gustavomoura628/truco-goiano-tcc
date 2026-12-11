#!/usr/bin/env python3
"""LBR — Local Best Response (Lisý & Bowling 2017) for 2v2 Truco (truco_2v2).

Metric: LBR(π) = mean winnings (milli-points per deal, mp/d) of an exploiter
that (a) knows π, (b) tracks the EXACT Bayesian belief over π's original
hand-pair, (c) looks one action ahead and values each action by rollouts in
which π plays itself and the exploiter follows a passive rollout policy.
Provable lower bound on exploitability(π). Reported per exploiter role
(agent 0 = mão side, agent 1) over mirrored deals, with 95% CI.

Also: exact best response / exploitability on small configs (validation:
LBR must never exceed exact), and the baseline policies Lucas asked for.
"""
import argparse
import json
import math
import random
import time
from collections import Counter
from itertools import combinations_with_replacement

import numpy as np

import truco_2v2 as t
from truco_2v2 import RANK

MANILHAS = ('Z', 'H', 'S', 'D')
RANKS = sorted(RANK, key=RANK.get)          # J..Z, index = RANK-1
RIDX = {c: RANK[c] - 1 for c in RANK}


class Game:
  def __init__(self, n_cards=3, n_levels=4, deck=None):
    self.n_cards, self.n_levels = n_cards, n_levels
    self.deck = deck if deck is not None else t.DECK
    self.deck_list = list(self.deck.elements())

  def legal(self, s):
    return t.legal_actions(s, self.n_levels)

  def step(self, s, a):
    return t.next_state(s, a, self.n_cards, self.n_levels)


# ---------------------------------------------------------------------------
# baseline policies  (action_probs(state) -> {action: prob}; acting agent = s[4])
# ---------------------------------------------------------------------------

class RandomPolicy:
  name = "random"

  def action_probs(self, g, s):
    acts = g.legal(s)
    return {a: 1.0 / len(acts) for a in acts}


class MaxCardPolicy:
  """Lucas's 'noob': plays the highest card, never trucos, always accepts."""
  name = "maxcard"

  def action_probs(self, g, s):
    acts = g.legal(s)
    if s[10]:                                           # pending bet -> call
      return {('call',): 1.0}
    cards = [a for a in acts if a[0] == 'card']
    best = max(cards, key=lambda a: RANK[a[1]])
    return {best: 1.0}


class TrucoRunnerPolicy:
  """Declines every truco unless holding a manilha (either hand); with a
  manilha accepts. Plays highest card, never trucos."""
  name = "trucorunner"

  def action_probs(self, g, s):
    acts = g.legal(s)
    if s[10]:
      me = s[4]
      has = any(c in MANILHAS for c in s[0][me] + s[0][me + 2])
      return {('call',): 1.0} if has else {('fold',): 1.0}
    cards = [a for a in acts if a[0] == 'card']
    best = max(cards, key=lambda a: RANK[a[1]])
    return {best: 1.0}


class MaxCardAcceptP:
  """Lucas's family (2026-09-14): highest card, never trucos, accepts a truco
  with probability p (p=0 -> 'always runs', the correctness check)."""

  def __init__(self, p):
    self.p = p
    self.name = "maxcard-fold" if p == 0 else f"maxcard-p{int(round(p * 100))}"

  def action_probs(self, g, s):
    acts = g.legal(s)
    if s[10]:
      if self.p <= 0:
        return {('fold',): 1.0}
      if self.p >= 1:
        return {('call',): 1.0}
      return {('call',): self.p, ('fold',): 1.0 - self.p}
    cards = [a for a in acts if a[0] == 'card']
    best = max(cards, key=lambda a: RANK[a[1]])
    return {best: 1.0}


class ManiacPolicy:
  """Trucos/raises whenever legal, never folds, plays the highest card."""
  name = "maniac"

  def action_probs(self, g, s):
    acts = g.legal(s)
    bets = [a for a in acts if a[0] == 'bet']
    if bets:
      return {bets[0]: 1.0}
    if s[10]:
      return {('call',): 1.0}
    cards = [a for a in acts if a[0] == 'card']
    best = max(cards, key=lambda a: RANK[a[1]])
    return {best: 1.0}


POLICIES = {p.name: p for p in (RandomPolicy(), MaxCardPolicy(), ManiacPolicy(),
                                TrucoRunnerPolicy(), MaxCardAcceptP(0.0),
                                MaxCardAcceptP(0.1), MaxCardAcceptP(0.5),
                                MaxCardAcceptP(0.9))}


def sample_action(probs, rng):
  r = rng.random()
  acc = 0.0
  for a, p in probs.items():
    acc += p
    if r < acc:
      return a
  return a


# ---------------------------------------------------------------------------
# public helpers
# ---------------------------------------------------------------------------

def played_by_seat(s):
  out = [[], [], [], []]
  for cards, lead in s[1]:
    for i, c in enumerate(cards):
      out[(lead + i) % 4].append(c)
  for i, c in enumerate(s[2]):
    out[(s[3] + i) % 4].append(c)
  return out


def with_hands(s, seat_hands):
  """Return state with some seats' hands replaced (dict seat -> tuple)."""
  hands = tuple(tuple(sorted(seat_hands[i])) if i in seat_hands else s[0][i]
                for i in range(4))
  return (hands,) + s[1:]


def counts_vec(cards):
  v = np.zeros(10, dtype=np.int16)
  for c in cards:
    v[RIDX[c]] += 1
  return v


def cards_from_vec(v):
  return tuple(c for c in RANKS for _ in range(int(v[RIDX[c]])))


def log_choose(n, k):
  return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


# ---------------------------------------------------------------------------
# exact belief over the defender's ORIGINAL hand-pair
# ---------------------------------------------------------------------------

class Belief:
  def __init__(self, g, exploiter, s0):
    self.g = g
    self.ex = exploiter
    self.df = 1 - exploiter
    own = Counter(s0[0][exploiter]) + Counter(s0[0][exploiter + 2])
    residual = g.deck - own
    types = sorted(residual)
    hA_list, hB_list, logw = [], [], []
    for hA in combinations_with_replacement(types, g.n_cards):
      ca = Counter(hA)
      if any(ca[c] > residual[c] for c in ca):
        continue
      r2 = residual - ca
      for hB in combinations_with_replacement(sorted(r2), g.n_cards):
        cb = Counter(hB)
        if any(cb[c] > r2[c] for c in cb):
          continue
        lw = sum(log_choose(residual[c], ca[c]) for c in ca)
        lw += sum(log_choose(r2[c], cb[c]) for c in cb)
        hA_list.append(hA)
        hB_list.append(hB)
        logw.append(lw)
    self.hA = hA_list
    self.hB = hB_list
    self.A = np.array([counts_vec(h) for h in hA_list], dtype=np.int16)
    self.B = np.array([counts_vec(h) for h in hB_list], dtype=np.int16)
    lw = np.array(logw)
    self.w = np.exp(lw - lw.max())
    self.w /= self.w.sum()
    self.cache = {}

  def consistency_filter(self, s):
    """Zero out hand-pairs inconsistent with cards the defender has played."""
    pb = played_by_seat(s)
    pa = counts_vec(pb[self.df])
    pbv = counts_vec(pb[self.df + 2])
    ok = np.all(self.A >= pa, axis=1) & np.all(self.B >= pbv, axis=1)
    self.w *= ok
    return pa, pbv

  def hyp_state(self, s, i, pa, pbv):
    ha = cards_from_vec(self.A[i] - pa)
    hb = cards_from_vec(self.B[i] - pbv)
    return with_hands(s, {self.df: ha, self.df + 2: hb})

  def observe(self, policy, s, action):
    """Defender (to act in s) took `action`: w_i *= π(action | hand_i, s)."""
    pa, pbv = self.consistency_filter(s)
    idx = np.flatnonzero(self.w > 0)
    for i in idx:
      hs = self.hyp_state(s, i, pa, pbv)
      key = (hs[0][self.df], hs[0][self.df + 2], s[1], s[2], s[3], s[4],
             s[5], s[6], s[7], s[8], s[9], s[10])
      pr = self.cache.get(key)
      if pr is None:
        pr = policy.action_probs(self.g, hs)
        self.cache[key] = pr
      self.w[i] *= pr.get(action, 0.0)
    tot = self.w.sum()
    if tot <= 0:
      raise RuntimeError("belief collapsed to zero — π assigned 0 to an "
                         "observed action under every consistent hand")
    self.w /= tot

  def sample(self, rng, k):
    idx = rng.choice(len(self.w), size=k, p=self.w)
    return idx


# ---------------------------------------------------------------------------
# LBR exploiter
# ---------------------------------------------------------------------------

class LBR:
  def __init__(self, g, policy, exploiter, n_samples=48, rollout=None,
               seed=0):
    self.g, self.pi, self.ex = g, policy, exploiter
    self.k = n_samples
    self.rollout = rollout or MaxCardPolicy()      # passive continuation
    self.rng = np.random.default_rng(seed)
    self.prng = random.Random(seed + 1)

  def rollout_value(self, s):
    """Play out from s: π at defender nodes, passive policy at exploiter."""
    g = self.g
    while not t.is_terminal(s):
      pol = self.pi if s[4] != self.ex else self.rollout
      a = sample_action(pol.action_probs(g, s), self.prng)
      s = g.step(s, a)
    p0 = t.payoff(s)
    return p0 if self.ex == 0 else -p0

  def choose(self, s, belief):
    g = self.g
    acts = g.legal(s)
    if len(acts) == 1:
      return acts[0]
    pa, pbv = belief.consistency_filter(s)
    belief.w /= belief.w.sum()
    idx = belief.sample(self.rng, self.k)
    hyps = [belief.hyp_state(s, i, pa, pbv) for i in idx]
    best, best_v = None, -1e9
    for a in acts:
      if a[0] == 'fold':
        v = -s[7]
      else:
        v = 0.0
        for hs in hyps:
          v += self.rollout_value(g.step(hs, a))
        v /= len(hyps)
      if v > best_v:
        best, best_v = a, v
    return best


def deal_random(g, rng):
  cards = rng.sample(g.deck_list, 4 * g.n_cards)
  n = g.n_cards
  return tuple(tuple(sorted(cards[i * n:(i + 1) * n])) for i in range(4))


def mirror(deal):
  h0, h1, h2, h3 = deal
  return (h1, h0, h3, h2)


def play_deal(g, policy, exploiter, deal, lbr):
  s = t.initial_state(*deal)
  belief = Belief(g, exploiter, s)
  while not t.is_terminal(s):
    if s[4] == exploiter:
      a = lbr.choose(s, belief)
    else:
      a = sample_action(policy.action_probs(g, s), lbr.prng)
      belief.observe(policy, s, a)
    s = g.step(s, a)
  p0 = t.payoff(s)
  return p0 if exploiter == 0 else -p0


def evaluate_lbr(g, policy, exploiter, n_pairs, seed=0, n_samples=48,
                 log_every=10, label=""):
  rng = random.Random(seed)
  lbr = LBR(g, policy, exploiter, n_samples=n_samples, seed=seed)
  vals = []
  deals = []
  t0 = time.time()
  for i in range(n_pairs):
    d = deal_random(g, rng)
    p1 = play_deal(g, policy, exploiter, d, lbr)
    p2 = play_deal(g, policy, exploiter, mirror(d), lbr)
    deals += [p1, p2]
    v = 0.5 * (p1 + p2)
    vals.append(v)
    if (i + 1) % log_every == 0 or i + 1 == n_pairs:
      a = np.array(vals)
      m, se = a.mean(), a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else 0
      print(json.dumps({"label": label, "policy": policy.name,
                        "exploiter": exploiter, "pairs": i + 1,
                        "lbr_mpd": round(1000 * m, 1),
                        "ci95_mpd": round(1960 * se, 1),
                        "elapsed_s": round(time.time() - t0, 1)}), flush=True)
  a = np.array(vals)
  from collections import Counter as _C
  dist = dict(sorted(_C(int(x) for x in deals).items()))
  print(json.dumps({"label": label, "policy": policy.name, "exploiter": exploiter,
                    "payoff_distribution": {str(k): v for k, v in dist.items()},
                    "n_deals": len(deals)}), flush=True)
  return 1000 * a.mean(), 1960 * a.std(ddof=1) / math.sqrt(len(a))


# ---------------------------------------------------------------------------
# exact best response / exploitability (small configs)
# ---------------------------------------------------------------------------

def deal_classes(g):
  """All deal classes (h0..h3) with chance weight = #card-instance deals."""
  deck = g.deck
  n = g.n_cards
  out = []
  hc0 = t.hand_classes(deck, n)
  for h0 in hc0:
    d1 = deck - Counter(h0)
    w0 = sum(log_choose(deck[c], Counter(h0)[c]) for c in set(h0))
    for h1 in t.hand_classes(d1, n):
      d2 = d1 - Counter(h1)
      w1 = sum(log_choose(d1[c], Counter(h1)[c]) for c in set(h1))
      for h2 in t.hand_classes(d2, n):
        d3 = d2 - Counter(h2)
        w2 = sum(log_choose(d2[c], Counter(h2)[c]) for c in set(h2))
        for h3 in t.hand_classes(d3, n):
          w3 = sum(log_choose(d3[c], Counter(h3)[c]) for c in set(h3))
          out.append(((h0, h1, h2, h3), math.exp(w0 + w1 + w2 + w3)))
  tot = sum(w for _, w in out)
  return [(d, w / tot) for d, w in out]


def exact_exploitability(g, policy, exploiter):
  """Value of the exact best response of `exploiter` vs π (points/deal)."""
  ex = exploiter
  infosets = {}          # I -> list of (state, seq, p_minus_i)

  def ikey(s, seq):
    return (s[0][ex], s[0][ex + 2], seq)

  # phase 1: enumerate histories, collect exploiter infosets with reach
  def enum(s, seq, p):
    if t.is_terminal(s):
      return
    if s[4] == ex:
      infosets.setdefault(ikey(s, seq), []).append((s, seq, p))
      for a in g.legal(s):
        enum(g.step(s, a), seq + (a,), p)
    else:
      for a, pr in policy.action_probs(g, s).items():
        if pr > 0:
          enum(g.step(s, a), seq + (a,), p * pr)

  root_val = 0.0
  deals = deal_classes(g)
  roots = []
  for d, w in deals:
    s = t.initial_state(*d)
    roots.append((s, w))
    enum(s, (), w)

  # phase 2: values under BR (memo on (state, seq))
  memo = {}
  br_choice = {}

  def val(s, seq):
    key = (s, seq)
    if key in memo:
      return memo[key]
    if t.is_terminal(s):
      p0 = t.payoff(s)
      v = p0 if ex == 0 else -p0
    elif s[4] == ex:
      I = ikey(s, seq)
      if I not in br_choice:
        best, bv = None, -1e18
        for a in g.legal(s):
          cf = sum(p * val(g.step(h, a), sq + (a,))
                   for h, sq, p in infosets[I])
          if cf > bv:
            best, bv = a, cf
        br_choice[I] = best
      v = val(g.step(s, br_choice[I]), seq + (br_choice[I],))
    else:
      v = sum(pr * val(g.step(s, a), seq + (a,))
              for a, pr in policy.action_probs(g, s).items() if pr > 0)
    memo[key] = v
    return v

  for s, w in roots:
    root_val += w * val(s, ())
  return root_val, len(infosets)


# ---------------------------------------------------------------------------

def validate():
  small = Counter({'Z': 1, 'D': 1, '3': 4, 'K': 4, 'J': 4})
  tiny = Counter({'Z': 1, '3': 4, 'K': 4})
  ok_all = True
  for (nc, nl, dk, label) in [
      (1, 2, tiny, "1 card, 2 levels, tiny deck"),
      (1, 4, small, "1 card, 4 levels, small deck"),
      (2, 2, tiny, "2 cards, 2 levels, tiny deck"),
  ]:
    g = Game(nc, nl, dk)
    for pol in POLICIES.values():
      for ex in (0, 1):
        t0 = time.time()
        exact, nI = exact_exploitability(g, pol, ex)
        te = time.time() - t0
        m, ci = evaluate_lbr(g, pol, ex, n_pairs=400, seed=1, n_samples=32,
                             log_every=10**9, label=label)
        ok = m <= 1000 * exact + ci + 1e-6
        ok_all &= ok
        print(f"{label} | π={pol.name:12s} ex={ex} | EXACT={1000*exact:8.1f} "
              f"mp/d ({nI:,} infosets, {te:.1f}s) | LBR={m:8.1f} ± {ci:5.1f} "
              f"| ratio {m/(1000*exact) if exact>0 else float('nan'):.2f} "
              f"| {'OK' if ok else '*** LBR > EXACT ***'}", flush=True)
  if not ok_all:
    raise SystemExit(1)
  print("VALIDATION PASSED: LBR <= exact exploitability everywhere")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--validate", action="store_true")
  ap.add_argument("--run", action="store_true")
  ap.add_argument("--policies", default="random,maxcard,trucorunner")
  ap.add_argument("--pairs", type=int, default=500)
  ap.add_argument("--samples", type=int, default=48)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", default="lbr_results.json")
  args = ap.parse_args()
  if args.validate:
    validate()
  if args.run:
    g = Game()
    results = {}
    for name in args.policies.split(","):
      pol = POLICIES[name]
      for ex in (0, 1):
        m, ci = evaluate_lbr(g, pol, ex, args.pairs, seed=args.seed,
                             n_samples=args.samples, label="full")
        results[f"{name}/ex{ex}"] = {"lbr_mpd": m, "ci95": ci}
        json.dump(results, open(args.out, "w"), indent=2)
    for name in args.policies.split(","):
      a, b = results[f"{name}/ex0"], results[f"{name}/ex1"]
      results[f"{name}/mean"] = {"lbr_mpd": (a["lbr_mpd"] + b["lbr_mpd"]) / 2}
    json.dump(results, open(args.out, "w"), indent=2)
    print("FINAL " + json.dumps(results, indent=2))


if __name__ == "__main__":
  main()
