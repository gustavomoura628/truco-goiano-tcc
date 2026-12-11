#!/usr/bin/env python3
"""Batched LBR (sampled, 1-step lookahead, passive rollout) on the vectorized
engine. Same estimator as lbr.py, N deals at a time, CPU or GPU.

Belief: dense (N, P) weights over a GLOBAL table of P feasible ordered
hand-pairs (the defender's original hands), prior = combinatorial deal weight
given the exploiter's own 6 cards; consistency mask from played cards;
Bayes update with π evaluated on hypothetical states in one batch.
Rollouts: (deal, hypothesis, candidate action) triples as one VecTruco batch.
"""
import argparse
import json
import math
import time
from itertools import combinations_with_replacement

import torch

import truco_vec as V
from truco_vec import VecTruco, N_ACT, A_FOLD, A_CALL, A_CARD0, A_BET0

MANILHA_IDS = [6, 7, 8, 9]


# ---------------------------------------------------------------------------
# vectorized policies: probs(env) -> (M,16) over legal actions
# ---------------------------------------------------------------------------

def _highest_card_onehot(env, mask):
  cards = mask[:, A_CARD0:A_CARD0 + 10]
  score = cards.long() * (torch.arange(10, device=env.dev) + 1)[None, :]
  best = score.argmax(dim=1)
  out = torch.zeros(env.n, N_ACT, device=env.dev)
  out[env.arn, A_CARD0 + best] = 1.0
  return out


class Random:
  name = "random"

  def probs(self, env, mask):
    m = mask.float()
    return m / m.sum(1, keepdim=True).clamp(min=1)


class AcceptP:
  """highest card, never trucos, accepts a truco with prob p."""

  def __init__(self, p):
    self.p = p
    self.name = ("maxcard" if p >= 1 else "maxcard-fold" if p <= 0
                 else f"maxcard-p{int(round(p * 100))}")

  def probs(self, env, mask):
    out = _highest_card_onehot(env, mask)
    pend = env.pending
    out[pend] = 0.0
    out[pend, A_CALL] = self.p
    out[pend, A_FOLD] = 1.0 - self.p
    return out


class TrucoRunner:
  name = "trucorunner"

  def probs(self, env, mask):
    out = _highest_card_onehot(env, mask)
    me = env.to_act
    h = env.hands[env.arn, me] + env.hands[env.arn, (me + 2) % 4]
    has = (h[:, MANILHA_IDS].sum(1) > 0)
    pend = env.pending
    out[pend] = 0.0
    out[pend & has, A_CALL] = 1.0
    out[pend & ~has, A_FOLD] = 1.0
    return out


class Maniac:
  name = "maniac"

  def probs(self, env, mask):
    out = _highest_card_onehot(env, mask)
    bets = mask[:, A_BET0:A_BET0 + 4]
    canbet = bets.any(1)
    lvl = bets.long().argmax(1)
    out[canbet] = 0.0
    out[env.arn[canbet], A_BET0 + lvl[canbet]] = 1.0
    pend = env.pending & ~canbet
    out[pend] = 0.0
    out[pend, A_CALL] = 1.0
    return out


POLICIES = {p.name: p for p in (Random(), AcceptP(1.0), AcceptP(0.0), AcceptP(0.1),
                                AcceptP(0.5), AcceptP(0.9), TrucoRunner(), Maniac())}


def sample(probs, gen):
  return torch.multinomial(probs.clamp(min=0), 1, generator=gen).squeeze(1)


# ---------------------------------------------------------------------------
# hypothesis table + belief
# ---------------------------------------------------------------------------

def hypothesis_table(device):
  deck = V.DECK_COUNTS
  classes = []
  for combo in combinations_with_replacement(range(10), 3):
    v = [0] * 10
    for r in combo:
      v[r] += 1
    if all(v[r] <= deck[r] for r in range(10)):
      classes.append(v)
  HA, HB = [], []
  for a in classes:
    for b in classes:
      if all(a[r] + b[r] <= deck[r] for r in range(10)):
        HA.append(a)
        HB.append(b)
  HA = torch.tensor(HA, dtype=torch.int64, device=device)
  HB = torch.tensor(HB, dtype=torch.int64, device=device)
  return HA, HB


def lchoose_table(device):
  T = torch.full((5, 5), float("-inf"), device=device)
  for r in range(5):
    for k in range(r + 1):
      T[r, k] = math.lgamma(r + 1) - math.lgamma(k + 1) - math.lgamma(r - k + 1)
  return T


class Belief:
  """weights (N,P) over the defender's original hand-pairs."""

  def __init__(self, env, exploiter, HA, HB, T):
    self.env, self.ex, self.df = env, exploiter, 1 - exploiter
    self.HA, self.HB = HA, HB
    n, P, dev = env.n, HA.shape[0], env.dev
    own = env.hands[:, exploiter] + env.hands[:, exploiter + 2]           # (N,10)
    res = env.deck_counts[None, :] - own                                   # (N,10)
    logw = torch.zeros(n, P, device=dev)
    for c0 in range(0, n, 64):                                             # chunk deals
      r = res[c0:c0 + 64]                                                  # (n',10)
      la = T[r[:, None, :].expand(-1, P, -1), HA[None].expand(r.shape[0], -1, -1)]
      r2 = r[:, None, :] - HA[None]
      lb = T[r2.clamp(min=0), HB[None].expand(r.shape[0], -1, -1)]
      lb = torch.where(r2 < 0, torch.full_like(lb, float("-inf")), lb)
      logw[c0:c0 + 64] = (la + lb).sum(-1)
    w = torch.exp(logw - logw.max(1, keepdim=True).values)
    self.w = w / w.sum(1, keepdim=True)
    self.w0 = self.w.clone()                                               # prior, for the collapse fallback

  def consistency(self):
    played = self.env.played_counts()                                      # (N,4,10)
    pa, pb = played[:, self.df], played[:, self.df + 2]                     # (N,10)
    ok = (self.HA[None] >= pa[:, None, :]).all(-1) & (self.HB[None] >= pb[:, None, :]).all(-1)
    self.w = self.w * ok
    return pa, pb

  def hyp_env(self, deal_idx, hyp_idx, pa, pb):
    """Env batch: deal rows deal_idx with defender hands := hypothesis hyp_idx."""
    e = self.env.gather(deal_idx)
    e.hands[:, self.df] = self.HA[hyp_idx] - pa[deal_idx]
    e.hands[:, self.df + 2] = self.HB[hyp_idx] - pb[deal_idx]
    return e

  def observe(self, policy, action, deals, chunk=1_000_000):
    """Defender acted in `deals` (bool mask) with `action` (N,): Bayes update."""
    pa, pb = self.consistency()
    live = self.w > 0
    live[~deals] = False
    d_idx, h_idx = torch.nonzero(live, as_tuple=True)
    if len(d_idx) == 0:
      return
    fac = torch.zeros(len(d_idx), device=self.env.dev)
    for c0 in range(0, len(d_idx), chunk):
      di, hi = d_idx[c0:c0 + chunk], h_idx[c0:c0 + chunk]
      e = self.hyp_env(di, hi, pa, pb)
      pr = policy.probs(e, e.legal_mask())
      fac[c0:c0 + chunk] = pr[torch.arange(len(di), device=e.dev), action[di]]
    self.w[d_idx, h_idx] *= fac
    tot = self.w.sum(1, keepdim=True)
    dead = deals & (tot.squeeze(1) <= 0)
    if bool(dead.any()):
      # the modelled policy gave ~0 probability to what the opponent just did (model mismatch or underflow):
      # fall back to the prior restricted to hypotheses consistent with the cards seen so far.
      ok = (self.HA[None] >= pa[dead][:, None, :]).all(-1) & (self.HB[None] >= pb[dead][:, None, :]).all(-1)
      self.w[dead] = self.w0[dead] * ok
      self.n_collapsed = getattr(self, "n_collapsed", 0) + int(dead.sum())
      tot = self.w.sum(1, keepdim=True)
    self.w = torch.where(deals[:, None], self.w / tot.clamp(min=1e-300), self.w)


# ---------------------------------------------------------------------------
# exploiter decision (sampled 1-step, passive rollout) — batched
# ---------------------------------------------------------------------------

def rollout(env, policy, exploiter, passive, gen, max_steps=60):
  for _ in range(max_steps):
    if bool(env.done.all()):
      break
    mask = env.legal_mask()
    p_def = policy.probs(env, mask)
    p_ex = passive.probs(env, mask)
    pr = torch.where((env.to_act == exploiter)[:, None], p_ex, p_def)
    pr = torch.where(env.done[:, None], torch.ones_like(pr) / N_ACT, pr)
    env.step(sample(pr, gen))
  p0 = env.payoff0.float()
  return p0 if exploiter == 0 else -p0


def choose(belief, policy, exploiter, deals, K, gen, passive):
  """deals: bool mask of deals where the exploiter acts. -> actions (N,)"""
  env = belief.env
  n, dev = env.n, env.dev
  act = torch.zeros(n, dtype=torch.int64, device=dev)
  d_idx = torch.nonzero(deals).flatten()
  if len(d_idx) == 0:
    return act
  pa, pb = belief.consistency()
  w = belief.w[d_idx]
  w = w / w.sum(1, keepdim=True)
  hyps = torch.multinomial(w, K, replacement=True, generator=gen)           # (D,K)
  mask = env.legal_mask()[d_idx]                                           # (D,16)
  # triples (deal, hyp, action) for legal actions
  D = len(d_idx)
  dd, aa = torch.nonzero(mask, as_tuple=True)                              # legal pairs
  dd_full = dd.repeat_interleave(K)
  aa_full = aa.repeat_interleave(K)
  kk_full = torch.arange(K, device=dev).repeat(len(dd))
  hyp_full = hyps[dd_full, kk_full]
  e = belief.hyp_env(d_idx[dd_full], hyp_full, pa, pb)
  e.step(aa_full)
  vals = rollout(e, policy, exploiter, passive, gen)                        # (M,)
  # average per (deal, action)
  key = dd_full * N_ACT + aa_full
  sums = torch.zeros(D * N_ACT, device=dev).scatter_add_(0, key, vals)
  cnt = torch.zeros(D * N_ACT, device=dev).scatter_add_(0, key, torch.ones_like(vals))
  q = (sums / cnt.clamp(min=1)).view(D, N_ACT)
  q[~mask] = float("-inf")
  act[d_idx] = q.argmax(1)
  return act


# ---------------------------------------------------------------------------

def evaluate(policy_name, exploiter, n_deals, device="cpu", K=48, seed=0, log_every=1,
             batch=256, detail=False):
  """detail=True additionally returns a dict decomposing the exploiter's gain by deal type
  (who raised first / who folded), hand strength, and bluff / fold statistics — i.e. WHERE
  the policy leaks points to the best responder."""
  policy = POLICIES[policy_name] if isinstance(policy_name, str) else policy_name
  policy_name = policy.name
  # a test-time search policy (search_vec.SearchPolicy) acts through its own belief; the exploiter models it
  # by its blueprint (any fixed model keeps LBR a valid lower bound), and the searcher assumes the exploiter
  # plays the blueprint too (the deployment condition: the opponent is unknown).
  is_search = getattr(policy, "is_search", False)
  model = policy.bp if is_search else policy
  passive = AcceptP(1.0)
  dev = torch.device(device)
  gen = torch.Generator(device=device).manual_seed(seed)
  HA, HB = hypothesis_table(dev)
  T = lchoose_table(dev)
  man = torch.zeros(10, dtype=torch.bool, device=dev); man[MANILHA_IDS] = True
  seat_team = torch.arange(4, device=dev) % 2
  pays = []
  recs = {k: [] for k in ("pts", "first", "folder", "ex_strong", "df_strong", "pot", "fold_lvl", "steps", "tricks",
                          "ex_raises", "df_raises", "df_faced_w", "df_fold_w", "df_faced_s", "df_fold_s",
                          "ex_faced_w", "ex_fold_w", "ex_faced_s", "ex_fold_s")}
  t0 = time.time()
  n_batches = max(1, n_deals // batch)
  for b in range(n_batches):
    env = VecTruco(batch, device=device)
    deals = env.random_deals(gen)
    # mirrored: second half = first half with teams swapped
    half = batch // 2
    d2 = deals[:half][:, [1, 0, 3, 2]]
    deals = torch.cat([deals[:half], d2], 0)
    env.reset(deals=deals)
    belief = Belief(env, exploiter, HA, HB, T)
    own_belief = Belief(env, 1 - exploiter, HA, HB, T) if is_search else None
    has_man = man[deals].any(-1)
    ex_strong = (has_man & (seat_team[None, :] == exploiter)).any(1)
    df_strong = (has_man & (seat_team[None, :] != exploiter)).any(1)
    z = lambda: torch.zeros(batch, dtype=torch.int64, device=dev)
    first = torch.full((batch,), -1, dtype=torch.int64, device=dev)     # 0 exploiter raised first, 1 defender
    folder = torch.full((batch,), -1, dtype=torch.int64, device=dev)    # 0 exploiter folded, 1 defender folded
    fold_lvl = z(); nsteps = z(); ex_raises = z(); df_raises = z()
    c = {k: z() for k in ("df_faced_w", "df_fold_w", "df_faced_s", "df_fold_s", "ex_faced_w", "ex_fold_w", "ex_faced_s", "ex_fold_s")}
    steps = 0
    while not bool(env.done.all()):
      live = ~env.done
      ex_turn = live & (env.to_act == exploiter)
      df_turn = live & (env.to_act != exploiter)
      acts = torch.zeros(batch, dtype=torch.int64, device=dev)
      if ex_turn.any():
        acts += choose(belief, model, exploiter, ex_turn, K, gen, passive)
      if df_turn.any():
        if is_search:
          a_def = policy.act(env, own_belief, df_turn, gen, model)
        else:
          mask = env.legal_mask()
          pr = policy.probs(env, mask)
          pr = torch.where(df_turn[:, None], pr, torch.ones_like(pr) / N_ACT)
          a_def = sample(pr, gen)
        belief.observe(model, a_def, df_turn)
        acts = torch.where(df_turn, a_def, acts)
      if is_search and ex_turn.any():
        own_belief.observe(model, acts, ex_turn)
      is_bet, is_fold = live & (acts >= A_BET0), live & (acts == A_FOLD)
      pend = env.pending & live
      first = torch.where(is_bet & (first < 0), df_turn.long(), first)
      folder = torch.where(is_fold, df_turn.long(), folder)
      fold_lvl = torch.where(is_fold, env.ladder[torch.clamp(env.bet_idx, min=0)], fold_lvl)
      ex_raises += (is_bet & ex_turn).long(); df_raises += (is_bet & df_turn).long()
      c["df_faced_w"] += (pend & df_turn & ~ex_strong).long(); c["df_fold_w"] += (is_fold & df_turn & ~ex_strong).long()
      c["df_faced_s"] += (pend & df_turn & ex_strong).long();  c["df_fold_s"] += (is_fold & df_turn & ex_strong).long()
      c["ex_faced_w"] += (pend & ex_turn & ~df_strong).long(); c["ex_fold_w"] += (is_fold & ex_turn & ~df_strong).long()
      c["ex_faced_s"] += (pend & ex_turn & df_strong).long();  c["ex_fold_s"] += (is_fold & ex_turn & df_strong).long()
      nsteps += live.long()
      env.step(acts)
      steps += 1
    p0 = env.payoff0.float()
    p = p0 if exploiter == 0 else -p0
    pairs = 0.5 * (p[:half] + p[half:])
    pays.append(pairs.cpu())
    if detail:
      for k, v in (("pts", p), ("first", first), ("folder", folder), ("ex_strong", ex_strong), ("df_strong", df_strong),
                   ("pot", env.pot), ("fold_lvl", fold_lvl), ("steps", nsteps), ("tricks", env.n_rounds),
                   ("ex_raises", ex_raises), ("df_raises", df_raises), *c.items()):
        recs[k].append(v.cpu())
    allp = torch.cat(pays)
    m, se = allp.mean().item(), (allp.std().item() / math.sqrt(len(allp)) if len(allp) > 1 else 0)
    if (b + 1) % log_every == 0 or b + 1 == n_batches:
      print(json.dumps({"policy": policy_name, "exploiter": exploiter, "pairs": len(allp),
                        "lbr_mpd": round(1000 * m, 1), "ci95_mpd": round(1960 * se, 1),
                        "elapsed_s": round(time.time() - t0, 1)}), flush=True)
  allp = torch.cat(pays)
  m, ci = 1000 * allp.mean().item(), 1960 * allp.std().item() / math.sqrt(len(allp))
  if not detail:
    return m, ci
  R = {k: torch.cat(v) for k, v in recs.items()}
  return m, ci, leak_report(R)


def leak_report(R):
  """Decompose the exploiter's mp/d into deal types. contribution = sum(pts in type) / all deals (mp/d),
  so contributions add up to the LBR value."""
  pts, n = R["pts"], len(R["pts"])
  f = lambda mask: round(mask.float().mean().item(), 4)
  def bucket(mask, name):
    k = int(mask.sum())
    return {"type": name, "freq": round(k / n, 4), "mean_pts": round(pts[mask].mean().item(), 3) if k else 0.0,
            "contrib_mpd": round(1000 * pts[mask].sum().item() / n, 1),
            "ex_strong": f(R["ex_strong"][mask]) if k else 0.0, "df_strong": f(R["df_strong"][mask]) if k else 0.0}
  quiet = R["first"] < 0
  types = [bucket(quiet, "no raise (card play only)")]
  for fr, who in ((0, "exploiter"), (1, "defender")):
    for fo, fname in ((-1, "showdown"), (0, "exploiter folds"), (1, "defender folds")):
      types.append(bucket((R["first"] == fr) & (R["folder"] == fo), f"{who} raised first -> {fname}"))
  out = {"lbr_mpd": round(1000 * pts.mean().item(), 1), "deals": n, "by_type": types,
         "ex_strong_frac": f(R["ex_strong"]), "mpd_ex_strong": round(1000 * pts[R["ex_strong"]].mean().item(), 1),
         "mpd_ex_weak": round(1000 * pts[~R["ex_strong"]].mean().item(), 1),
         "ex_raises_per_deal": round(R["ex_raises"].float().mean().item(), 3), "df_raises_per_deal": round(R["df_raises"].float().mean().item(), 3),
         "ex_raised_first": f(R["first"] == 0), "df_raised_first": f(R["first"] == 1),
         "df_fold_rate_vs_ex_weak": round(R["df_fold_w"].sum().item() / max(R["df_faced_w"].sum().item(), 1), 4),
         "df_fold_rate_vs_ex_strong": round(R["df_fold_s"].sum().item() / max(R["df_faced_s"].sum().item(), 1), 4),
         "ex_fold_rate_vs_df_weak": round(R["ex_fold_w"].sum().item() / max(R["ex_faced_w"].sum().item(), 1), 4),
         "ex_fold_rate_vs_df_strong": round(R["ex_fold_s"].sum().item() / max(R["ex_faced_s"].sum().item(), 1), 4),
         "df_folds_while_strong_frac": f(R["df_strong"][R["folder"] == 1]) if (R["folder"] == 1).any() else 0.0,
         "df_fold_level_hist": {int(k): int(v) for k, v in zip(*torch.unique(R["fold_lvl"][R["folder"] == 1], return_counts=True))},
         "pot_end": {int(k): f(R["pot"] == k) for k in (1, 3, 6, 9, 12)},
         "payoff_hist": {int(k): int(v) for k, v in zip(*torch.unique(pts.long(), return_counts=True))},
         "deal_len": round(R["steps"].float().mean().item(), 2), "tricks": round(R["tricks"].float().mean().item(), 2)}
  return out


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--policies", default="maxcard-fold,maxcard,trucorunner,random,maniac")
  ap.add_argument("--deals", type=int, default=1024)
  ap.add_argument("--batch", type=int, default=256)
  ap.add_argument("--K", type=int, default=48)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", default="lbr_vec_results.json")
  args = ap.parse_args()
  res = {}
  for name in args.policies.split(","):
    for ex in (0, 1):
      m, ci = evaluate(name, ex, args.deals, device=args.device, K=args.K, seed=args.seed,
                       batch=args.batch)
      res[f"{name}/ex{ex}"] = {"lbr_mpd": m, "ci95": ci}
      json.dump(res, open(args.out, "w"), indent=2)
  print("FINAL " + json.dumps(res, indent=2))
