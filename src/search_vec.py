#!/usr/bin/env python3
"""Test-time search on top of a blueprint policy (sampled 1-ply lookahead with blueprint rollouts).

At each decision the searcher holds an exact Bayesian belief over the opponent's hand-pair (lbr_vec.Belief,
conditioned on the opponent playing a known model policy), samples K hypotheses, plays every legal action
and rolls the deal out to the end with the blueprint on its own side and the model on the opponent's side.
Q(a) = mean payoff over the K rollouts (points). The action rule turns Q into a distribution:
  argmax  : one-hot on argmax Q
  softmax : p(a) ∝ exp(beta·Q(a))                      (blueprint ignored)
  bayes   : p(a) ∝ pi(a)·exp(beta·Q(a))                 (blueprint prior, KL-regularised improvement)
beta -> 0 recovers the blueprint, beta -> inf the argmax. K is the compute budget.
Runs batched on the GPU; deals are chunked so K·|legal|·chunk env rows fit."""
import argparse, json, os, time, torch
import lbr_vec as L
from truco_vec import VecTruco, N_ACT


class SearchPolicy:
  is_search = True

  ROWS_BUDGET = 600_000   # (deal, hypothesis, action) rollout rows per batch; ~1-2 GB peak on a 3090

  def __init__(self, blueprint, K=48, act="bayes", beta=1.0, chunk=None, name=None):
    self.bp, self.K, self.rule, self.beta = blueprint, K, act, beta
    self.chunk = chunk or max(1, min(256, self.ROWS_BUDGET // (K * N_ACT)))   # auto: fewer deals per batch at large K
    self.name = name or f"{blueprint.name}+search(K={K},{act}" + (f",b={beta:g})" if act != "argmax" else ")")

  @torch.no_grad()
  def q_values(self, env, belief, d_idx, gen, opp_model):
    """Q (D,16) in points for the searcher (side belief.ex) at deals d_idx; -inf on illegal."""
    dev = env.dev; K = self.K
    pa, pb = belief.consistency()
    w = belief.w[d_idx]; w = w / w.sum(1, keepdim=True)
    hyps = torch.multinomial(w, K, replacement=True, generator=gen)             # (D,K) shared across actions
    mask = env.legal_mask()[d_idx]
    dd, aa = torch.nonzero(mask, as_tuple=True)
    dd_full = dd.repeat_interleave(K); aa_full = aa.repeat_interleave(K)
    kk_full = torch.arange(K, device=dev).repeat(len(dd))
    e = belief.hyp_env(d_idx[dd_full], hyps[dd_full, kk_full], pa, pb)
    e.step(aa_full)
    me = belief.ex
    for _ in range(60):
      if bool(e.done.all()): break
      m = e.legal_mask()
      pr = torch.where((e.to_act == me)[:, None], self.bp.probs(e, m), opp_model.probs(e, m))
      pr = torch.where(e.done[:, None], torch.ones_like(pr) / N_ACT, pr)
      e.step(L.sample(pr, gen))
    vals = e.payoff0.float() * (1 if me == 0 else -1)
    key = dd_full * N_ACT + aa_full; D = len(d_idx)
    sums = torch.zeros(D * N_ACT, device=dev).scatter_add_(0, key, vals)
    cnt = torch.zeros(D * N_ACT, device=dev).scatter_add_(0, key, torch.ones_like(vals))
    q = (sums / cnt.clamp(min=1)).view(D, N_ACT); q[~mask] = float("-inf")
    return q, mask

  @torch.no_grad()
  def act(self, env, belief, deals, gen, opp_model):
    """deals: bool mask of rows where the searcher is to act -> actions (N,) (zeros elsewhere)."""
    n, dev = env.n, env.dev
    out = torch.zeros(n, dtype=torch.int64, device=dev)
    d_all = torch.nonzero(deals).flatten()
    if len(d_all) == 0: return out
    for c0 in range(0, len(d_all), self.chunk):
      d_idx = d_all[c0:c0 + self.chunk]
      q, mask = self.q_values(env, belief, d_idx, gen, opp_model)
      if self.rule == "argmax":
        p = torch.zeros_like(q); p[torch.arange(len(d_idx), device=dev), q.argmax(1)] = 1.0
      else:
        logit = self.beta * q
        if self.rule == "bayes":
          pi = self.bp.probs(env, env.legal_mask())[d_idx]
          logit = logit + torch.log(pi.clamp(min=1e-12))
        logit[~mask] = float("-inf")
        p = torch.softmax(logit, 1)
      out[d_idx] = L.sample(p, gen)
    return out


def load_ckpt(spec, dev):
  """ckpt path -> NetPolicy; or a lbr_vec baseline name."""
  if spec in L.POLICIES: return L.POLICIES[spec]
  from ppo_selfplay import Net, NetPolicy
  ck = torch.load(spec, map_location=dev, weights_only=False)
  net = Net(ck["obs_dim"], ck["hidden"]).to(dev); net.load_state_dict(ck["net"]); net.eval()
  base = os.path.splitext(os.path.basename(spec))[0]
  name = os.path.basename(os.path.dirname(os.path.abspath(spec))) if (base.startswith("ckpt_") or base in ("latest", "BEST")) else base
  return NetPolicy(net, name=name)


def model_of(policy):
  """What an opponent is assumed to play, for belief updates and rollouts."""
  return policy.bp if isinstance(policy, SearchPolicy) else policy


@torch.no_grad()
def match(pa, pb, n, gen, dev, HA=None, HB=None, T=None, batch=1024, assume_bp=False, opp_models=None):
  """opp_models: optional {id(policy): model} — what each searching side assumes its opponent plays (overrides assume_bp)."""
  """Mirrored match (deal i as both seats), run in batches of `batch` deals. Either side may be a
  SearchPolicy. Returns pa's stats."""
  if HA is None: HA, HB = L.hypothesis_table(dev); T = L.lchoose_table(dev)
  pts_all = []
  for b0 in range(0, n, batch):
    nb = min(batch, n - b0)
    pts_all.append(_match_batch(pa, pb, nb, gen, dev, HA, HB, T, assume_bp, opp_models))
  pts = torch.cat(pts_all); half = len(pts) // 2
  # each batch is [mão half | pé half]; rebuild the pairing
  mao = torch.cat([p[:len(p) // 2] for p in pts_all]); pe = torch.cat([p[len(p) // 2:] for p in pts_all]); paired = mao + pe
  return {"mpd": 1000 * pts.mean().item(), "ci95_paired": 1000 * 1.96 * paired.std().item() / (2 * len(paired) ** 0.5),
          "mpd_as_mao": 1000 * mao.mean().item(), "mpd_as_pe": 1000 * pe.mean().item(),
          "win": 100 * (pts > 0).float().mean().item(), "loss": 100 * (pts < 0).float().mean().item(), "deals": len(pts)}


@torch.no_grad()
def _match_batch(pa, pb, n, gen, dev, HA, HB, T, assume_bp=False, opp_models=None):
  """assume_bp: a searcher models its opponent by its OWN blueprint (opponent unknown) instead of the opponent's true policy."""
  env = VecTruco(n, device=dev); d = env.random_deals(gen); half = n // 2
  d = torch.cat([d[:half], d[:half][:, [1, 0, 3, 2]]], 0); env.reset(deals=d)
  role = torch.cat([torch.zeros(half, dtype=torch.long, device=dev), torch.ones(half, dtype=torch.long, device=dev)])
  sides = []
  for seat in (0, 1):
    mine = role == seat                       # rows where pa occupies this seat
    for who, rows in ((pa, mine), (pb, ~mine)):
      sides.append((seat, who, rows))
  beliefs = {}
  for seat, who, rows in sides:
    if isinstance(who, SearchPolicy):
      beliefs[(seat, id(who))] = L.Belief(env, seat, HA, HB, T)
  def opp_model(who, opp):
    if opp_models and id(who) in opp_models: return opp_models[id(who)]
    return who.bp if assume_bp else model_of(opp)
  while not bool(env.done.all()):
    live = ~env.done; mask = env.legal_mask(); acts = torch.zeros(n, dtype=torch.long, device=dev)
    for seat, who, rows in sides:
      turn = live & rows & (env.to_act == seat)
      if not turn.any(): continue
      opp = pb if who is pa else pa
      if isinstance(who, SearchPolicy):
        acts = torch.where(turn, who.act(env, beliefs[(seat, id(who))], turn, gen, opp_model(who, opp)), acts)
      else:
        pr = who.probs(env, mask); pr = torch.where(live[:, None], pr, torch.ones_like(pr) / N_ACT)
        acts = torch.where(turn, L.sample(pr, gen), acts)
    for seat, who, rows in sides:              # searching sides observe the opponent's actions before stepping
      if isinstance(who, SearchPolicy):
        opp = pb if who is pa else pa
        obs = live & rows & (env.to_act == 1 - seat)
        if obs.any(): beliefs[(seat, id(who))].observe(opp_model(who, opp), acts, obs, chunk=200_000)
    env.step(acts)
  p0 = env.payoff0.float()
  return torch.where(role == 0, p0, -p0)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--blueprint", required=True); ap.add_argument("--opponent", default="")
  ap.add_argument("--K", type=int, nargs="+", default=[16, 48]); ap.add_argument("--rules", nargs="+", default=["argmax", "softmax:1", "bayes:1", "bayes:3"])
  ap.add_argument("--games", type=int, default=8192); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", default="")
  a = ap.parse_args(); dev = a.device
  bp = load_ckpt(a.blueprint, dev); opp = load_ckpt(a.opponent, dev) if a.opponent else bp
  HA, HB = L.hypothesis_table(dev); T = L.lchoose_table(dev)
  res = {}
  gen = torch.Generator(device=dev).manual_seed(a.seed)
  r = match(bp, opp, a.games, gen, dev, HA, HB, T); res["blueprint"] = r
  print(json.dumps({"variant": "blueprint (K=0)", **{k: round(v, 1) for k, v in r.items()}}), flush=True)
  for K in a.K:
    for rule in a.rules:
      name, _, beta = rule.partition(":"); beta = float(beta) if beta else 1.0
      sp = SearchPolicy(bp, K=K, act=name, beta=beta)
      gen = torch.Generator(device=dev).manual_seed(a.seed); t0 = time.time()
      r = match(sp, opp, a.games, gen, dev, HA, HB, T); r["s"] = round(time.time() - t0); res[sp.name] = r
      print(json.dumps({"variant": sp.name, **{k: round(v, 1) for k, v in r.items()}}), flush=True)
      if a.out: json.dump(res, open(a.out, "w"), indent=1)
  if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
  main()
