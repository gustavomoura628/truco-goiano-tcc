#!/usr/bin/env python3
"""PPO self-play on the vectorized 2v2 Truco engine (method #1 in ALGORITHMS.md).

One small MLP plays both agents (role bit in the observation). Each rollout =
a full batch of deals played to completion (episodes are short), so returns
are exact Monte-Carlo (no bootstrapping). A slice of the batch faces frozen
baselines for opponent diversity. Evaluation every K updates on the same
engine: head-to-head vs every baseline + LBR (batched) -> live exploitability
curve. Checkpoints to policy_zoo/ppo_<run>/.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import truco_vec as V
from truco_vec import VecTruco, N_ACT
import lbr_vec as L

BASELINES = [L.Random(), L.AcceptP(1.0), L.TrucoRunner()]   # Maniac dropped 2026-09-15 (Gus): a max-raise bot corrupts the self-play mix


class Net(nn.Module):
  def __init__(self, obs_dim, hidden=256):
    super().__init__()
    self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                              nn.Linear(hidden, hidden), nn.ReLU())
    self.pi = nn.Linear(hidden, N_ACT)
    self.v = nn.Linear(hidden, 1)

  def forward(self, obs):
    h = self.body(obs)
    return self.pi(h), self.v(h).squeeze(-1)


def masked_logits(logits, mask):
  return logits.masked_fill(~mask, -1e9)


class NetPolicy:
  """Adapter so lbr_vec can grade the net: probs(env, mask) -> (M,16)."""

  def __init__(self, net, name="ppo"):
    self.net, self.name = net, name

  @torch.no_grad()
  def probs(self, env, mask):
    logits, _ = self.net(env.observe())
    return F.softmax(masked_logits(logits, mask), dim=-1)


# ---------------------------------------------------------------------------

@torch.no_grad()
def rollout(net, n, device, gen, baseline_frac=0.25, max_steps=64):
  """Play n deals to completion. Returns flattened learner transitions."""
  env = VecTruco(n, device=device)
  env.reset(gen=gen)
  # opponent assignment: 0 = self-play, k>0 = baseline k-1 plays the other agent
  nb = len(BASELINES)
  opp = torch.zeros(n, dtype=torch.int64, device=device)
  n_base = int(n * baseline_frac)
  opp[:n_base] = torch.randint(1, nb + 1, (n_base,), generator=gen, device=device)
  net_role = torch.randint(0, 2, (n,), generator=gen, device=device)   # role in baseline envs
  obs_l, act_l, logp_l, val_l, actor_l, learn_l = [], [], [], [], [], []
  for _ in range(max_steps):
    if bool(env.done.all()):
      break
    live = ~env.done
    mask = env.legal_mask()
    obs = env.observe()
    logits, value = net(obs)
    lp = F.log_softmax(masked_logits(logits, mask), dim=-1)
    a_net = torch.multinomial(lp.exp(), 1, generator=gen).squeeze(1)
    # baseline actions where a baseline is to act
    a = a_net.clone()
    net_acts = live & ((opp == 0) | (env.to_act == net_role))
    for k, pol in enumerate(BASELINES):
      sel = live & (opp == k + 1) & (env.to_act != net_role)
      if sel.any():
        pr = pol.probs(env, mask)
        pr = torch.where(sel[:, None], pr, torch.ones_like(pr) / N_ACT)
        a = torch.where(sel, torch.multinomial(pr.clamp(min=0), 1, generator=gen).squeeze(1), a)
    a = torch.where(live, a, torch.zeros_like(a))
    obs_l.append(obs); act_l.append(a); logp_l.append(lp.gather(1, a[:, None]).squeeze(1))
    val_l.append(value); actor_l.append(env.to_act.clone()); learn_l.append(net_acts.clone())
    env.step(a)
  p0 = env.payoff0.float() / 12.0                                   # (n,)
  T = len(obs_l)
  actor = torch.stack(actor_l)                                       # (T,n)
  ret = torch.where(actor == 0, p0[None, :], -p0[None, :])           # return for the actor
  learn = torch.stack(learn_l)
  sel = learn.view(-1)
  batch = {
      "obs": torch.stack(obs_l).view(T * n, -1)[sel],
      "mask": None,
      "act": torch.stack(act_l).view(-1)[sel],
      "logp": torch.stack(logp_l).view(-1)[sel],
      "val": torch.stack(val_l).view(-1)[sel],
      "ret": ret.view(-1)[sel],
  }
  # legal masks are needed for the update's log-probs: recompute from obs is
  # not possible, so store them
  return batch, env, p0, opp, net_role


@torch.no_grad()
def rollout_with_masks(net, n, device, gen, baseline_frac=0.25, max_steps=64,
                       pool_nets=(), pool_frac=0.0, sign=1.0):
  """Opponent codes: 0 self-play; 1..nb a frozen baseline; nb+1.. a past
  checkpoint from `pool_nets` (historical opponent pool).
  sign: multiplies the learner's return target; -1 trains a policy that tries to LOSE."""
  env = VecTruco(n, device=device)
  env.reset(gen=gen)
  nb = len(BASELINES)
  opp = torch.zeros(n, dtype=torch.int64, device=device)
  n_base = int(n * baseline_frac)
  opp[:n_base] = torch.randint(1, nb + 1, (n_base,), generator=gen, device=device)
  n_pool = int(n * pool_frac) if pool_nets else 0
  if n_pool:
    opp[n_base:n_base + n_pool] = nb + 1 + torch.randint(0, len(pool_nets), (n_pool,),
                                                          generator=gen, device=device)
  net_role = torch.randint(0, 2, (n,), generator=gen, device=device)
  store = {k: [] for k in ("obs", "mask", "act", "logp", "val", "actor", "learn")}
  fold_end = torch.zeros(n, dtype=torch.bool, device=device)
  deal_len = torch.zeros(n, dtype=torch.int64, device=device)
  for _ in range(max_steps):
    if bool(env.done.all()):
      break
    live = ~env.done
    deal_len += live.long()
    mask = env.legal_mask()
    obs = env.observe()
    logits, value = net(obs)
    lp = F.log_softmax(masked_logits(logits, mask), dim=-1)
    a = torch.multinomial(lp.exp(), 1, generator=gen).squeeze(1)
    net_acts = live & ((opp == 0) | (env.to_act == net_role))
    for k, pol in enumerate(BASELINES):
      sel = live & (opp == k + 1) & (env.to_act != net_role)
      if sel.any():
        pr = pol.probs(env, mask)
        pr = torch.where(sel[:, None], pr, torch.ones_like(pr) / N_ACT)
        a = torch.where(sel, torch.multinomial(pr.clamp(min=0), 1, generator=gen).squeeze(1), a)
    for j, pnet in enumerate(pool_nets):
      sel = live & (opp == nb + 1 + j) & (env.to_act != net_role)
      if sel.any():
        pl, _ = pnet(obs)
        pr = F.softmax(masked_logits(pl, mask), dim=-1)
        pr = torch.where(sel[:, None], pr, torch.ones_like(pr) / N_ACT)
        a = torch.where(sel, torch.multinomial(pr.clamp(min=0), 1, generator=gen).squeeze(1), a)
    a = torch.where(live, a, torch.zeros_like(a))
    fold_end |= live & (a == V.A_FOLD)
    store["obs"].append(obs.half()); store["mask"].append(mask); store["act"].append(a)
    store["logp"].append(lp.gather(1, a[:, None]).squeeze(1)); store["val"].append(value)
    store["actor"].append(env.to_act.clone()); store["learn"].append(net_acts)
    env.step(a)
  p0 = env.payoff0.float() / 12.0
  T = len(store["obs"])
  actor = torch.stack(store["actor"])
  ret = torch.where(actor == 0, p0[None, :], -p0[None, :]) * sign
  sel = torch.stack(store["learn"]).view(-1)
  batch = {"obs": torch.stack(store["obs"]).view(T * n, -1)[sel],
           "mask": torch.stack(store["mask"]).view(T * n, -1)[sel],
           "act": torch.stack(store["act"]).view(-1)[sel],
           "logp": torch.stack(store["logp"]).view(-1)[sel],
           "val": torch.stack(store["val"]).view(-1)[sel],
           "ret": ret.view(-1)[sel],
           "actor": actor.view(-1)[sel]}
  stats = behavior_stats(batch, env, p0, opp, fold_end, deal_len)
  for k, pol in enumerate(BASELINES):
    m = opp == k + 1
    if m.any():
      pts = torch.where(net_role[m] == 0, p0[m], -p0[m]) * 12
      stats[f"train_vs_{pol.name}"] = round(1000 * pts.mean().item(), 0)
  m = opp > nb
  if m.any():
    pts = torch.where(net_role[m] == 0, p0[m], -p0[m]) * 12
    stats["train_vs_pool"] = round(1000 * pts.mean().item(), 0)
  return batch, stats


@torch.no_grad()
def behavior_stats(batch, env, p0, opp, fold_end, deal_len):
  """Cheap per-update behavior metrics from tensors already in memory."""
  st = {}
  act, mask, actor = batch["act"], batch["mask"], batch["actor"]
  obs = batch["obs"].float()
  is_bet = act >= V.A_BET0
  is_fold = act == V.A_FOLD
  is_call = act == V.A_CALL
  bet_legal = mask[:, V.A_BET0:].any(1)
  pending = mask[:, V.A_FOLD]
  # hand strength bucket from own two hands (obs[:, :20] = rank counts, J..Z): 0 weak (<=A),
  # 1 medium (best is 2/3), 2 strong (has a manilha)
  own = obs[:, :10] + obs[:, 10:20]
  best = (own > 0).float() * (torch.arange(10, device=obs.device) + 1)[None, :]
  best = best.max(1).values - 1                                  # rank id of best card
  bucket = torch.where(best >= 6, 2, torch.where(best >= 4, 1, 0))
  for r in (0, 1):
    m = actor == r
    if m.any():
      st[f"bet_rate_r{r}"] = round((is_bet & m).sum().item() / max((bet_legal & m).sum().item(), 1), 4)
      st[f"fold_rate_r{r}"] = round((is_fold & m).sum().item() / max((pending & m).sum().item(), 1), 4)
  for b, name in enumerate(("weak", "med", "strong")):
    m = bucket == b
    st[f"bet_rate_{name}"] = round((is_bet & m).sum().item() / max((bet_legal & m).sum().item(), 1), 4)
    st[f"accept_rate_{name}"] = round((is_call & m).sum().item() / max((pending & m).sum().item(), 1), 4)
  # deal-level
  pot = env.pot
  for lvl in (1, 3, 6, 9, 12):
    st[f"pot_end_{lvl}"] = round((pot == lvl).float().mean().item(), 4)
  st["fold_end_frac"] = round(fold_end.float().mean().item(), 4)
  st["deal_len"] = round(deal_len.float().mean().item(), 2)
  sp = opp == 0
  if sp.any():
    st["selfplay_agent0_mpd"] = round(1000 * 12 * p0[sp].mean().item(), 0)
  return st


def ppo_update(net, opt, batch, epochs=3, mb=16384, clip=0.2, ent_coef=0.05, vf_coef=0.5,
               gen=None, magnet=None, magnet_coef=0.0):
  """magnet: frozen copy of a recent net; adds magnet_coef * KL(pi_new || pi_magnet)
  (moving-magnet mirror descent, Sokota et al.) — damps overshooting / cycling."""
  n = batch["obs"].shape[0]
  adv = batch["ret"] - batch["val"]
  ev = 1.0 - adv.var().item() / (batch["ret"].var().item() + 1e-8)
  adv = (adv - adv.mean()) / (adv.std() + 1e-8)
  stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "clipfrac": 0.0, "kl_magnet": 0.0,
           "approx_kl": 0.0, "grad_norm": 0.0, "n": 0}
  for _ in range(epochs):
    perm = torch.randperm(n, device=batch["obs"].device, generator=gen)
    for i in range(0, n, mb):
      idx = perm[i:i + mb]
      obs = batch["obs"][idx].float()
      mask = batch["mask"][idx]
      logits, value = net(obs)
      lp_all = F.log_softmax(masked_logits(logits, mask), dim=-1)
      lp = lp_all.gather(1, batch["act"][idx][:, None]).squeeze(1)
      ratio = torch.exp(lp - batch["logp"][idx])
      a = adv[idx]
      pi_loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
      v_loss = F.mse_loss(value, batch["ret"][idx])
      p = lp_all.exp()
      ent = -(p * lp_all.masked_fill(~mask, 0)).sum(1).mean()
      loss = pi_loss + vf_coef * v_loss - ent_coef * ent
      kl_m = torch.zeros((), device=obs.device)
      if magnet is not None and magnet_coef > 0:
        with torch.no_grad():
          ml, _ = magnet(obs)
          mlp = F.log_softmax(masked_logits(ml, mask), dim=-1)
        kl_m = (p * (lp_all - mlp).masked_fill(~mask, 0)).sum(1).mean()
        loss = loss + magnet_coef * kl_m
      opt.zero_grad()
      loss.backward()
      gn = nn.utils.clip_grad_norm_(net.parameters(), 0.5)
      opt.step()
      stats["approx_kl"] += (batch["logp"][idx] - lp).mean().item()
      stats["grad_norm"] += float(gn)
      stats["pi_loss"] += pi_loss.item(); stats["v_loss"] += v_loss.item()
      stats["entropy"] += ent.item()
      stats["clipfrac"] += ((ratio - 1).abs() > clip).float().mean().item()
      stats["kl_magnet"] += float(kl_m); stats["n"] += 1
  k = max(stats.pop("n"), 1)
  out = {s: round(v / k, 4) for s, v in stats.items()}
  out["explained_var"] = round(ev, 4)
  return out


@torch.no_grad()
def head_to_head(net, device, gen, n=16384):
  """mp/d of the net vs each baseline, mirrored (net as agent 0 on deals D and
  as agent 1 on mirror(D))."""
  out = {}
  pol_net = NetPolicy(net)
  for pol in BASELINES:
    env = VecTruco(n, device=device)
    deals = env.random_deals(gen)
    half = n // 2
    deals = torch.cat([deals[:half], deals[:half][:, [1, 0, 3, 2]]], 0)
    env.reset(deals=deals)
    role = torch.cat([torch.zeros(half, dtype=torch.int64, device=device),
                      torch.ones(half, dtype=torch.int64, device=device)])
    for _ in range(64):
      if bool(env.done.all()):
        break
      mask = env.legal_mask()
      pn = pol_net.probs(env, mask)
      pb = pol.probs(env, mask)
      pr = torch.where((env.to_act == role)[:, None], pn, pb)
      pr = torch.where(env.done[:, None], torch.ones_like(pr) / N_ACT, pr)
      env.step(torch.multinomial(pr.clamp(min=0), 1, generator=gen).squeeze(1))
    p0 = env.payoff0.float()
    pts = torch.where(role == 0, p0, -p0)
    out[f"h2h_vs_{pol.name}"] = round(1000 * pts.mean().item(), 0)
    out[f"h2h_vs_{pol.name}_ci"] = round(1960 * pts.std().item() / (n ** 0.5), 0)
    hist = {int(v): int(c) for v, c in zip(*torch.unique(pts.long(), return_counts=True))}
    out[f"h2h_vs_{pol.name}_hist"] = hist
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", default="ppo_r0")
  ap.add_argument("--device", default="cuda")
  ap.add_argument("--n_envs", type=int, default=32768)
  ap.add_argument("--hidden", type=int, default=256)
  ap.add_argument("--lr", type=float, default=3e-4)
  ap.add_argument("--ent", type=float, default=0.05)
  ap.add_argument("--epochs", type=int, default=3)
  ap.add_argument("--mb", type=int, default=16384)
  ap.add_argument("--baseline_frac", type=float, default=0.25)
  ap.add_argument("--updates", type=int, default=100000)
  ap.add_argument("--minutes", type=float, default=1e9)
  ap.add_argument("--eval_every", type=int, default=25)
  ap.add_argument("--lbr_pairs", type=int, default=512)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--resume", default="")
  ap.add_argument("--pool_frac", type=float, default=0.0, help="fraction of envs vs past checkpoints")
  ap.add_argument("--pool_every", type=int, default=25, help="snapshot into the pool every K updates")
  ap.add_argument("--pool_size", type=int, default=16)
  ap.add_argument("--magnet", type=float, default=0.0, help="KL(pi||magnet) coefficient")
  ap.add_argument("--magnet_every", type=int, default=25, help="refresh the magnet every K updates")
  ap.add_argument("--ckpt_every_min", type=float, default=5.0, help="safety checkpoint cadence (minutes)")
  ap.add_argument("--ent_final", type=float, default=-1.0, help="anneal entropy coef linearly to this (by update count); <0 = constant")
  ap.add_argument("--lr_final", type=float, default=-1.0, help="anneal lr linearly to this; <0 = constant")
  ap.add_argument("--decay_updates", type=int, default=20000, help="updates over which ent/lr reach their final values, then hold")
  ap.add_argument("--frozen_opp", default="", help="ckpt path: a fixed opponent net used as the whole pool (never refreshed); "
                                                  "with --pool_frac 1 --baseline_frac 0 this trains a best response (RL exploiter)")
  ap.add_argument("--sign", type=float, default=1.0, help="return sign for the learner; -1 = train to lose")
  ap.add_argument("--out_root", default="runs_out", help="root directory for saved checkpoints and logs")
  args = ap.parse_args()

  dev = args.device
  torch.manual_seed(args.seed)
  gen = torch.Generator(device=dev).manual_seed(args.seed)
  out_dir = os.path.join(args.out_root, args.run)
  os.makedirs(out_dir, exist_ok=True)
  # self-describing run: manifest with args, code hashes, env, git hash (EXPERIMENTS.md protocol)
  try:
    import hashlib, platform, subprocess, socket
    here = os.path.dirname(os.path.abspath(__file__))
    files = ["ppo_selfplay.py", "truco_vec.py", "lbr_vec.py", "truco_2v2.py"]
    md5s = {f: hashlib.md5(open(os.path.join(here, f), "rb").read()).hexdigest()[:8]
            for f in files if os.path.exists(os.path.join(here, f))}
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=here).stdout.strip()
    man = {"run": args.run, "start": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "code_md5": md5s,
           "git": git or None, "host": socket.gethostname(), "python": platform.python_version(),
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "obs_dim": VecTruco.OBS_DIM}
    mp = os.path.join(out_dir, "run_manifest.json")
    if os.path.exists(mp):                       # resumed: append a relaunch record, keep the original
      old = json.load(open(mp)); old.setdefault("relaunches", []).append(man["start"]); man = {**man, **{k: old[k] for k in ("start",)}, "relaunches": old["relaunches"]}
    json.dump(man, open(mp, "w"), indent=1)
  except Exception as e:
    print(f"manifest skipped: {e!r}", flush=True)
  net = Net(VecTruco.OBS_DIM, args.hidden).to(dev)
  opt = torch.optim.Adam(net.parameters(), lr=args.lr)
  import copy
  pool = []
  magnet = None
  def frozen_copy(sd=None):
    c = copy.deepcopy(net).eval()
    if sd is not None:
      c.load_state_dict(sd)
    for q in c.parameters():
      q.requires_grad_(False)
    return c
  start, steps_total, elapsed_prev = 0, 0, 0.0
  resume_path = args.resume
  if resume_path == "auto":
    resume_path = os.path.join(out_dir, "latest.pt") if os.path.exists(os.path.join(out_dir, "latest.pt")) else ""
  if resume_path:
    ck = torch.load(resume_path, map_location=dev, weights_only=False)
    net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); start = ck["update"]
    steps_total = ck.get("steps_total", 0); elapsed_prev = ck.get("elapsed_s", 0.0)
    if ck.get("magnet") is not None and args.magnet > 0:
      magnet = frozen_copy(ck["magnet"])
    for sd in ck.get("pool", []):
      pool.append(frozen_copy(sd))
    print(f"RESUME from {resume_path}: update {start}, steps {steps_total}, elapsed {elapsed_prev:.0f}s, "
          f"pool {len(pool)}, magnet {'yes' if magnet is not None else 'no'}", flush=True)
  if args.frozen_opp and not pool:                # a resume already restored it from latest.pt
    ck_o = torch.load(args.frozen_opp, map_location=dev, weights_only=False)
    o = Net(VecTruco.OBS_DIM, ck_o["hidden"]).to(dev).eval()
    o.load_state_dict(ck_o["net"])
    for q in o.parameters():
      q.requires_grad_(False)
    pool.append(o)
    print(f"FROZEN opponent {args.frozen_opp} (update {ck_o.get('update')}, eval {ck_o.get('eval')})", flush=True)
  if args.magnet > 0 and magnet is None:
    magnet = frozen_copy()
  log = open(os.path.join(out_dir, "train.log"), "a")

  def save_latest(u):
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "update": u,
                "obs_dim": VecTruco.OBS_DIM, "hidden": args.hidden,
                "steps_total": steps_total, "elapsed_s": time.time() - t0,
                "magnet": magnet.state_dict() if magnet is not None else None,
                "pool": [c.state_dict() for c in pool], "args": vars(args)},
               os.path.join(out_dir, "latest.tmp.pt"))
    os.replace(os.path.join(out_dir, "latest.tmp.pt"), os.path.join(out_dir, "latest.pt"))

  t0 = time.time() - elapsed_prev            # budget continues across resumes
  last_ckpt = time.time()
  u = start
  for u in range(start, args.updates):
    if (time.time() - t0) / 60 > args.minutes:
      print("DONE_BUDGET", flush=True)
      break
    # schedules (by update count, so they survive resumes): linear to *_final over decay_updates, then hold
    frac = min(1.0, u / max(args.decay_updates, 1))
    ent_now = args.ent + (args.ent_final - args.ent) * frac if args.ent_final >= 0 else args.ent
    lr_now = args.lr + (args.lr_final - args.lr) * frac if args.lr_final >= 0 else args.lr
    for g_ in opt.param_groups:
      g_["lr"] = lr_now
    net.eval()
    batch, tstats = rollout_with_masks(net, args.n_envs, dev, gen, args.baseline_frac,
                                       pool_nets=pool, pool_frac=args.pool_frac, sign=args.sign)
    steps_total += int(batch["obs"].shape[0])
    net.train()
    ustats = ppo_update(net, opt, batch, args.epochs, args.mb, ent_coef=ent_now, gen=gen,
                        magnet=magnet, magnet_coef=args.magnet)
    ustats["ent_coef"] = round(ent_now, 5); ustats["lr"] = lr_now
    if args.pool_frac > 0 and not args.frozen_opp and (u + 1) % args.pool_every == 0:
      pool.append(frozen_copy())
      if len(pool) > args.pool_size:
        pool.pop(0)
    if magnet is not None and (u + 1) % args.magnet_every == 0:
      magnet = frozen_copy()
    el = time.time() - t0
    rec = {"update": u + 1, "learner_steps": steps_total, "elapsed_s": round(el),
           "steps_per_s": round(steps_total / max(el, 1e-6)), "pool_size": len(pool),
           **tstats, **ustats}
    if (u + 1) % args.eval_every == 0 or u == start:
      net.eval()
      rec.update(head_to_head(net, dev, gen))
      pol = NetPolicy(net, name=f"{args.run}_u{u+1}")
      for ex in (0, 1):
        m, ci = L.evaluate(pol, ex, args.lbr_pairs * 2, device=dev, K=48, seed=args.seed,
                           batch=min(args.lbr_pairs * 2, 512), log_every=10**9)
        rec[f"lbr_ex{ex}"] = round(m); rec[f"lbr_ex{ex}_ci"] = round(ci)
      rec["lbr_mean"] = round((rec["lbr_ex0"] + rec["lbr_ex1"]) / 2)
      # every evaluated policy is kept (net only, ~0.5 MB each); optimizer state only in latest.pt
      torch.save({"net": net.state_dict(), "update": u + 1, "obs_dim": VecTruco.OBS_DIM,
                  "hidden": args.hidden, "eval": {k: v for k, v in rec.items() if "lbr" in k or "h2h" in k}},
                 os.path.join(out_dir, f"ckpt_{u+1:06d}.pt"))
      save_latest(u + 1)
      last_ckpt = time.time()
    elif time.time() - last_ckpt > 60 * args.ckpt_every_min:
      save_latest(u + 1)
      last_ckpt = time.time()
    line = json.dumps(rec)
    print(line, flush=True)
    log.write(line + "\n"); log.flush()
  else:
    print("DONE_UPDATES", flush=True)
  save_latest(u + 1 if (time.time() - t0) / 60 > args.minutes or u + 1 >= args.updates else u)


if __name__ == "__main__":
  main()
