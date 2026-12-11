#!/usr/bin/env python3
"""Full evaluation on this machine: precision LBR (both roles) and a round-robin
cross-table over PPO checkpoints, the Deep CFR net (via adapter) and heuristics."""
import argparse, itertools, json, os, time, torch
import lbr_vec as L
from ppo_selfplay import Net, NetPolicy
from truco_vec import VecTruco, N_ACT, A_FOLD, A_CALL, A_BET0
from deepcfr_adapter import DeepCFRPolicy

def _ckpt_name(spec):
  base = os.path.splitext(os.path.basename(spec))[0]
  if base.startswith("ckpt_") or base in ("latest", "BEST"):
    parent = os.path.basename(os.path.dirname(os.path.abspath(spec)))
    if parent:
      return parent
  return base

def load(spec, dev):
  if spec == "deepcfr":
    return DeepCFRPolicy(device=dev)
  if spec in L.POLICIES:
    return L.POLICIES[spec]
  ck = torch.load(spec, map_location=dev, weights_only=False)
  if ck.get("kind") == "deep_cfr" or ("state_dict" in ck and "layers" in ck):
    return DeepCFRPolicy(path=spec, device=dev)
  net = Net(ck["obs_dim"], ck["hidden"]).to(dev); net.load_state_dict(ck["net"]); net.eval()
  return NetPolicy(net, name=_ckpt_name(spec))

@torch.no_grad()
def play(pa, pb, n, gen, dev):
  """Mirrored match: deal i is played twice, pa as team 0 (acts first) and as team 1.
  Returns a dict of everything the match tells us for free (row = pa's perspective)."""
  env = VecTruco(n, device=dev); d = env.random_deals(gen); half = n // 2
  d = torch.cat([d[:half], d[:half][:, [1, 0, 3, 2]]], 0); env.reset(deals=d)
  role = torch.cat([torch.zeros(half, dtype=torch.long, device=dev), torch.ones(half, dtype=torch.long, device=dev)])
  man = torch.zeros(10, dtype=torch.bool, device=dev); man[L.MANILHA_IDS] = True
  seat_team = torch.arange(4, device=dev) % 2
  has_man = man[d].any(-1)                                            # (N,4) seat holds a manilha
  row_strong = (has_man & (seat_team[None, :] == role[:, None])).any(1)
  col_strong = (has_man & (seat_team[None, :] != role[:, None])).any(1)
  z = lambda: torch.zeros(n, dtype=torch.long, device=dev)
  bets = {"row": z(), "col": z()}; faced = {"row": z(), "col": z()}; calls = {"row": z(), "col": z()}; folds = {"row": z(), "col": z()}
  first_raiser = torch.full((n,), -1, dtype=torch.long, device=dev)   # 0 row, 1 col
  steps = z()
  for _ in range(64):
    if bool(env.done.all()): break
    live = ~env.done; row_turn = env.to_act == role
    m = env.legal_mask(); pr = torch.where(row_turn[:, None], pa.probs(env, m), pb.probs(env, m))
    pr = torch.where(env.done[:, None], torch.ones_like(pr) / N_ACT, pr)
    a = torch.multinomial(pr.clamp(min=0), 1, generator=gen).squeeze(1)
    is_bet, is_call, is_fold = live & (a >= A_BET0), live & (a == A_CALL), live & (a == A_FOLD)
    for side, sel in (("row", live & row_turn), ("col", live & ~row_turn)):
      bets[side] += (is_bet & sel).long(); faced[side] += (env.pending & sel).long()
      calls[side] += (is_call & sel).long(); folds[side] += (is_fold & sel).long()
    first_raiser = torch.where(is_bet & (first_raiser < 0), (~row_turn).long(), first_raiser)
    steps += live.long()
    env.step(a)
  p0 = env.payoff0.float(); pts = torch.where(role == 0, p0, -p0)
  paired = pts[:half] + pts[half:]                                    # same deal, both seats: card luck cancels
  f = lambda t: round(t.float().mean().item(), 4)
  r = {"mpd": 1000 * pts.mean().item(), "ci95": 1960 * pts.std().item() / n ** 0.5,
       "ci95_paired": 1000 * 1.96 * paired.std().item() / (2 * half ** 0.5),
       "mpd_as_first": 1000 * pts[:half].mean().item(), "mpd_as_second": 1000 * pts[half:].mean().item(),
       "win": 100 * f(pts > 0), "loss": 100 * f(pts < 0), "tie": 100 * f(pts == 0),
       "win_as_first": 100 * f(pts[:half] > 0), "loss_as_first": 100 * f(pts[:half] < 0), "win_as_second": 100 * f(pts[half:] > 0), "loss_as_second": 100 * f(pts[half:] < 0),
       "avg_win_pts": pts[pts > 0].mean().item() if (pts > 0).any() else 0.0,
       "avg_loss_pts": pts[pts < 0].mean().item() if (pts < 0).any() else 0.0,
       "payoff_hist": {int(k): int(v) for k, v in zip(*torch.unique(pts.long(), return_counts=True))},
       "pot_end": {int(k): f(env.pot == k) for k in (1, 3, 6, 9, 12)},
       "fold_end": f(env.done & ((folds["row"] + folds["col"]) > 0)),
       "deal_len": f(steps), "tricks": f(env.n_rounds)}
  for side in ("row", "col"):
    strong = row_strong if side == "row" else col_strong
    raised = bets[side] > 0
    r[f"{side}_raises_per_deal"] = f(bets[side]); r[f"{side}_raised_first"] = f(first_raiser == (0 if side == "row" else 1))
    r[f"{side}_accept_rate"] = round(calls[side].sum().item() / max(faced[side].sum().item(), 1), 4)
    r[f"{side}_fold_rate"] = round(folds[side].sum().item() / max(faced[side].sum().item(), 1), 4)
    r[f"{side}_raise_rate_strong"] = f(raised[strong]); r[f"{side}_raise_rate_weak"] = f(raised[~strong])
  for side, strong, sg in (("row", row_strong, 1), ("col", col_strong, -1)):    # win/mpd from that side's view, split by its own hand
    r[f"{side}_win_when_strong"] = 100 * f(sg * pts[strong] > 0); r[f"{side}_win_when_weak"] = 100 * f(sg * pts[~strong] > 0)
    r[f"{side}_mpd_when_strong"] = 1000 * sg * pts[strong].mean().item(); r[f"{side}_mpd_when_weak"] = 1000 * sg * pts[~strong].mean().item()
    r[f"{side}_strong_frac"] = f(strong)
  return r

def flip(r):
  """Same match from the column's perspective."""
  o = dict(r); o["mpd"], o["mpd_as_first"], o["mpd_as_second"] = -r["mpd"], -r["mpd_as_second"], -r["mpd_as_first"]
  o["win"], o["loss"], o["avg_win_pts"], o["avg_loss_pts"] = r["loss"], r["win"], -r["avg_loss_pts"], -r["avg_win_pts"]
  o["win_as_first"], o["loss_as_first"], o["win_as_second"], o["loss_as_second"] = r["loss_as_second"], r["win_as_second"], r["loss_as_first"], r["win_as_first"]
  o["payoff_hist"] = {-k: v for k, v in r["payoff_hist"].items()}
  for k in list(r):
    if k.startswith("row_"):
      o[k], o["col_" + k[4:]] = r["col_" + k[4:]], r[k]
  return o

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--mode", choices=["roundrobin", "lbr"], required=True)
  ap.add_argument("--policies", required=True, help="comma list: ckpt paths, 'deepcfr', or baseline names")
  ap.add_argument("--device", default="cuda")
  ap.add_argument("--games", type=int, default=32768)
  ap.add_argument("--pairs", type=int, default=2048)
  ap.add_argument("--out", default="")
  ap.add_argument("--include_self", action="store_true", help="also play each policy against itself (diagonal)")
  a = ap.parse_args()
  dev = a.device; gen = torch.Generator(device=dev).manual_seed(7)
  specs = a.policies.split(","); pols = {}
  for s in specs:
    p = load(s, dev); pols[p.name] = p
  names = list(pols)
  if a.mode == "roundrobin":
    table = {}
    for x, y in itertools.combinations(names, 2):
      r = play(pols[x], pols[y], a.games, gen, dev); table[(x, y)] = r; table[(y, x)] = flip(r)
    if a.include_self:
      for x in names: table[(x, x)] = play(pols[x], pols[x], a.games, gen, dev)
    w = max(len(x) for x in names)
    def show(title, cell):
      print(f"\n{title}"); print(" " * (w + 2) + "".join(f"{c[:12]:>14s}" for c in names))
      for r in names:
        print(f"{r:>{w}s}  " + "".join(f"{'—':>14s}" if (r, c) not in table else cell(table[(r, c)]).rjust(14) for c in names))
    show(f"mp/d ± paired CI95 (row beats column; {a.games} mirrored games/pair)", lambda t: f"{t['mpd']:+7.0f} ±{t['ci95_paired']:3.0f}")
    show("win% / loss% of deals (row vs column)", lambda t: f"{t['win']:4.1f}/{t['loss']:4.1f}")
    show("mp/d as first-to-act / as second (row vs column)", lambda t: f"{t['mpd_as_first']:+5.0f}/{t['mpd_as_second']:+5.0f}")
    tot = {r: sum(table[(r, c)]["mpd"] for c in names if c != r) / (len(names) - 1) for r in names}
    print("\nmean vs field:", json.dumps({k: round(v) for k, v in sorted(tot.items(), key=lambda kv: -kv[1])}))
    print("\nprofile vs field (means over opponents): raises/deal, raised-first, accept, fold, raise-with-manilha, raise-without, win% strong/weak")
    for r in names:
      cs = [table[(r, c)] for c in names if c != r]; g = lambda k: sum(t[k] for t in cs) / len(cs)
      print(f"{r:>{w}s}  raises {g('row_raises_per_deal'):.2f}  first {g('row_raised_first'):.2f}  accept {g('row_accept_rate'):.2f}  fold {g('row_fold_rate'):.2f}  "
            f"raise strong/weak {g('row_raise_rate_strong'):.2f}/{g('row_raise_rate_weak'):.2f}  win strong/weak {g('row_win_when_strong'):.0f}%/{g('row_win_when_weak'):.0f}%  "
            f"pot>1 {1 - sum(t['pot_end'][1] for t in cs) / len(cs):.2f}  fold-end {g('fold_end'):.2f}  tricks {g('tricks'):.2f}")
    if a.out: json.dump({f"{x}|{y}": v for (x, y), v in table.items()}, open(a.out, "w"), indent=1)
  else:
    res = {}
    for nm, p in pols.items():
      for ex in (0, 1):
        t0 = time.time()
        m, ci, leak = L.evaluate(p, ex, a.pairs * 2, device=dev, K=48, seed=123, batch=256, log_every=10**9, detail=True)
        res[f"{nm}/ex{ex}"] = {"lbr_mpd": round(m, 1), "ci95": round(ci, 1), "leak": leak}
        print(f"  where {nm} leaks (exploiter = seat {ex}): contributions add up to {leak['lbr_mpd']} mp/d")
        for t in leak["by_type"]:
          print(f"    {t['type']:<42s} {100*t['freq']:5.1f}% of deals  mean {t['mean_pts']:+6.2f} pts  -> {t['contrib_mpd']:+7.1f} mp/d   (ex has manilha {100*t['ex_strong']:3.0f}%, df {100*t['df_strong']:3.0f}%)")
        print(f"    ex raises/deal {leak['ex_raises_per_deal']}, df {leak['df_raises_per_deal']}; raised first ex {leak['ex_raised_first']} df {leak['df_raised_first']}; "
              f"df folds vs ex weak/strong raise {leak['df_fold_rate_vs_ex_weak']}/{leak['df_fold_rate_vs_ex_strong']}; ex folds vs df weak/strong {leak['ex_fold_rate_vs_df_weak']}/{leak['ex_fold_rate_vs_df_strong']}; "
              f"df folds while holding a manilha {leak['df_folds_while_strong_frac']}; mp/d when ex strong/weak {leak['mpd_ex_strong']}/{leak['mpd_ex_weak']}")
        print(json.dumps({"policy": nm, "exploiter": ex, "pairs": a.pairs, "lbr_mpd": round(m, 1), "ci95": round(ci, 1), "s": round(time.time() - t0)}), flush=True)
        if a.out: json.dump(res, open(a.out, "w"), indent=1)
      res[f"{nm}/mean"] = round((res[f"{nm}/ex0"]["lbr_mpd"] + res[f"{nm}/ex1"]["lbr_mpd"]) / 2, 1)
      print(f"LBR {nm}: mean {res[f'{nm}/mean']}", flush=True)
    if a.out: json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__":
  main()
