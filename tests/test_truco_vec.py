#!/usr/bin/env python3
"""Verification suite for the vectorized engine truco_vec.VecTruco against the
pure-Python reference truco_2v2 (source of truth for the rules).

Run from openspiel-implementation/:   python3 -m pytest -q tests/test_truco_vec.py -s

What is checked (each test states its assertion):
  a. lockstep equivalence vs truco_2v2 under three action distributions
     (uniform / bet-heavy / fold-heavy): legal sets, full state, terminal payoff
     sign + magnitude, pot.
  b. terminal coverage: fold and showdown at every pot level, every tie pattern.
  c. mirrored symmetry: hands swapped between teams -> payoff0 exactly negated
     (deterministic order-invariant policies AND a hand-indexed random script).
  d. observation: deterministic; role-dependent; lossless w.r.t. the acting
     agent's information; leaks nothing about the opponents' hands.
  e. legal_mask(): the exact rule, recomputed from the state tensors.
  f. lbr_vec.POLICIES: valid distributions over legal actions only.
  g. (bonus) GPU engine == CPU engine on identical deals + actions (skipped if no CUDA).

Sign convention: both engines report payoff0 = milestone points for AGENT/TEAM 0
(positive when seats 0 and 2 win).  Fold pays the pot BEFORE the pending bet.
"""
import json
import os
import random
import sys
from collections import Counter

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import truco_2v2 as T                                  # noqa: E402
import truco_vec as V                                  # noqa: E402
from truco_vec import (VecTruco, N_ACT, A_FOLD, A_CALL, A_CARD0, A_BET0,  # noqa: E402
                       RANKS, RID, ref_action_to_id)
import lbr_vec                                         # noqa: E402

DEV = "cpu"
HIST_PATH = os.path.join(HERE, "coverage_histogram.json")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def bulk_ref_states(env):
  """Fast equivalent of [env.ref_state(i) for i in range(n)] (one .tolist() per field)."""
  hands = env.hands.tolist()
  rounds = env.rounds.tolist()
  rleader = env.rleader.tolist()
  n_rounds = env.n_rounds.tolist()
  cur = env.cur.tolist()
  cur_len = env.cur_len.tolist()
  leader = env.leader.tolist()
  to_act = env.to_act.tolist()
  wins = env.wins.tolist()
  n_ties = env.n_ties.tolist()
  pot = env.pot.tolist()
  bet_owner = env.bet_owner.tolist()
  bet_idx = env.bet_idx.tolist()
  pending = env.pending.tolist()
  done = env.done.tolist()
  payoff0 = env.payoff0.tolist()
  out = []
  for i in range(env.n):
    h = tuple(tuple(sorted(RANKS[r] for r in range(10) for _ in range(hands[i][s][r])))
              for s in range(4))
    rd = tuple((tuple(RANKS[c] for c in rounds[i][k]), rleader[i][k]) for k in range(n_rounds[i]))
    cu = tuple(RANKS[c] for c in cur[i][:cur_len[i]])
    p0 = payoff0[i] if done[i] else None
    out.append((h, rd, cu, leader[i], to_act[i], tuple(wins[i]), n_ties[i], pot[i],
                bet_owner[i], bet_idx[i], bool(pending[i]), p0))
  return out


def deals_from_ref(ref_states):
  d = torch.tensor([[[RID[c] for c in h] for h in s[0]] for s in ref_states], dtype=torch.int64)
  return d


def random_ref_deals(n, rng):
  deck = list(T.DECK.elements())
  out = []
  for _ in range(n):
    cards = rng.sample(deck, 12)
    out.append(T.initial_state(cards[0:3], cards[3:6], cards[6:9], cards[9:12]))
  return out


# --- the three action distributions (operate on the REFERENCE legal list) ---

def choose_uniform(rng, la, s):
  return rng.choice(la)


def choose_bet_heavy(rng, la, s):
  """raise whenever legal with p=0.7; facing a bet: call/fold 50/50 (10% of the
  time play a card as an implicit call when that is legal); otherwise a random card."""
  bets = [a for a in la if a[0] == 'bet']
  if bets and rng.random() < 0.7:
    return bets[0]
  pending = s[10]
  if pending:
    cards = [a for a in la if a[0] == 'card']
    if cards and rng.random() < 0.10:
      return rng.choice(cards)
    return ('call',) if rng.random() < 0.5 else ('fold',)
  cards = [a for a in la if a[0] == 'card']
  return rng.choice(cards)


def choose_fold_heavy(rng, la, s):
  """bet with p=0.3 when legal; facing a bet fold with p=0.8, else call; otherwise card."""
  bets = [a for a in la if a[0] == 'bet']
  pending = s[10]
  if pending:
    if rng.random() < 0.8:
      return ('fold',)
    return ('call',)
  if bets and rng.random() < 0.3:
    return bets[0]
  cards = [a for a in la if a[0] == 'card']
  return rng.choice(cards)


DISTS = {"uniform": choose_uniform, "bet_heavy": choose_bet_heavy, "fold_heavy": choose_fold_heavy}


def round_pattern(ref_terminal):
  """e.g. '0T' = team0 won r1, r2 tied; 'TTT' = all tied (draw)."""
  pat = ""
  for cards, lead in ref_terminal[1]:
    team, _ = T._round_result(cards, lead)
    pat += "T" if team == -1 else str(team)
  return pat


def lockstep(n, seed, chooser, label):
  """Play n games on both engines in lockstep; return coverage Counter."""
  rng = random.Random(seed)
  ref = random_ref_deals(n, rng)
  env = VecTruco(n, device=DEV)
  env.reset(deals=deals_from_ref(ref))
  states = bulk_ref_states(env)
  for i in range(n):
    assert states[i] == ref[i], f"[{label}] initial state mismatch game {i}"
  cov = Counter()
  last_action = [None] * n
  step = 0
  while not bool(env.done.all()):
    m = env.legal_mask()
    m_list = m.tolist()
    acts = torch.zeros(n, dtype=torch.int64)
    for i in range(n):
      if T.is_terminal(ref[i]):
        assert not any(m_list[i]), f"[{label}] game {i}: ref terminal but vec has legal actions"
        continue
      la = T.legal_actions(ref[i])
      ids = sorted(ref_action_to_id(a) for a in la)
      mine = sorted(j for j, v in enumerate(m_list[i]) if v)
      assert ids == mine, (f"[{label}] legal-set mismatch game {i} step {step}\n"
                           f"  state={ref[i]}\n  ref={ids}\n  vec={mine}")
      a = chooser(rng, la, ref[i])
      acts[i] = ref_action_to_id(a)
      last_action[i] = a
      ref[i] = T.next_state(ref[i], a)
    env.step(acts)
    states = bulk_ref_states(env)
    done = env.done.tolist()
    pot = env.pot.tolist()
    pay = env.payoff0.tolist()
    for i in range(n):
      assert states[i] == ref[i], (f"[{label}] state mismatch game {i} step {step} after {last_action[i]}\n"
                                   f"  vec={states[i]}\n  ref={ref[i]}")
      if T.is_terminal(ref[i]) and states[i][-1] is not None:
        assert done[i], f"[{label}] game {i}: ref terminal, vec not done"
        rp = T.payoff(ref[i])
        assert pay[i] == rp, f"[{label}] game {i}: payoff0 vec={pay[i]} ref={rp} (both are for team 0)"
        assert pot[i] == ref[i][7], f"[{label}] game {i}: pot vec={pot[i]} ref={ref[i][7]}"
        assert abs(rp) in (0, pot[i]), f"[{label}] game {i}: |payoff|={abs(rp)} not in {{0, pot={pot[i]}}}"
    step += 1
  # coverage (each game classified once, at its terminal)
  for i in range(n):
    s = ref[i]
    p0 = T.payoff(s)
    # fold: hand not over by rounds -> detect by comparing with _hand_over
    outcome = T._hand_over(s[5], s[6], len(s[1]), 3, T._first_winner(s[1]))
    if outcome is None:
      cov[f"fold@pot{s[7]}"] += 1
      assert abs(p0) == s[7], f"[{label}] fold payoff {p0} != pot {s[7]}"
    else:
      cov[f"showdown@pot{s[7]}"] += 1
      cov[f"pattern:{round_pattern(s)}"] += 1
      if outcome == 'draw':
        assert p0 == 0, f"[{label}] draw must pay 0, got {p0}"
        cov["draw"] += 1
  return cov


# ---------------------------------------------------------------------------
# a. + b.  lockstep equivalence and terminal coverage
# ---------------------------------------------------------------------------

_COV = {}


@pytest.mark.parametrize("dist", list(DISTS))
def test_a_lockstep_equivalence(dist):
  n = 3000
  seed = {"uniform": 101, "bet_heavy": 202, "fold_heavy": 303}[dist]
  cov = lockstep(n, seed, DISTS[dist], dist)
  _COV[dist] = cov
  assert sum(v for k, v in cov.items() if k.startswith(("fold@", "showdown@"))) == n, \
      f"[{dist}] every game must be classified exactly once"


def test_b_terminal_coverage():
  for dist in DISTS:
    if dist not in _COV:
      _COV[dist] = lockstep(3000, {"uniform": 101, "bet_heavy": 202, "fold_heavy": 303}[dist],
                            DISTS[dist], dist)
  total = Counter()
  for c in _COV.values():
    total.update(c)
  required = (["fold@pot1", "fold@pot3", "fold@pot6", "fold@pot9"]            # fold at every ladder step
              + [f"showdown@pot{p}" for p in (1, 3, 6, 9, 12)]
              + ["pattern:00", "pattern:11", "pattern:010", "pattern:101",    # plain wins
                 "pattern:0T", "pattern:1T",                                    # win then tie -> winner
                 "pattern:T0", "pattern:T1",                                    # tie then win -> winner
                 "pattern:01T", "pattern:10T",                                  # 1-1 then tie -> FIRST winner
                 "pattern:TT0", "pattern:TT1",                                  # two ties then win
                 "pattern:TTT", "draw"])                                        # all tied -> draw, pays 0
  missing = [k for k in required if total[k] == 0]
  hist = {"per_distribution": {d: dict(sorted(c.items())) for d, c in _COV.items()},
          "total": dict(sorted(total.items())), "required": required, "missing": missing}
  with open(HIST_PATH, "w") as f:
    json.dump(hist, f, indent=1)
  print("\nTERMINAL COVERAGE (3 distributions x 3000 games):")
  for k, v in sorted(total.items()):
    print(f"  {k:18s} {v:6d}")
  assert not missing, f"terminal categories never reached: {missing}"
  # the 1-1-then-tie rule: check the payoff sign follows the FIRST winner in the lockstep data
  # (already enforced by state equality; here we confirm the category was exercised on both sides)
  assert total["pattern:01T"] > 0 and total["pattern:10T"] > 0


# ---------------------------------------------------------------------------
# c. mirrored symmetry
# ---------------------------------------------------------------------------

def _det_policy(kind):
  """Deterministic, seat-order-invariant vectorized policies (same for both agents)."""
  P = lbr_vec.POLICIES
  return {"maxcard": P["maxcard"], "maniac": P["maniac"], "trucorunner": P["trucorunner"],
          "maxcard-fold": P["maxcard-fold"]}[kind]


def _play_det(deals, pol):
  env = VecTruco(deals.shape[0], device=DEV)
  env.reset(deals=deals)
  for _ in range(200):
    if bool(env.done.all()):
      break
    m = env.legal_mask()
    pr = pol.probs(env, m)
    a = pr.argmax(1)
    env.step(a)
  assert bool(env.done.all())
  return env


@pytest.mark.parametrize("kind", ["maxcard", "maniac", "trucorunner", "maxcard-fold"])
def test_c_mirror_deterministic_policy(kind):
  """Both agents play the same deterministic, order-invariant policy. Swapping the
  teams' hands (d[:, [1,0,3,2]]) must negate payoff0 exactly. (Seat 0 always leads,
  so this is only an exact symmetry for policies that do not depend on play order
  within a round; maxcard/maniac/trucorunner/maxcard-fold qualify.)"""
  gen = torch.Generator().manual_seed(7)
  env = VecTruco(4096, device=DEV)
  d = env.random_deals(gen)
  e1 = _play_det(d, _det_policy(kind))
  e2 = _play_det(d[:, [1, 0, 3, 2]], _det_policy(kind))
  bad = torch.nonzero(e1.payoff0 != -e2.payoff0).flatten()
  assert len(bad) == 0, (f"[{kind}] payoff0 not negated under team swap for {len(bad)} deals; "
                         f"first: deal={d[bad[0]].tolist()} p={int(e1.payoff0[bad[0]])} "
                         f"p_swapped={int(e2.payoff0[bad[0]])}")
  assert (e1.pot == e2.pot).all(), f"[{kind}] pot differs under team swap"


ROT = [3, 0, 1, 2]        # deals[:, ROT]: hand h_s moves to seat (s+1) % 4 -> teams swap, circular order kept


def _relabel_state(st):
  """Apply the seat rotation s -> s+1 (mod 4) to a reference-state tuple: what the
  mirror game must look like at the same step. Rotation is the only seat relabeling
  that swaps teams AND preserves the circular play order (s^1 does not)."""
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot, bet_owner, bet_idx, pending, p0) = st
  h2 = tuple(hands[ROT[s]] for s in range(4))
  r2 = tuple((cards, (lead + 1) % 4) for cards, lead in rounds)
  return (h2, r2, cur, (leader + 1) % 4, 1 - to_act, (wins[1], wins[0]), n_ties, pot,
          -1 if bet_owner == -1 else 1 - bet_owner, bet_idx, pending, None if p0 is None else -p0)


def test_c_mirror_seat_rotation_verbatim_script():
  """TRUE mirror: rotate every seat s -> s+1 (teams swap, the mão moves to seat 1 so the
  same hand still leads, circular order preserved). Random play recorded on d and
  replayed VERBATIM on the relabeled game must (i) be legal at every step, (ii) give
  the relabeled state at every step, (iii) end with the same pot and payoff0 negated.
  This is the symmetry the engine must have; see the next test for why the plain
  hand swap d[:, [1,0,3,2]] used by the evaluators is NOT a symmetry (the mão
  changes team and the partner order within a round changes)."""
  rng = random.Random(55)
  n = 2000
  ref = random_ref_deals(n, rng)
  d = deals_from_ref(ref)
  env = VecTruco(n, device=DEV)
  env.reset(deals=d)
  env2 = VecTruco(n, device=DEV)
  env2.reset(deals=d[:, ROT])
  env2.leader[:] = 1
  env2.to_act[:] = 1
  step = 0
  n_actions = 0
  while not bool(env.done.all()):
    assert torch.equal(env.done, env2.done), f"done flags differ at step {step}"
    m = env.legal_mask()
    m2 = env2.legal_mask()
    assert torch.equal(m, m2), f"mirror game has a different legal set at step {step}"
    acts = (torch.rand(n, N_ACT, generator=torch.Generator().manual_seed(step + 1000)) * m).argmax(1)
    n_actions += int((~env.done).sum())
    env.step(acts)
    env2.step(acts)
    s1 = bulk_ref_states(env)
    s2 = bulk_ref_states(env2)
    for i in range(n):
      exp = _relabel_state(s1[i])
      assert s2[i] == exp, (f"mirror state differs at step {step} game {i}\n  deal={d[i].tolist()}\n"
                            f"  original={s1[i]}\n  mirror  ={s2[i]}\n  expected={exp}")
    step += 1
  assert bool(env2.done.all())
  assert torch.equal(env2.payoff0, -env.payoff0), "mirror payoff0 not exactly negated"
  assert torch.equal(env2.pot, env.pot), "mirror pot differs"
  assert torch.equal(env2.wins, env.wins[:, [1, 0]]) and torch.equal(env2.n_ties, env.n_ties)
  assert torch.equal(env2.first_winner, torch.where(env.first_winner == -1, env.first_winner, 1 - env.first_winner))
  print(f"\nseat-rotation mirror: {n} games, {n_actions} decisions, all states mirrored")


def test_c_hand_swap_alone_is_not_a_symmetry():
  """Documents (so nobody relies on it) that the evaluators' hand swap d[:, [1,0,3,2]]
  changes the game: seat 0 still leads and is still team 0, so the swap gives the mão
  to the other hands. An order-DEPENDENT deterministic policy (play the lowest card that
  beats the table, else the lowest card; never bet) therefore does NOT get an exactly
  negated payoff on every deal. The mirrored-evaluation protocol is still sound as a
  variance-reduction device (each policy plays every hand-pair from both positions),
  but it is not a per-deal identity."""
  class BeatCheap:
    def probs(self, env, mask):
      out = torch.zeros(env.n, N_ACT)
      cards = mask[:, A_CARD0:A_CARD0 + 10]
      # highest rank currently on the table in this round (-1 if none)
      table = torch.where(torch.arange(4)[None, :] < env.cur_len[:, None], env.cur, torch.full_like(env.cur, -1)).max(1).values
      ranks = torch.arange(10)[None, :]
      beats = cards & (ranks > table[:, None])
      pick = torch.where(beats.any(1), (beats.float() * (10 - ranks)).argmax(1),          # lowest that beats
                         (cards.float() * (10 - ranks)).argmax(1))                         # else lowest
      out[env.arn, A_CARD0 + pick] = 1.0
      pend = env.pending
      out[pend] = 0.0
      out[pend, A_CALL] = 1.0
      out[~cards.any(1) & ~pend] = 0.0
      return out
  gen = torch.Generator().manual_seed(9)
  d = VecTruco(4096, device=DEV).random_deals(gen)
  e1 = _play_det(d, BeatCheap())
  e2 = _play_det(d[:, [1, 0, 3, 2]], BeatCheap())
  frac = float((e1.payoff0 != -e2.payoff0).float().mean())
  print(f"\nhand swap without moving the mão: payoff0 NOT negated on {frac:.1%} of 4096 deals (order-dependent policy)")
  assert frac > 0, "unexpected: hand swap alone behaved as an exact symmetry for an order-dependent policy"
  # ... while the exact mirror (rotate seats) is an identity for the same policy
  e3 = VecTruco(4096, device=DEV)
  e3.reset(deals=d[:, ROT])
  e3.leader[:] = 1
  e3.to_act[:] = 1
  pol = BeatCheap()
  for _ in range(200):
    if bool(e3.done.all()):
      break
    e3.step(pol.probs(e3, e3.legal_mask()).argmax(1))
  assert torch.equal(e3.payoff0, -e1.payoff0), "seat-rotated mirror must negate payoff0 for any policy"


# ---------------------------------------------------------------------------
# random mid-game states (shared by d, e, f)
# ---------------------------------------------------------------------------

def random_mid_states(n=4096, seed=11, snapshots=(0, 1, 2, 4, 6, 8, 11, 14)):
  """Play uniform-random legal actions; return a list of live-only envs gathered at
  several depths (mix of pending/no-pending, all rounds)."""
  gen = torch.Generator().manual_seed(seed)
  env = VecTruco(n, device=DEV)
  env.reset(gen=gen)
  out = []
  t = 0
  for s in range(max(snapshots) + 1):
    if s in snapshots:
      live = torch.nonzero(~env.done).flatten()
      if len(live):
        out.append(env.gather(live))
    m = env.legal_mask()
    noise = torch.rand(n, N_ACT, generator=gen) * m
    env.step(noise.argmax(1))
  return out


@pytest.fixture(scope="module")
def mid_states():
  return random_mid_states()


# ---------------------------------------------------------------------------
# d. observation sanity
# ---------------------------------------------------------------------------

def info_key(env, i):
  """Everything the acting agent is entitled to know, as a hashable key."""
  me = int(env.to_act[i])
  own = (tuple(env.hands[i, me].tolist()), tuple(env.hands[i, (me + 2) % 4].tolist()))
  nr = int(env.n_rounds[i])
  rounds = tuple((tuple(env.rounds[i, k].tolist()), int(env.rleader[i, k])) for k in range(nr))
  cur = tuple(env.cur[i, :int(env.cur_len[i])].tolist())
  owner = int(env.bet_owner[i])
  rel_owner = -1 if owner == -1 else int(owner == me)
  return (own, rounds, cur, int(env.leader[i]), me, tuple(env.wins[i].tolist()), int(env.n_ties[i]),
          int(env.first_winner[i]), int(env.pot[i]), int(env.bet_idx[i]), rel_owner,
          bool(env.pending[i]), tuple(env.bet_at[i].tolist()), tuple(env.call_explicit[i].tolist()))


def test_d_observe_deterministic(mid_states):
  for e in mid_states:
    o1, o2 = e.observe(), e.observe()
    assert o1.shape == (e.n, VecTruco.OBS_DIM), f"obs shape {tuple(o1.shape)} != (n, {VecTruco.OBS_DIM})"
    assert VecTruco.OBS_DIM == 244
    assert torch.equal(o1, o2), "observe() is not a deterministic function of the state"
    assert torch.isfinite(o1).all(), "observe() produced non-finite values"


def test_d_observe_depends_on_role(mid_states):
  """Same public state, other agent to act -> observation must differ (own hands / role bits)."""
  for e in mid_states:
    o1 = e.observe()
    f = e.gather(torch.arange(e.n))
    f.to_act = 1 - f.to_act
    o2 = f.observe()
    same = (o1 == o2).all(1)
    assert not same.any(), f"{int(same.sum())} states give identical observations to both agents"


def test_d_observe_reconstructs_state(mid_states):
  """Decode fields back from the 244-dim obs and compare with the engine tensors."""
  for e in mid_states:
    o = e.observe()
    n, ar = e.n, e.arn
    me = e.to_act
    # own hands (20)
    own = torch.cat([e.hands[ar, me], e.hands[ar, (me + 2) % 4]], 1)
    assert torch.equal(o[:, :20].long(), own), "own hand counts not recoverable from obs[:20]"
    # cards on table by (round, seat) -> rank (120)
    cards = o[:, 20:140].view(n, 3, 4, 10)
    expected = torch.zeros(n, 3, 4, 10)
    for i in range(n):
      for k in range(int(e.n_rounds[i])):
        for p in range(4):
          seat = (int(e.rleader[i, k]) + p) % 4
          expected[i, k, seat, int(e.rounds[i, k, p])] = 1
      k = int(e.n_rounds[i])
      for p in range(int(e.cur_len[i])):
        seat = (int(e.leader[i]) + p) % 4
        expected[i, k, seat, int(e.cur[i, p])] = 1
    assert torch.equal(cards, expected), "cards-by-round/seat block does not match rounds/cur tensors"
    assert (cards.sum(3) <= 1).all(), "more than one rank for a (round, seat) cell"
    # played-cards consistency with played_counts()
    assert torch.equal(cards.sum(1).long(), e.played_counts()), "obs cards block != played_counts()"
    base = 140 + 12 + 4 + 5 + 4 + 2 + 2 + 3
    pot = (o[:, base] * 12).round().long()
    assert torch.equal(pot, e.pot), "pot not recoverable from obs"
    bidx = o[:, base + 1:base + 6].argmax(1) - 1
    assert torch.equal(bidx, e.bet_idx), "bet level not recoverable from obs"
    pend = o[:, base + 6 + 3].bool()
    assert torch.equal(pend, e.pending), "pending flag not recoverable from obs"
    role = o[:, -2:].argmax(1)
    assert torch.equal(role, e.to_act), "role bits do not match to_act"
    wins = (o[:, 140 + 12 + 4 + 5 + 4:140 + 12 + 4 + 5 + 4 + 2] * 2).round().long()
    assert torch.equal(wins, e.wins), "wins not recoverable from obs"


def test_d_observe_lossless_and_leak_free(mid_states):
  """obs equal  <=>  acting agent's information set equal (over ~15k random states),
  and changing ONLY the opponents' hidden hands leaves obs unchanged."""
  keys, obs = [], []
  for e in mid_states:
    o = e.observe()
    obs.append(o)
    keys += [info_key(e, i) for i in range(e.n)]
  obs = torch.cat(obs, 0)
  by_obs = {}
  for i in range(obs.shape[0]):
    by_obs.setdefault(obs[i].numpy().tobytes(), set()).add(keys[i])
  clash = [v for v in by_obs.values() if len(v) > 1]
  assert not clash, f"obs is LOSSY: {len(clash)} observations map to >1 infoset; e.g. {list(clash[0])[:2]}"
  by_key = {}
  for i in range(obs.shape[0]):
    by_key.setdefault(keys[i], set()).add(obs[i].numpy().tobytes())
  multi = [k for k, v in by_key.items() if len(v) > 1]
  assert not multi, f"obs is NOT a function of the infoset: {len(multi)} infosets give >1 obs"
  # leak probe: shuffle the opponents' remaining cards between their two seats / replace them
  for e in mid_states:
    o1 = e.observe()
    f = e.gather(torch.arange(e.n))
    opp = (f.to_act + 1) % 2
    a, b = f.hands[f.arn, opp].clone(), f.hands[f.arn, opp + 2].clone()
    f.hands[f.arn, opp] = b
    f.hands[f.arn, opp + 2] = a
    f.hands[f.arn, opp] += 5          # nonsense counts: must still be invisible
    o2 = f.observe()
    assert torch.equal(o1, o2), "observe() leaks the opponents' hidden hands"


# ---------------------------------------------------------------------------
# e. legal_mask()
# ---------------------------------------------------------------------------

def expected_mask(e):
  """The rule, restated from truco_2v2.legal_actions:
    fold/call         legal  iff a bet is pending;
    card r            legal  iff the seat whose card turn it is belongs to the acting
                             agent's team AND that seat still holds rank r
                             (pending or not: a card while a bet is pending = implicit call;
                             when the card turn is the OTHER team's, no card is legal);
    bet (next level)  legal  iff bet_idx+1 < 4 and (no bet yet or the last bet is not mine);
    done env          nothing legal."""
  n = e.n
  m = torch.zeros(n, N_ACT, dtype=torch.bool)
  for i in range(n):
    if e.done[i]:
      continue
    pend = bool(e.pending[i])
    m[i, A_FOLD] = pend
    m[i, A_CALL] = pend
    seat = (int(e.leader[i]) + int(e.cur_len[i])) % 4
    if seat % 2 == int(e.to_act[i]):
      for r in range(10):
        if e.hands[i, seat, r] > 0:
          m[i, A_CARD0 + r] = True
    nxt = int(e.bet_idx[i]) + 1
    if nxt < 4 and (int(e.bet_owner[i]) == -1 or int(e.bet_owner[i]) != int(e.to_act[i])):
      m[i, A_BET0 + nxt] = True
  return m


def test_e_legal_mask_rule(mid_states):
  seen_pend_card, seen_pend_nocard, seen_bet_blocked = 0, 0, 0
  for e in mid_states:
    m = e.legal_mask()
    exp = expected_mask(e)
    bad = torch.nonzero((m != exp).any(1)).flatten()
    assert len(bad) == 0, f"legal_mask differs from the rule on {len(bad)} states; first: {e.ref_state(int(bad[0]))}"
    assert (m.any(1) == ~e.done).all(), "live env with no legal action or done env with one"
    assert torch.equal(m[:, A_FOLD], e.pending) and torch.equal(m[:, A_CALL], e.pending), \
        "fold/call must be legal iff pending"
    cards = m[:, A_CARD0:A_BET0]
    seen_pend_card += int((e.pending & cards.any(1)).sum())
    seen_pend_nocard += int((e.pending & ~cards.any(1)).sum())
    seen_bet_blocked += int((~e.pending & (e.bet_owner == e.to_act) & ~m[:, A_BET0:].any(1)).sum())
    # at most one bet level legal, and it is exactly bet_idx+1
    assert (m[:, A_BET0:].sum(1) <= 1).all()
  # make sure the interesting branches were actually exercised
  assert seen_pend_card > 0, "no state with pending bet AND own card turn (implicit call) was tested"
  assert seen_pend_nocard > 0, "no state with pending bet and opponents' card turn was tested"
  assert seen_bet_blocked > 0, "no state where re-raising own bet is blocked was tested"
  # done envs: play a batch to the end
  gen = torch.Generator().manual_seed(3)
  env = VecTruco(2048, device=DEV)
  env.reset(gen=gen)
  for _ in range(200):
    m = env.legal_mask()
    if bool(env.done.all()):
      break
    env.step((torch.rand(env.n, N_ACT, generator=gen) * m).argmax(1))
  assert bool(env.done.all())
  assert not env.legal_mask().any(), "done envs must have no legal action"


def test_e_legal_mask_matches_reference(mid_states):
  for e in mid_states:
    m = e.legal_mask().tolist()
    st = bulk_ref_states(e)
    for i in range(e.n):
      ids = sorted(ref_action_to_id(a) for a in T.legal_actions(st[i]))
      mine = sorted(j for j, v in enumerate(m[i]) if v)
      assert ids == mine, f"legal set differs from truco_2v2 at state {st[i]}: ref={ids} vec={mine}"


# ---------------------------------------------------------------------------
# f. policies
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(lbr_vec.POLICIES))
def test_f_policy_probs_valid(name, mid_states):
  pol = lbr_vec.POLICIES[name]
  checked = 0
  for e in mid_states:
    m = e.legal_mask()
    pr = pol.probs(e, m)
    assert pr.shape == (e.n, N_ACT)
    assert (pr >= 0).all(), f"[{name}] negative probability"
    s = pr.sum(1)
    assert torch.allclose(s, torch.ones_like(s), atol=1e-5), f"[{name}] probs do not sum to 1 (min {float(s.min())}, max {float(s.max())})"
    leak = pr * (~m).float()
    bad = torch.nonzero(leak.sum(1) > 0).flatten()
    assert len(bad) == 0, f"[{name}] mass on ILLEGAL actions in {len(bad)} states; e.g. {e.ref_state(int(bad[0]))} probs={pr[bad[0]].tolist()}"
    checked += e.n
  assert checked >= 4096, f"only {checked} states checked"


# ---------------------------------------------------------------------------
# g. GPU == CPU
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_g_gpu_matches_cpu():
  n = 4096
  gen = torch.Generator().manual_seed(21)
  ec = VecTruco(n, device="cpu")
  eg = VecTruco(n, device="cuda")
  d = ec.random_deals(gen)
  ec.reset(deals=d)
  eg.reset(deals=d.cuda())
  step = 0
  while not bool(ec.done.all()):
    mc = ec.legal_mask()
    mg = eg.legal_mask().cpu()
    assert torch.equal(mc, mg), f"legal_mask differs CPU vs GPU at step {step}"
    a = (torch.rand(n, N_ACT, generator=gen) * mc).argmax(1)
    ec.step(a)
    eg.step(a.cuda())
    for f in VecTruco.FIELDS:
      assert torch.equal(getattr(ec, f), getattr(eg, f).cpu()), f"field {f} differs CPU vs GPU at step {step}"
    oc, og = ec.observe(), eg.observe().cpu()
    assert torch.equal(oc, og), f"observe() differs CPU vs GPU at step {step}"
    step += 1
