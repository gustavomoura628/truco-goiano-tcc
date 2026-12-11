#!/usr/bin/env python3
"""Vectorized (batched, torch) 2v2 Truco — same rules as truco_2v2.py, N games
at once, CPU or GPU. Validated by lockstep play against the reference engine
(--validate): after EVERY step the full state and the legal set must match.

Action space (fixed, 16): 0 fold, 1 call, 2..11 card rank r=a-2 (J..Z), 12..15
bet level a-12 (3/6/9/12).
"""
import argparse
import time

import torch

RANKS = ['J', 'Q', 'K', 'A', '2', '3', 'D', 'S', 'H', 'Z']      # id 0..9
RID = {c: i for i, c in enumerate(RANKS)}
DECK_COUNTS = [4, 4, 4, 3, 4, 4, 1, 1, 1, 1]
LADDER = [3, 6, 9, 12]
N_ACT = 16
A_FOLD, A_CALL, A_CARD0, A_BET0 = 0, 1, 2, 12


class VecTruco:
  def __init__(self, n, n_cards=3, n_levels=4, device="cpu", deck_counts=None):
    self.n, self.nc, self.nl, self.dev = n, n_cards, n_levels, torch.device(device)
    self.deck_counts = torch.tensor(deck_counts or DECK_COUNTS, dtype=torch.int64,
                                    device=self.dev)
    self.ladder = torch.tensor(LADDER, dtype=torch.int64, device=self.dev)
    self.ar4 = torch.arange(4, device=self.dev)
    self.arn = torch.arange(n, device=self.dev)
    self.reset()

  # ---- state --------------------------------------------------------------
  def reset(self, deals=None, gen=None):
    """deals: (N,4,nc) rank ids, or None -> random deals from the deck."""
    n, dev = self.n, self.dev
    if deals is None:
      deals = self.random_deals(gen)
    self.hands = torch.zeros(n, 4, 10, dtype=torch.int64, device=dev)
    self.hands.scatter_add_(2, deals, torch.ones_like(deals))
    self.rounds = torch.full((n, self.nc, 4), -1, dtype=torch.int64, device=dev)
    self.rleader = torch.full((n, self.nc), -1, dtype=torch.int64, device=dev)
    self.n_rounds = torch.zeros(n, dtype=torch.int64, device=dev)
    self.cur = torch.full((n, 4), -1, dtype=torch.int64, device=dev)
    self.cur_len = torch.zeros(n, dtype=torch.int64, device=dev)
    self.leader = torch.zeros(n, dtype=torch.int64, device=dev)
    self.to_act = torch.zeros(n, dtype=torch.int64, device=dev)
    self.wins = torch.zeros(n, 2, dtype=torch.int64, device=dev)
    self.n_ties = torch.zeros(n, dtype=torch.int64, device=dev)
    self.first_winner = torch.full((n,), -1, dtype=torch.int64, device=dev)
    self.pot = torch.ones(n, dtype=torch.int64, device=dev)
    self.bet_owner = torch.full((n,), -1, dtype=torch.int64, device=dev)
    self.bet_idx = torch.full((n,), -1, dtype=torch.int64, device=dev)
    self.pending = torch.zeros(n, dtype=torch.bool, device=dev)
    self.done = torch.zeros(n, dtype=torch.bool, device=dev)
    self.payoff0 = torch.zeros(n, dtype=torch.int64, device=dev)
    self.bet_at = torch.full((n, 4), -1, dtype=torch.int64, device=dev)  # cards on table at bet k
    self.call_explicit = torch.zeros(n, 4, dtype=torch.bool, device=dev)  # level k accepted by saying 'call'

  def random_deals(self, gen=None):
    """Uniform deals of 4*nc cards from the 27-card deck (rank ids)."""
    deck = torch.repeat_interleave(torch.arange(10, device=self.dev), self.deck_counts)
    k = 4 * self.nc
    r = torch.rand(self.n, len(deck), generator=gen, device=self.dev)
    idx = r.argsort(dim=1)[:, :k]
    return deck[idx].view(self.n, 4, self.nc)

  @classmethod
  def empty(cls, n, device="cpu", n_cards=3, n_levels=4):
    obj = cls.__new__(cls)
    obj.n, obj.nc, obj.nl, obj.dev = n, n_cards, n_levels, torch.device(device)
    obj.deck_counts = torch.tensor(DECK_COUNTS, dtype=torch.int64, device=obj.dev)
    obj.ladder = torch.tensor(LADDER, dtype=torch.int64, device=obj.dev)
    obj.ar4 = torch.arange(4, device=obj.dev)
    obj.arn = torch.arange(n, device=obj.dev)
    return obj

  FIELDS = ("hands", "rounds", "rleader", "n_rounds", "cur", "cur_len", "leader",
            "to_act", "wins", "n_ties", "first_winner", "pot", "bet_owner",
            "bet_idx", "pending", "done", "payoff0", "bet_at", "call_explicit")

  def gather(self, idx):
    """New env whose rows are self's rows at idx (copies)."""
    e = VecTruco.empty(len(idx), device=self.dev, n_cards=self.nc, n_levels=self.nl)
    for f in self.FIELDS:
      setattr(e, f, getattr(self, f)[idx].clone())
    return e

  def played_counts(self):
    """(N,4,10) cards played so far per seat (completed rounds + current)."""
    n, dev = self.n, self.dev
    out = torch.zeros(n, 4, 10, dtype=torch.int64, device=dev)
    for k in range(self.nc):
      valid = self.n_rounds > k
      if not valid.any():
        break
      seats = (self.rleader[:, k][:, None] + self.ar4[None, :]) % 4        # (N,4)
      cards = self.rounds[:, k]                                            # (N,4)
      flat = (seats * 10 + torch.clamp(cards, min=0)).view(n, 4)
      add = valid[:, None].long().expand(n, 4)
      out.view(n, 40).scatter_add_(1, flat, add)
    for i in range(4):
      valid = self.cur_len > i
      if not valid.any():
        break
      seat = (self.leader + i) % 4
      card = torch.clamp(self.cur[:, i], min=0)
      out.view(n, 40).scatter_add_(1, (seat * 10 + card)[:, None], valid[:, None].long())
    return out

  # ---- helpers ------------------------------------------------------------
  def card_seat(self):
    return (self.leader + self.cur_len) % 4

  def legal_mask(self):
    n, dev = self.n, self.dev
    m = torch.zeros(n, N_ACT, dtype=torch.bool, device=dev)
    m[:, A_FOLD] = self.pending
    m[:, A_CALL] = self.pending
    seat = self.card_seat()
    my_turn = (seat % 2) == self.to_act
    have = self.hands[self.arn, seat] > 0                      # (N,10)
    m[:, A_CARD0:A_CARD0 + 10] = have & my_turn[:, None]
    nxt = self.bet_idx + 1
    can_bet = (nxt < self.nl) & ((self.bet_owner == -1) | (self.bet_owner != self.to_act))
    lvl = torch.clamp(nxt, max=3)
    m[self.arn, A_BET0 + lvl] |= can_bet
    m[self.done] = False
    return m

  # ---- step ---------------------------------------------------------------
  def step(self, a):
    """a: (N,) action ids; done envs are ignored."""
    live = ~self.done
    is_fold = live & (a == A_FOLD)
    is_call = live & (a == A_CALL)
    is_card = live & (a >= A_CARD0) & (a < A_BET0)
    is_bet = live & (a >= A_BET0)

    # fold: opponent of to_act wins current pot
    self.payoff0 = torch.where(is_fold, torch.where(self.to_act == 1, self.pot, -self.pot),
                               self.payoff0)
    self.done |= is_fold
    self.pending = self.pending & ~is_fold

    # call
    if is_call.any():
      ci = self.arn[is_call]
      self.call_explicit[ci, torch.clamp(self.bet_idx[ci], min=0)] = True
    self.pot = torch.where(is_call, self.ladder[torch.clamp(self.bet_idx, min=0)], self.pot)
    self.pending = self.pending & ~is_call
    self.to_act = torch.where(is_call, self.card_seat() % 2, self.to_act)

    # bet
    lvl = torch.clamp(a - A_BET0, min=0, max=3)
    self.bet_owner = torch.where(is_bet, self.to_act, self.bet_owner)
    self.bet_idx = torch.where(is_bet, lvl, self.bet_idx)
    if is_bet.any():
      bi = self.arn[is_bet]
      self.bet_at[bi, lvl[bi]] = 4 * self.n_rounds[bi] + self.cur_len[bi]
    self.pending = self.pending | is_bet
    self.to_act = torch.where(is_bet, 1 - self.to_act, self.to_act)

    # card
    if is_card.any():
      idx = self.arn[is_card]
      r = (a[idx] - A_CARD0)
      pend = self.pending[idx]
      self.pot[idx] = torch.where(pend, self.ladder[torch.clamp(self.bet_idx[idx], min=0)],
                                  self.pot[idx])
      self.pending[idx] = False
      seat = (self.leader[idx] + self.cur_len[idx]) % 4
      self.hands[idx, seat, r] -= 1
      self.cur[idx, self.cur_len[idx]] = r
      self.cur_len[idx] += 1
      complete = self.cur_len[idx] == 4
      # not complete: next seat's team acts
      self.to_act[idx] = ((self.leader[idx] + self.cur_len[idx]) % 4) % 2
      if complete.any():
        j = idx[complete]
        cur = self.cur[j]                                        # (M,4)
        best = cur.max(dim=1).values
        holders = cur == best[:, None]
        pos_team = ((self.leader[j][:, None] + self.ar4[None, :]) % 4) % 2
        t0 = (holders & (pos_team == 0)).any(1)
        t1 = (holders & (pos_team == 1)).any(1)
        tie = t0 & t1
        first_pos = holders.int().argmax(dim=1)
        new_leader = (self.leader[j] + first_pos) % 4
        win_team = new_leader % 2
        # record round
        nr = self.n_rounds[j]
        self.rounds[j, nr] = cur
        self.rleader[j, nr] = self.leader[j]
        self.n_rounds[j] = nr + 1
        self.cur[j] = -1
        self.cur_len[j] = 0
        # wins / ties / first winner
        self.n_ties[j] += tie.long()
        w = self.wins[j]
        w[torch.arange(len(j), device=self.dev), win_team] += (~tie).long()
        self.wins[j] = w
        fw = self.first_winner[j]
        self.first_winner[j] = torch.where((fw == -1) & ~tie, win_team, fw)
        self.leader[j] = torch.where(tie, self.leader[j], new_leader)
        self.to_act[j] = self.leader[j] % 2
        # outcome
        w0, w1 = self.wins[j, 0], self.wins[j, 1]
        nt, nrd, fwn = self.n_ties[j], self.n_rounds[j], self.first_winner[j]
        res = torch.full((len(j),), -1, dtype=torch.int64, device=self.dev)
        res = torch.where(w0 >= 2, torch.zeros_like(res), res)
        res = torch.where((w1 >= 2) & (res == -1), torch.ones_like(res), res)
        ct = (nt > 0) & ((w0 == 1) | (w1 == 1)) & (res == -1)
        both = ct & (w0 == 1) & (w1 == 1)
        res = torch.where(both, fwn, res)
        res = torch.where(ct & ~both & (w0 == 1), torch.zeros_like(res), res)
        res = torch.where(ct & ~both & (w1 == 1) & (w0 != 1), torch.ones_like(res), res)
        full = (nrd == self.nc) & (res == -1)
        res = torch.where(full & (w0 > w1), torch.zeros_like(res), res)
        res = torch.where(full & (w1 > w0), torch.ones_like(res), res)
        draw = full & (w0 == w1)
        over = (res != -1) | draw
        pay = torch.where(res == 0, self.pot[j], torch.where(res == 1, -self.pot[j],
                                                            torch.zeros_like(res)))
        self.payoff0[j] = torch.where(over, pay, self.payoff0[j])
        self.done[j] |= over
    return self.done

  # ---- observation (reconstructs the full public action sequence) -------------
  OBS_DIM = 20 + 120 + 12 + 4 + 5 + 4 + 2 + 2 + 3 + 1 + 5 + 3 + 1 + 4 * 14 + 4 + 2

  def observe(self):
    """(N, OBS_DIM) float32 from the acting agent's view:
      own hands            20  rank counts, my two seats
      cards by round/seat 120  (round r, seat s) -> rank one-hot (completed + current round)
      round leaders        12  one-hot seat per round (fixes play order within a round)
      leader / cur_len / seat-to-play  4+5+4
      wins 2, ties+rounds 2, first_winner 3, pot 1, bet level 5, bet owner (rel) 3, pending 1
      bet timing           56  per ladder level: cards on the table when bet (one-hot 0..12 / never)
      explicit call         4  per ladder level: accepted by saying 'call'
      role                  2
    """
    n, dev = self.n, self.dev
    me = self.to_act
    ar = self.arn
    own = torch.cat([self.hands[ar, me], self.hands[ar, (me + 2) % 4]], 1).float()   # 20
    # cards by (round, seat, rank): completed rounds + current round
    cards = torch.zeros(n, 3, 4, 10, device=dev)
    for k in range(self.nc):
      valid = self.n_rounds > k
      seats = (self.rleader[:, k][:, None] + self.ar4[None, :]) % 4              # (N,4)
      ranks = torch.clamp(self.rounds[:, k], min=0)                                # (N,4)
      cards[ar[:, None], k, seats, ranks] = valid[:, None].float().expand(n, 4)
    for i in range(4):
      valid = self.cur_len > i
      seat = (self.leader + i) % 4
      rank = torch.clamp(self.cur[:, i], min=0)
      cur_round = torch.clamp(self.n_rounds, max=2)
      cards[ar, cur_round, seat, rank] = torch.maximum(cards[ar, cur_round, seat, rank], valid.float())
    cards = cards.view(n, 120)                                                      # 120
    oh = lambda x, k: torch.nn.functional.one_hot(x.clamp(min=0, max=k - 1), k).float()
    rlead = torch.cat([oh(torch.where(self.n_rounds > k, self.rleader[:, k],
                                      torch.where(self.n_rounds == k, self.leader, torch.zeros_like(self.leader))), 4)
                       * ((self.n_rounds >= k).float()[:, None]) for k in range(3)], 1)   # 12
    leader = oh(self.leader, 4)                                                     # 4
    curlen = oh(self.cur_len, 5)                                                    # 5
    seat = oh(self.card_seat(), 4)                                                  # 4
    wins = self.wins.float() / 2                                                    # 2
    misc = torch.stack([self.n_ties.float() / 3, self.n_rounds.float() / 3], 1)     # 2
    fw = oh(self.first_winner + 1, 3)                                               # 3
    pot = (self.pot.float() / 12)[:, None]                                          # 1
    bidx = oh(self.bet_idx + 1, 5)                                                  # 5
    rel_owner = torch.where(self.bet_owner == -1, torch.zeros_like(me),
                            torch.where(self.bet_owner == me, torch.ones_like(me),
                                        torch.full_like(me, 2)))
    owner = oh(rel_owner, 3)                                                        # 3
    pend = self.pending.float()[:, None]                                            # 1
    bt = oh(self.bet_at + 1, 14).view(n, 4 * 14)                                    # 56
    cex = self.call_explicit.float()                                                # 4
    role = oh(me, 2)                                                                # 2
    return torch.cat([own, cards, rlead, leader, curlen, seat, wins, misc, fw, pot, bidx,
                      owner, pend, bt, cex, role], 1)

  # ---- conversion to the reference state (validation) ----------------------
  def ref_state(self, i):
    h = tuple(tuple(sorted(RANKS[r] for r in range(10)
                           for _ in range(int(self.hands[i, s, r]))))
              for s in range(4))
    rounds = tuple((tuple(RANKS[int(c)] for c in self.rounds[i, k]), int(self.rleader[i, k]))
                   for k in range(int(self.n_rounds[i])))
    cur = tuple(RANKS[int(c)] for c in self.cur[i, :int(self.cur_len[i])])
    p0 = int(self.payoff0[i]) if bool(self.done[i]) else None
    return (h, rounds, cur, int(self.leader[i]), int(self.to_act[i]),
            (int(self.wins[i, 0]), int(self.wins[i, 1])), int(self.n_ties[i]),
            int(self.pot[i]), int(self.bet_owner[i]), int(self.bet_idx[i]),
            bool(self.pending[i]), p0)


def ref_action_to_id(a):
  if a[0] == 'fold':
    return A_FOLD
  if a[0] == 'call':
    return A_CALL
  if a[0] == 'card':
    return A_CARD0 + RID[a[1]]
  return A_BET0 + a[1]


def validate(n_games=20000, batch=2000, seed=0, device="cpu"):
  import random
  import truco_2v2 as t
  rng = random.Random(seed)
  gen = torch.Generator(device=device).manual_seed(seed)
  checked = 0
  t0 = time.time()
  for b in range(n_games // batch):
    env = VecTruco(batch, device=device)
    env.reset(gen=gen)
    ref = [t.initial_state(*env.ref_state(i)[0]) for i in range(batch)]
    # sorted-hand equality of the initial states
    for i in range(batch):
      assert env.ref_state(i) == ref[i], ("initial mismatch", i)
    while not bool(env.done.all()):
      m = env.legal_mask()
      acts = torch.zeros(batch, dtype=torch.int64, device=device)
      for i in range(batch):
        if t.is_terminal(ref[i]):
          continue
        la = t.legal_actions(ref[i])
        ids = sorted(ref_action_to_id(a) for a in la)
        mine = sorted(int(x) for x in torch.nonzero(m[i]).flatten())
        assert ids == mine, ("legal mismatch", i, ref[i], ids, mine)
        a = rng.choice(la)
        acts[i] = ref_action_to_id(a)
        ref[i] = t.next_state(ref[i], a)
        checked += 1
      env.step(acts)
      for i in range(batch):
        assert env.ref_state(i) == ref[i], ("state mismatch", i, env.ref_state(i), ref[i])
    print(f"batch {b+1}: {batch} games OK ({checked:,} steps checked, {time.time()-t0:.0f}s)",
          flush=True)
  print(f"VALIDATION PASSED: {n_games:,} games, {checked:,} steps, states+legal sets identical")


def bench(n, device, steps=200, seed=0):
  env = VecTruco(n, device=device)
  gen = torch.Generator(device=device).manual_seed(seed)
  env.reset(gen=gen)
  if device != "cpu":
    torch.cuda.synchronize()
  t0 = time.time()
  played = 0
  for _ in range(steps):
    m = env.legal_mask()
    # random legal action (vectorized): pick argmax of noise over legal
    noise = torch.rand(n, N_ACT, device=device) * m
    a = noise.argmax(dim=1)
    done = env.step(a)
    played += int(done.sum())
    if done.all():
      env.reset(gen=gen)
      played += 0
  if device != "cpu":
    torch.cuda.synchronize()
  dt = time.time() - t0
  print(f"{device}: N={n}: {steps*n/dt:,.0f} env-steps/s ({dt/steps*1e3:.2f} ms/step)")


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--validate", action="store_true")
  ap.add_argument("--games", type=int, default=20000)
  ap.add_argument("--bench", action="store_true")
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--n", type=int, default=4096)
  args = ap.parse_args()
  if args.validate:
    validate(args.games, device=args.device)
  if args.bench:
    bench(args.n, args.device)
