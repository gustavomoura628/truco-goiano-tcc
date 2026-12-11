#!/usr/bin/env python3
"""Bespoke 2v2 Truco Goiano — TWO agents, each playing BOTH hands of its team.

The core TCC game (ladder rung 2): full 27-card deck in rank space, 4 seats /
4 hands of `n_cards`, but only TWO players (agents): agent 0 plays seats 0 and
2, agent 1 plays seats 1 and 3 — "perfect, imperceptible partner
communication". Written from scratch (no legacy code); clean rules.

Rules
-----
- Deck (rank space; suits irrelevant under fixed manilhas):
  Z > H > S > D > 3 > 2 > A > K > Q > J, multiplicities 1,1,1,1,4,4,3,4,4,4.
- Seats 0,1,2,3 seated alternately: team = seat % 2. Seat 0 is the mao and
  leads round 1. A round = 4 cards in circular seat order from the leader.
- Round winner: the team holding the highest card of the round; if both teams
  share the top rank the round is TIED. Next leader = the seat that played the
  (first) top card of the winning team; after a tie the leader is unchanged.
- Hand outcome (clean tie rules): first team with 2 round wins takes the hand;
  a tied round gives the hand to the team that won any previous round; a tie
  with no previous winner defers to the next round; all rounds tied -> draw
  (payoff 0).
- Betting (ladder 3 -> 6 -> 9 -> 12): hand starts at pot=1. The agent to act
  may TRUCAR (raise to next level) if the previous bet (if any) was the
  opponents'. Facing a bet, the opposing AGENT responds: fold 'p' (bettor team
  wins current pot), call 'c' (pot = level), re-raise, or — if the current
  card turn belongs to their team — implicitly call by playing a card.

Infoset (for the agent to act): both own hands (by seat, with played cards
removed), completed rounds (cards sorted within a round when history
abstraction is ON — the public may not remember who played what), the current
round in play order, current leader, round wins/ties, pot and bet state.

Counting: two independent exact methods (brute force over deal classes vs
lazy-opponent DFS branching over residual card TYPES) — they must agree.
"""
import argparse
import itertools
import json
import time
from collections import Counter
from multiprocessing import Pool

RANK = {'J': 1, 'Q': 2, 'K': 3, 'A': 4, '2': 5, '3': 6,
        'D': 7, 'S': 8, 'H': 9, 'Z': 10}
DECK = Counter({'Z': 1, 'H': 1, 'S': 1, 'D': 1,
                '3': 4, '2': 4, 'A': 3, 'K': 4, 'Q': 4, 'J': 4})
BET_LADDER = (3, 6, 9, 12)

# ---------------------------------------------------------------------------
# State (immutable tuple):
#  hands    : 4-tuple of tuples — remaining cards per SEAT (sorted)
#  rounds   : completed rounds, each = (cards_in_play_order (4-tuple),
#             leader_seat)
#  cur      : cards of current round so far, in play order
#  leader   : seat leading current round
#  to_act   : AGENT to move (0/1)
#  wins     : (team0 round wins, team1 round wins)
#  n_ties   : tied rounds so far
#  pot      : current hand value
#  bet_owner: agent who made last bet (-1 none)
#  bet_idx  : ladder index of last bet (-1 none)
#  pending  : bet awaiting response
#  payoff0  : None while live, else payoff for agent/team 0
# ---------------------------------------------------------------------------


def initial_state(h0, h1, h2, h3):
  return ((tuple(sorted(h0)), tuple(sorted(h1)),
           tuple(sorted(h2)), tuple(sorted(h3))),
          (), (), 0, 0, (0, 0), 0, 1, -1, -1, False, None)


def is_terminal(s):
  return s[-1] is not None


def payoff(s):
  return s[-1]


def card_seat(s):
  """Seat whose turn it is to play a card."""
  return (s[3] + len(s[2])) % 4


def legal_actions(s, n_levels=4):
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
   bet_owner, bet_idx, pending, payoff0) = s
  acts = []
  if pending:
    acts.append(('fold',))
    acts.append(('call',))
  seat = card_seat(s)
  if seat % 2 == to_act:  # the card turn belongs to the acting agent's team
    for c in sorted(set(hands[seat]), key=lambda c: RANK[c]):
      acts.append(('card', c))
  nxt = bet_idx + 1
  if nxt < n_levels and (bet_owner == -1 or bet_owner != to_act):
    acts.append(('bet', nxt))
  return acts


def _round_result(cards, leader):
  """-> (winning team or -1 tie, next leader seat)."""
  best = max(RANK[c] for c in cards)
  holders = [(leader + i) % 4 for i, c in enumerate(cards) if RANK[c] == best]
  teams = {h % 2 for h in holders}
  if len(teams) == 2:
    return -1, leader              # tie: leader unchanged
  team = holders[0] % 2
  return team, holders[0]          # first top card in play order leads


def _hand_over(wins, n_ties, rounds_done, n_cards, first_winner=-1):
  """first_winner: team that won the FIRST decided round (-1 if none yet).
  Rule: a tie hands the deal to the team that already won a round; if both
  have one (1-1 then a tie), the first-round winner takes it."""
  w0, w1 = wins
  if w0 >= 2:
    return 0
  if w1 >= 2:
    return 1
  if n_ties > 0 and (w0 == 1 or w1 == 1):
    if w0 == 1 and w1 == 1:
      return first_winner
    return 0 if w0 == 1 else 1
  if rounds_done == n_cards:
    if w0 != w1:
      return 0 if w0 > w1 else 1
    return 'draw'
  return None


def _first_winner(rounds):
  """Team that won the first non-tied completed round, or -1."""
  for cards, lead in rounds:
    team, _ = _round_result(cards, lead)
    if team != -1:
      return team
  return -1


def next_state(s, a, n_cards=3, n_levels=4):
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
   bet_owner, bet_idx, pending, payoff0) = s
  kind = a[0]

  if kind == 'fold':
    winner = 1 - to_act
    p0 = pot if winner == 0 else -pot
    return (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
            bet_owner, bet_idx, False, p0)

  if kind == 'call':
    pot = BET_LADDER[bet_idx]
    s2 = (hands, rounds, cur, leader, 0, wins, n_ties, pot,
          bet_owner, bet_idx, False, None)
    return s2[:4] + (card_seat(s2) % 2,) + s2[5:]

  if kind == 'bet':
    return (hands, rounds, cur, leader, 1 - to_act, wins, n_ties, pot,
            to_act, a[1], True, None)

  assert kind == 'card'
  c = a[1]
  if pending:
    pot = BET_LADDER[bet_idx]
    pending = False
  seat = card_seat(s)
  h = list(hands[seat])
  h.remove(c)
  hands = tuple(tuple(h) if i == seat else hands[i] for i in range(4))
  cur = cur + (c,)

  if len(cur) < 4:
    nxt_seat = (leader + len(cur)) % 4
    return (hands, rounds, cur, leader, nxt_seat % 2, wins, n_ties, pot,
            bet_owner, bet_idx, False, None)

  # round complete
  team, new_leader = _round_result(cur, leader)
  rounds = rounds + ((cur, leader),)
  if team == -1:
    n_ties += 1
  else:
    wins = (wins[0] + 1, wins[1]) if team == 0 else (wins[0], wins[1] + 1)
  outcome = _hand_over(wins, n_ties, len(rounds), n_cards, _first_winner(rounds))
  if outcome is not None:
    p0 = 0 if outcome == 'draw' else (pot if outcome == 0 else -pot)
    return (hands, rounds, (), new_leader, new_leader % 2, wins, n_ties, pot,
            bet_owner, bet_idx, False, p0)
  return (hands, rounds, (), new_leader, new_leader % 2, wins, n_ties, pot,
          bet_owner, bet_idx, False, None)


def infoset(s, agent, hist_abs=True):
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
   bet_owner, bet_idx, pending, payoff0) = s
  own = (hands[agent], hands[agent + 2])
  if hist_abs:
    hist = '&'.join(''.join(sorted(r[0])) for r in rounds)
  else:
    hist = '&'.join(f"{r[1]}:{''.join(r[0])}" for r in rounds)
  return (f"H:{''.join(own[0])}/{''.join(own[1])}|R:{hist}|C:{''.join(cur)}"
          f"|L:{leader}|W:{wins[0]}-{wins[1]}t{n_ties}|P:{pot}"
          f"|B:{bet_owner},{bet_idx},{int(pending)}")


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------

def hand_classes(deck, n_cards):
  types = sorted(deck)
  out = []
  for combo in itertools.combinations_with_replacement(types, n_cards):
    if all(Counter(combo)[t] <= deck[t] for t in set(combo)):
      out.append(combo)
  return out


def brute_count(n_cards=3, n_levels=4, hist_abs=True, deck=DECK):
  """Ground truth: enumerate ALL 4-hand deal classes. Small configs only."""
  infosets = [set(), set()]
  n_deals = 0
  t0 = time.time()
  hc = hand_classes(deck, n_cards)
  for h0 in hc:
    d1 = deck - Counter(h0)
    for h1 in hand_classes(d1, n_cards):
      d2 = d1 - Counter(h1)
      for h2 in hand_classes(d2, n_cards):
        d3 = d2 - Counter(h2)
        for h3 in hand_classes(d3, n_cards):
          n_deals += 1
          stack = [initial_state(h0, h1, h2, h3)]
          visited = set()
          while stack:
            s = stack.pop()
            if is_terminal(s) or s in visited:
              continue
            visited.add(s)
            infosets[s[4]].add(infoset(s, s[4], hist_abs))
            for a in legal_actions(s, n_levels):
              stack.append(next_state(s, a, n_cards, n_levels))
  return len(infosets[0]), len(infosets[1]), n_deals, time.time() - t0


# ---- lazy-opponent DFS ----------------------------------------------------

def _residual(s, agent, own_used, deck):
  """Deck minus agent's ORIGINAL 6 cards minus opponents' played cards."""
  played = Counter()
  for r in s[0 + 1]:               # completed rounds
    for c in r[0]:
      played[c] += 1
  for c in s[2]:
    played[c] += 1
  own_rem = Counter(s[0][agent]) + Counter(s[0][agent + 2])
  own_played = own_used - own_rem
  opp_played = played - own_played
  return deck - own_used - opp_played


def lazy_subproblem(agent, hA, hB, n_cards, n_levels, hist_abs, deck,
                    collect=None):
  """Exact infosets for `agent` holding (seat agent)=hA, (seat agent+2)=hB.
  Opponent seats hold '?' placeholders; their card plays branch over residual
  types. Returns the infoset set (or fills `collect`)."""
  own_used = Counter(hA) + Counter(hB)
  if any(own_used[t] > deck[t] for t in own_used):
    return set()
  opp = 1 - agent
  seat_hands = [None] * 4
  seat_hands[agent] = tuple(sorted(hA))
  seat_hands[agent + 2] = tuple(sorted(hB))
  seat_hands[opp] = ('?',) * n_cards
  seat_hands[opp + 2] = ('?',) * n_cards
  s0 = (tuple(seat_hands), (), (), 0, 0, (0, 0), 0, 1, -1, -1, False, None)

  out = set() if collect is None else collect
  visited = set()
  stack = [s0]
  while stack:
    s = stack.pop()
    if is_terminal(s):
      continue
    hs = hash(s)          # 64-bit; per-run collision expectation ~1e-3 states
    if hs in visited:
      continue
    visited.add(hs)
    if s[4] == agent:
      out.add(infoset(s, agent, hist_abs))
    # actions
    (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
     bet_owner, bet_idx, pending, payoff0) = s
    acts = []
    if pending:
      acts.append(('fold',))
      acts.append(('call',))
    seat = card_seat(s)
    if seat % 2 == to_act:
      if to_act == agent:
        for c in set(hands[seat]):
          acts.append(('card', c))
      else:
        res = _residual(s, agent, own_used, deck)
        for c in res:
          if res[c] > 0:
            acts.append(('card', c))
    nxt = bet_idx + 1
    if nxt < n_levels and (bet_owner == -1 or bet_owner != to_act):
      acts.append(('bet', nxt))
    for a in acts:
      if a[0] == 'card' and to_act != agent:
        # materialize one '?' of that seat as the chosen type
        h = list(hands[seat])
        h.remove('?')
        h.append(a[1])
        nh = tuple(tuple(sorted(h)) if i == seat else hands[i]
                   for i in range(4))
        stack.append(next_state((nh,) + s[1:], a, n_cards, n_levels))
      else:
        stack.append(next_state(s, a, n_cards, n_levels))
  return out


def lazy_count_serial(n_cards, n_levels, hist_abs, deck):
  """Global-union lazy count (single process; validation-sized configs)."""
  hc = hand_classes(deck, n_cards)
  totals = []
  for agent in (0, 1):
    seen = set()
    for hA in hc:
      for hB in hc:
        lazy_subproblem(agent, hA, hB, n_cards, n_levels, hist_abs, deck,
                        collect=seen)
    totals.append(len(seen))
  return totals[0], totals[1]


# ---- parallel full count --------------------------------------------------

_W = {}


def _init(n_cards, n_levels, hist_abs):
  _W.update(n_cards=n_cards, n_levels=n_levels, hist_abs=hist_abs)


def _task(arg):
  idx, agent, hA, hB = arg
  import hashlib
  import numpy as np
  s = lazy_subproblem(agent, hA, hB, _W['n_cards'], _W['n_levels'],
                      _W['hist_abs'], DECK)
  arr = np.fromiter(
      (int.from_bytes(hashlib.md5(x.encode()).digest()[:8], 'little')
       for x in s), dtype=np.uint64, count=len(s))
  return idx, agent, arr


CKPT_DIR = "ckpt_2v2"


def full_count(procs, n_cards=3, n_levels=4, hist_abs=True,
               progress_every=200):
  """Resumable: checkpoints (done-task ids + merged unique hash arrays) are
  written atomically to CKPT_DIR every `progress_every` completions. On
  restart, completed tasks are skipped (at most `progress_every` tasks of
  work are lost)."""
  import numpy as np
  import os
  hc = hand_classes(DECK, n_cards)
  all_tasks = [(i, a, hA, hB) for i, (a, hA, hB) in enumerate(
      (a, hA, hB) for a in (0, 1) for hA in hc for hB in hc)]
  os.makedirs(CKPT_DIR, exist_ok=True)
  done_ids = set()
  seen = {0: [], 1: []}
  if os.path.exists(f"{CKPT_DIR}/done.npy"):
    done_ids = set(np.load(f"{CKPT_DIR}/done.npy").tolist())
    for k in (0, 1):
      p = f"{CKPT_DIR}/u{k}.npy"
      if os.path.exists(p):
        seen[k] = [np.load(p)]
    print(f"RESUME: {len(done_ids)} tasks already done; "
          f"unique so far A0={len(seen[0][0]) if seen[0] else 0:,} "
          f"A1={len(seen[1][0]) if seen[1] else 0:,}", flush=True)
  tasks = [t for t in all_tasks if t[0] not in done_ids]
  print(f"{len(hc)} hand classes -> {len(all_tasks)} subproblems total, "
        f"{len(tasks)} remaining, {procs} procs", flush=True)

  def checkpoint():
    for k in (0, 1):
      if len(seen[k]) > 1 or (seen[k] and not os.path.exists(f"{CKPT_DIR}/u{k}.npy")):
        seen[k] = [np.unique(np.concatenate(seen[k]))]
      if seen[k]:
        np.save(f"{CKPT_DIR}/u{k}.tmp.npy", seen[k][0])
        os.replace(f"{CKPT_DIR}/u{k}.tmp.npy", f"{CKPT_DIR}/u{k}.npy")
    np.save(f"{CKPT_DIR}/done.tmp.npy",
            np.array(sorted(done_ids), dtype=np.int32))
    os.replace(f"{CKPT_DIR}/done.tmp.npy", f"{CKPT_DIR}/done.npy")

  t0 = time.time()
  pool = Pool(procs, initializer=_init, initargs=(n_cards, n_levels, hist_abs))
  done = 0
  for idx, agent, arr in pool.imap_unordered(_task, tasks, chunksize=8):
    seen[agent].append(arr)
    done_ids.add(idx)
    done += 1
    if done % progress_every == 0:
      checkpoint()
      el = time.time() - t0
      n0 = len(seen[0][0]) if seen[0] else 0
      n1 = len(seen[1][0]) if seen[1] else 0
      eta = el / done * (len(tasks) - done)
      print(f"  {done}/{len(tasks)} this session  {el:.0f}s  "
            f"unique: A0={n0:,} A1={n1:,}  ETA {eta/3600:.1f}h", flush=True)
  pool.close()
  pool.join()
  checkpoint()
  u0 = len(seen[0][0]) if seen[0] else 0
  u1 = len(seen[1][0]) if seen[1] else 0
  return u0, u1, time.time() - t0


# ---------------------------------------------------------------------------

def sanity_checks():
  # 1. round mechanics: seat order, team winner, leader rotation
  s = initial_state(('Z', 'K', 'J'), ('3', 'Q', 'J'), ('2', 'Q', 'J'), ('A', 'K', 'Q'))
  assert card_seat(s) == 0 and s[4] == 0
  s = next_state(s, ('card', 'K'))    # seat0 (A0)
  assert card_seat(s) == 1 and s[4] == 1
  s = next_state(s, ('card', '3'))    # seat1 (A1)
  s = next_state(s, ('card', '2'))    # seat2 (A0)
  s = next_state(s, ('card', 'A'))    # seat3 (A1)
  # top card = 3 (seat1, team1) -> team1 wins round, seat1 leads
  assert s[5] == (0, 1) and s[3] == 1 and s[4] == 1, (s[5], s[3], s[4])

  # 2. tie between teams: leader unchanged, n_ties=1
  s = initial_state(('K', 'Q', 'J'), ('K', 'Q', 'J'), ('2', 'Q', 'J'), ('A', 'K', 'Q'))
  for c in ('K', 'K', '2', 'A'):      # top=2? no: 2>A>K -> seat2 top, team0
    s = next_state(s, ('card', c))
  assert s[5] == (1, 0) and s[3] == 2
  s2 = initial_state(('K', 'Q', 'J'), ('K', 'Q', 'J'), ('Q', '2', 'J'), ('2', 'K', 'Q'))
  for c in ('K', 'K', '2', '2'):      # both teams share top '2' -> tie
    s2 = next_state(s2, ('card', c))
  assert s2[6] == 1 and s2[3] == 0 and s2[5] == (0, 0), (s2[6], s2[3], s2[5])

  # 3. tie after a win ends the hand for the earlier winner
  s = initial_state(('3', 'K', 'J'), ('2', 'K', 'J'), ('Q', 'Q', 'J'), ('A', 'Q', 'J'))
  for c in ('3', '2', 'Q', 'A'):      # 3 top -> team0 wins r1, seat0 leads
    s = next_state(s, ('card', c))
  assert s[5] == (1, 0) and s[3] == 0
  for c in ('K', 'K', 'Q', 'Q'):      # K,K top from both teams -> tie -> team0 hand
    s = next_state(s, ('card', c))
  assert is_terminal(s) and payoff(s) == 1, payoff(s)

  # 3b. 1-1 then a tied 3rd round -> FIRST-round winner takes the hand
  s = initial_state(('K', 'Q', 'J'), ('3', 'K', 'J'), ('2', 'K', 'J'), ('A', 'Q', 'J'))
  for c in ('K', '3', 'K', 'A'):      # 3 top -> team1 wins r1, seat1 leads
    s = next_state(s, ('card', c))
  assert s[5] == (0, 1) and s[3] == 1
  for c in ('K', '2', 'Q', 'Q'):      # seats 1,2,3,0: 2 top (seat2) -> team0 wins r2, seat2 leads
    s = next_state(s, ('card', c))
  assert s[5] == (1, 1) and s[3] == 2, (s[5], s[3])
  for c in ('J', 'J', 'J', 'J'):      # seats 2,3,0,1 all J -> tie at 1-1
    s = next_state(s, ('card', c))
  assert is_terminal(s) and payoff(s) == -1, payoff(s)   # team1 (first-round winner)

  # 4. betting: A0 trucos, A1 folds -> +1 (pot before call)
  s = initial_state(('Z', 'K', 'J'), ('3', 'Q', 'J'), ('2', 'Q', 'J'), ('A', 'K', 'Q'))
  s = next_state(s, ('bet', 0))
  assert s[4] == 1 and s[10] is True
  sf = next_state(s, ('fold',))
  assert is_terminal(sf) and payoff(sf) == 1
  # call -> pot 3, card turn back to seat0 (A0)
  sc = next_state(s, ('call',))
  assert sc[7] == 3 and sc[4] == 0 and card_seat(sc) == 0
  # re-raise to 6, A0 folds -> team1 wins pot 1 (never called)
  sr = next_state(s, ('bet', 1))
  assert sr[4] == 0 and sr[10] is True
  srf = next_state(sr, ('fold',))
  assert is_terminal(srf) and payoff(srf) == -1

  # 5. zero-sum smoke over random playthroughs
  import random
  rng = random.Random(11)
  deck_list = list(DECK.elements())
  pays = Counter()
  for _ in range(3000):
    cards = rng.sample(deck_list, 12)
    s = initial_state(cards[0:3], cards[3:6], cards[6:9], cards[9:12])
    while not is_terminal(s):
      s = next_state(s, rng.choice(legal_actions(s)))
    pays[payoff(s)] += 1
  assert all(abs(p) in (0, 1, 3, 6, 9, 12) for p in pays), pays
  print("sanity checks passed;", dict(pays))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--sanity", action="store_true")
  ap.add_argument("--crosscheck", action="store_true")
  ap.add_argument("--count", action="store_true")
  ap.add_argument("--procs", type=int, default=10)
  args = ap.parse_args()

  if args.sanity:
    sanity_checks()

  if args.crosscheck:
    small = Counter({'Z': 1, 'D': 1, '3': 4, 'K': 4, 'J': 4})
    tiny = Counter({'Z': 1, '3': 4, 'K': 4})
    for (nc, nl, dk, label) in [
        (1, 1, tiny, "1 card, 1 level, tiny deck"),
        (1, 4, small, "1 card, 4 levels, small deck"),
        (2, 2, tiny, "2 cards, 2 levels, tiny deck"),
    ]:
      b0, b1, nd, tb = brute_count(nc, nl, True, dk)
      l0, l1 = lazy_count_serial(nc, nl, True, dk)
      ok = (b0 == l0 and b1 == l1)
      print(f"{label}: brute A0={b0:,} A1={b1:,} ({tb:.1f}s, {nd} deals) | "
            f"lazy A0={l0:,} A1={l1:,} | {'MATCH ✓' if ok else '*** MISMATCH ***'}")
      if not ok:
        raise SystemExit(1)

  if args.count:
    u0, u1, el = full_count(args.procs)
    print(json.dumps({"agent0_infosets": u0, "agent1_infosets": u1,
                      "total": u0 + u1, "seconds": round(el, 1)}, indent=2))


if __name__ == "__main__":
  main()
