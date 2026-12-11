#!/usr/bin/env python3
"""Sample REAL-game infoset counts for individual (agent, hA, hB) subproblems.

Real infosets for a subproblem = number of distinct (own hands, full public
action sequence) pairs where the agent acts = sum over reachable lazy states
(agent to act) of the number of distinct action histories reaching them.
Computed by forward path-counting DP over lazy-opponent states, processed in
monotone-measure order (cards_played, bet_stage) so each state finalizes once.

Validation mode (--check): brute-force full-history DFS per subproblem on
reduced configs must match the DP exactly.
"""
import argparse
import random
import time
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import truco_2v2 as t


def measure(s):
  cards = 12 - sum(len(h) for h in s[0]) - 3 * sum(1 for h in s[0]
                                                   for c in h if c == '?')
  # simpler: cards played = total dealt-slots minus remaining real+? cards
  total_left = sum(len(h) for h in s[0])
  cards_played = 12 - total_left
  return cards_played * 100 + 2 * (s[9] + 1) - int(s[10])


def subproblem_actions(s, agent, own_used, n_cards, n_levels, deck):
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
   bet_owner, bet_idx, pending, payoff0) = s
  acts = []
  if pending:
    acts.append(('fold',))
    acts.append(('call',))
  seat = t.card_seat(s)
  if seat % 2 == to_act:
    if to_act == agent:
      for c in set(hands[seat]):
        acts.append(('card', c))
    else:
      res = t._residual(s, agent, own_used, deck)
      for c in res:
        if res[c] > 0:
          acts.append(('card', c))
  nxt = bet_idx + 1
  if nxt < n_levels and (bet_owner == -1 or bet_owner != to_act):
    acts.append(('bet', nxt))
  return acts


def apply_action(s, a, agent, n_cards, n_levels):
  if a[0] == 'card' and s[4] != agent:
    seat = t.card_seat(s)
    h = list(s[0][seat])
    h.remove('?')
    h.append(a[1])
    nh = tuple(tuple(sorted(h)) if i == seat else s[0][i] for i in range(4))
    return t.next_state((nh,) + s[1:], a, n_cards, n_levels)
  return t.next_state(s, a, n_cards, n_levels)


def real_subproblem(agent, hA, hB, n_cards, n_levels, deck, log=False):
  """-> (real_infoset_count, distinct_states, seconds)."""
  own_used = Counter(hA) + Counter(hB)
  if any(own_used[c] > deck[c] for c in own_used):
    return 0, 0, 0.0
  t0 = time.time()
  opp = 1 - agent
  seat_hands = [None] * 4
  seat_hands[agent] = tuple(sorted(hA))
  seat_hands[agent + 2] = tuple(sorted(hB))
  seat_hands[opp] = ('?',) * n_cards
  seat_hands[opp + 2] = ('?',) * n_cards
  s0 = (tuple(seat_hands), (), (), 0, 0, (0, 0), 0, 1, -1, -1, False, None)

  frontier = {measure(s0): {s0: 1}}
  total = 0
  n_states = 0
  while frontier:
    m = min(frontier)
    states = frontier.pop(m)
    if log:
      pend = sum(len(d) for d in frontier.values())
      print(f"    level {m}: {len(states):,} states in level, "
            f"{pend:,} pending, infosets so far {total:,}, "
            f"{time.time()-t0:.0f}s", flush=True)
    for s, npaths in states.items():
      if t.is_terminal(s):
        continue
      n_states += 1
      if s[4] == agent:
        total += npaths
      for a in subproblem_actions(s, agent, own_used, n_cards, n_levels,
                                  deck):
        s2 = apply_action(s, a, agent, n_cards, n_levels)
        m2 = measure(s2)
        assert m2 > m or t.is_terminal(s2), (m, m2)
        if t.is_terminal(s2):
          continue
        frontier.setdefault(m2, {})
        frontier[m2][s2] = frontier[m2].get(s2, 0) + npaths
  return total, n_states, time.time() - t0


# ---------------------------------------------------------------------------

def brute_subproblem(agent, hA, hB, n_cards, n_levels, deck):
  """Ground truth: full-history DFS over lazy states (small configs)."""
  own_used = Counter(hA) + Counter(hB)
  if any(own_used[c] > deck[c] for c in own_used):
    return 0
  opp = 1 - agent
  seat_hands = [None] * 4
  seat_hands[agent] = tuple(sorted(hA))
  seat_hands[agent + 2] = tuple(sorted(hB))
  seat_hands[opp] = ('?',) * n_cards
  seat_hands[opp + 2] = ('?',) * n_cards
  s0 = (tuple(seat_hands), (), (), 0, 0, (0, 0), 0, 1, -1, -1, False, None)
  seqs = set()

  def dfs(s, seq):
    if t.is_terminal(s):
      return
    if s[4] == agent:
      seqs.add(seq)
    for a in subproblem_actions(s, agent, own_used, n_cards, n_levels, deck):
      dfs(apply_action(s, a, agent, n_cards, n_levels), seq + (a,))

  dfs(s0, ())
  return len(seqs)


def check():
  small = Counter({'Z': 1, 'D': 1, '3': 4, 'K': 4, 'J': 4})
  tiny = Counter({'Z': 1, '3': 4, 'K': 4})
  rng = random.Random(7)
  for (nc, nl, dk, label) in [
      (1, 4, small, "1 card, 4 levels, small deck"),
      (2, 2, tiny, "2 cards, 2 levels, tiny deck"),
      (2, 4, tiny, "2 cards, 4 levels, tiny deck"),
  ]:
    hc = t.hand_classes(dk, nc)
    tot_dp = tot_bf = 0
    for _ in range(6):
      agent = rng.choice((0, 1))
      hA, hB = rng.choice(hc), rng.choice(hc)
      dp, _, _ = real_subproblem(agent, hA, hB, nc, nl, dk)
      bf = brute_subproblem(agent, hA, hB, nc, nl, dk)
      tot_dp += dp
      tot_bf += bf
      assert dp == bf, (label, agent, hA, hB, dp, bf)
    print(f"{label}: 6 random subproblems DP==brute ✓ (sum {tot_dp:,})",
          flush=True)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--check", action="store_true")
  ap.add_argument("--sample", type=int, default=0)
  ap.add_argument("--seed", type=int, default=2024)
  args = ap.parse_args()
  if args.check:
    check()
  if args.sample:
    hc = t.hand_classes(t.DECK, 3)
    all_tasks = [(a, hA, hB) for a in (0, 1) for hA in hc for hB in hc]
    rng = random.Random(args.seed)
    tasks = rng.sample(all_tasks, args.sample)
    N = len(all_tasks)
    sizes = []
    for i, (agent, hA, hB) in enumerate(tasks):
      print(f"[{i+1}/{args.sample}] START agent={agent} hA={''.join(hA)} "
            f"hB={''.join(hB)}", flush=True)
      n, ns, el = real_subproblem(agent, hA, hB, 3, 4, t.DECK, log=True)
      sizes.append(n)
      mean = sum(sizes) / len(sizes)
      print(f"[{i+1}/{args.sample}] agent={agent} hA={''.join(hA)} "
            f"hB={''.join(hB)}: REAL={n:,} states={ns:,} ({el:.0f}s) | "
            f"running mean={mean:,.0f} -> est total={mean*N/1e9:.1f}B",
            flush=True)


if __name__ == "__main__":
  main()
