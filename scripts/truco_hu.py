#!/usr/bin/env python3
"""Bespoke heads-up (2-player) full-deck Truco Goiano — clean rules, rank space.

Written from scratch (NOT derived from Victor's engine) per Gus's request, so it
carries none of the legacy quirks (e.g. the tied-round winner=-1 -> position=-1
negative-indexing path in simple_truco.py).

Game model
----------
- Deck: 27 cards in RANK SPACE (suits are strategically irrelevant with fixed
  manilhas): Z > H > S > D > 3 > 2 > A > K > Q > J with multiplicities
  1,1,1,1,4,4,3,4,4,4.
- 2 players, `n_cards` each (default 3). Player 0 is the mao (leads round 1).
- Rounds ("tricks"): leader plays, follower plays; higher rank wins the round.
  Equal ranks tie the round.
- Hand outcome (clean Truco Goiano tie rules):
    * first player to WIN 2 rounds wins the hand;
    * a TIED round gives the hand to whoever won any PREVIOUS round;
    * tie with no previous winner -> play the next round (it decides);
    * all rounds tied -> the hand is a DRAW (payoff 0);
    * with a previous winner and a tie, hand ends immediately.
    (Equivalently: hand ends as soon as somebody's wins-count is strictly ahead
    and can't be caught, or a tie occurs after any win.)
- Betting (Victor-compatible structure, ladder 3 -> 6 -> 9 -> 12):
    * hand starts worth `pot=1`;
    * the player to act may TRUCAR (raise to the next ladder level) instead of
      playing a card — only if the previous bet (if any) was the opponent's;
    * facing a bet, the opponent may: fold 'p' (bettor wins current pot),
      call 'c' (pot = bet level, play continues), re-raise (next level), or
      implicitly call by playing a card (pot = bet level);
    * bet level 12 is final (no re-raise above).
- History abstraction (optional, default ON to mirror the team game): cards
  within a COMPLETED round are sorted in the public history string. The infoset
  additionally always contains the player's own remaining hand and the current
  round's cards in played order (leader card is public knowledge).

State is an immutable tuple; transitions are pure functions. Fast enough for
exhaustive enumeration and, later, tabular CFR+.
"""
import argparse
import itertools
import json
import time
from collections import Counter

RANK = {'J': 1, 'Q': 2, 'K': 3, 'A': 4, '2': 5, '3': 6,
        'D': 7, 'S': 8, 'H': 9, 'Z': 10}
DECK = Counter({'Z': 1, 'H': 1, 'S': 1, 'D': 1,
                '3': 4, '2': 4, 'A': 3, 'K': 4, 'Q': 4, 'J': 4})
BET_LADDER = (3, 6, 9, 12)

# ---------------------------------------------------------------------------
# State: (hands, rounds, cur_round, leader, to_act, wins, pot,
#         bet_owner, bet_level_idx, pending_bet, terminal_payoff)
#   hands        : (tuple(sorted p0 cards), tuple(sorted p1 cards))
#   rounds       : tuple of completed rounds, each (leader_card, follower_card,
#                  leader_player)  [for hist string; winner derivable]
#   cur_round    : tuple of cards played so far this round (0 or 1 cards)
#   leader       : who leads current round
#   to_act       : player to move
#   wins         : (p0 round wins, p1 round wins); ties tracked via n_ties
#   n_ties       : number of tied rounds so far
#   pot          : current hand value
#   bet_owner    : player who made the last (called-or-pending) bet, -1 if none
#   bet_idx      : index into BET_LADDER of last bet, -1 if none
#   pending      : True if a bet awaits response
#   payoff0      : None while playing, else payoff for player 0
# ---------------------------------------------------------------------------

def initial_state(h0, h1):
  return (tuple(sorted(h0)), tuple(sorted(h1))), (), (), 0, 0, (0, 0), 0, 1, -1, -1, False, None


def unpack(s):
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
   bet_owner, bet_idx, pending, payoff0) = s
  return (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
          bet_owner, bet_idx, pending, payoff0)


def is_terminal(s):
  return s[-1] is not None


def payoff(s):  # for player 0
  return s[-1]


def legal_actions(s, n_levels=4):
  """Actions: ('card', c) | ('fold',) | ('call',) | ('bet', level_idx)."""
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
   bet_owner, bet_idx, pending, payoff0) = unpack(s)
  assert payoff0 is None
  acts = []
  if pending:
    acts.append(('fold',))
    acts.append(('call',))
  # cards: only on your card turn (facing a pending bet this = implicit call);
  # distinct ranks only (equal cards are identical actions)
  if to_act == _card_turn(cur, leader):
    for c in sorted(set(hands[to_act]), key=lambda c: RANK[c]):
      acts.append(('card', c))
  # raise: next ladder level, only if last bet (if any) was opponent's
  nxt = bet_idx + 1
  if nxt < n_levels and (bet_owner == -1 or bet_owner != to_act):
    acts.append(('bet', nxt))
  return acts


def _round_winner(lead_card, follow_card, leader):
  a, b = RANK[lead_card], RANK[follow_card]
  if a == b:
    return -1                      # tie
  return leader if a > b else 1 - leader


def _hand_over(wins, n_ties, rounds_done, n_cards):
  """Return winner (0/1), 'draw', or None if hand continues."""
  w0, w1 = wins
  if w0 >= 2:
    return 0
  if w1 >= 2:
    return 1
  # tie after somebody won a round -> that player takes the hand
  if n_ties > 0 and (w0 == 1 or w1 == 1):
    return 0 if w0 == 1 else 1
  if rounds_done == n_cards:       # all cards played
    if w0 > w1:
      return 0
    if w1 > w0:
      return 1
    return 'draw'
  return None


def next_state(s, a, n_cards=3):
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
   bet_owner, bet_idx, pending, payoff0) = unpack(s)
  kind = a[0]

  if kind == 'fold':
    # folder's opponent wins current pot
    winner = 1 - to_act
    p0 = pot if winner == 0 else -pot
    return (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
            bet_owner, bet_idx, False, p0)

  if kind == 'call':
    pot = BET_LADDER[bet_idx]
    return (hands, rounds, cur, leader, _card_turn(cur, leader),
            wins, n_ties, pot, bet_owner, bet_idx, False, None)

  if kind == 'bet':
    return (hands, rounds, cur, leader, 1 - to_act, wins, n_ties, pot,
            to_act, a[1], True, None)

  # play a card (implicitly calls a pending bet)
  assert kind == 'card'
  c = a[1]
  if pending:
    pot = BET_LADDER[bet_idx]
    pending = False
  h = list(hands[to_act])
  h.remove(c)
  hands = (tuple(h), hands[1]) if to_act == 0 else (hands[0], tuple(h))
  cur = cur + (c,)

  if len(cur) == 1:                # follower to play
    return (hands, rounds, cur, leader, 1 - to_act, wins, n_ties, pot,
            bet_owner, bet_idx, False, None)

  # round complete
  w = _round_winner(cur[0], cur[1], leader)
  rounds = rounds + ((cur[0], cur[1], leader),)
  if w == -1:
    n_ties += 1
    new_leader = leader             # tie: leader unchanged
  else:
    wins = (wins[0] + 1, wins[1]) if w == 0 else (wins[0], wins[1] + 1)
    new_leader = w
  outcome = _hand_over(wins, n_ties, len(rounds), n_cards)
  if outcome is not None:
    if outcome == 'draw':
      p0 = 0
    else:
      p0 = pot if outcome == 0 else -pot
    return (hands, rounds, (), new_leader, new_leader, wins, n_ties, pot,
            bet_owner, bet_idx, False, p0)
  return (hands, rounds, (), new_leader, new_leader, wins, n_ties, pot,
          bet_owner, bet_idx, False, None)


def _card_turn(cur, leader):
  """Whose turn to play a card given current round contents."""
  return leader if len(cur) == 0 else 1 - leader


def infoset(s, player, hist_abs=True):
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
   bet_owner, bet_idx, pending, payoff0) = unpack(s)
  if hist_abs:
    hist = '&'.join(''.join(sorted(r[:2])) for r in rounds)
  else:
    hist = '&'.join(f"{r[2]}:{r[0]}{r[1]}" for r in rounds)
  cur_s = ''.join(cur)              # in-order; leader identity public
  return (f"H:{''.join(hands[player])}|R:{hist}|C:{cur_s}|L:{leader}"
          f"|W:{wins[0]}-{wins[1]}t{n_ties}|P:{pot}"
          f"|B:{bet_owner},{bet_idx},{int(pending)}")


# ---------------------------------------------------------------------------
# Exact infoset count, method 1: brute force over deal CLASSES
# ---------------------------------------------------------------------------

def hand_classes(deck, n_cards):
  types = sorted(deck)
  out = []
  for combo in itertools.combinations_with_replacement(types, n_cards):
    if all(Counter(combo)[t] <= deck[t] for t in set(combo)):
      out.append(combo)
  return out


def brute_count(n_cards=3, n_levels=4, hist_abs=True, deck=DECK, progress=None):
  hc = hand_classes(deck, n_cards)
  infosets = [set(), set()]
  states_seen = 0
  t0 = time.time()
  n_deals = 0
  for i, h0 in enumerate(hc):
    rem = deck - Counter(h0)
    for h1 in hand_classes(rem, n_cards):
      n_deals += 1
      stack = [initial_state(h0, h1)]
      visited = set()
      while stack:
        s = stack.pop()
        if is_terminal(s):
          continue
        if s in visited:
          continue
        visited.add(s)
        states_seen += 1
        infosets[s[4]].add(infoset(s, s[4], hist_abs))
        for a in legal_actions(s, n_levels):
          stack.append(next_state(s, a, n_cards))
    if progress and (i + 1) % progress == 0:
      print(f"  {i+1}/{len(hc)} lead-hands, {time.time()-t0:.0f}s, "
            f"deals={n_deals}, I0={len(infosets[0]):,} I1={len(infosets[1]):,}",
            flush=True)
  return len(infosets[0]), len(infosets[1]), n_deals, states_seen, time.time() - t0


# ---------------------------------------------------------------------------
# Exact infoset count, method 2 (independent): lazy-opponent DFS
#   For player P: fix P's hand class; opponent's cards materialize lazily,
#   branching over residual TYPES at each opponent card decision.
# ---------------------------------------------------------------------------

def lazy_count(n_cards=3, n_levels=4, hist_abs=True, deck=DECK):
  hc = hand_classes(deck, n_cards)
  infosets = [set(), set()]
  for P in (0, 1):
    for hp in hc:
      # opponent hand starts as '?'*n_cards; a '?' can become any residual type
      opp = 1 - P
      h0 = hp if P == 0 else ('?',) * n_cards
      h1 = hp if P == 1 else ('?',) * n_cards
      s0 = initial_state_raw(h0, h1)
      visited = set()
      stack = [s0]
      while stack:
        s = stack.pop()
        if is_terminal(s):
          continue
        if s in visited:
          continue
        visited.add(s)
        if s[4] == P:
          infosets[P].add(infoset(s, P, hist_abs))
        res = None
        for a in legal_actions_lazy(s, n_levels, P, deck, hp):
          stack.append(next_state_lazy(s, a, n_cards, P))
  return len(infosets[0]), len(infosets[1])


def initial_state_raw(h0, h1):
  return ((tuple(sorted(h0)), tuple(sorted(h1))), (), (), 0, 0, (0, 0), 0, 1,
          -1, -1, False, None)


def _residual(s, P, deck, hp):
  """Deck minus P's ORIGINAL hand minus opponent's already-played cards."""
  played = Counter()
  for r in s[1]:
    played[r[0]] += 1
    played[r[1]] += 1
  for c in s[2]:
    played[c] += 1
  p_played = Counter(hp) - Counter(s[0][P])
  opp_played = played - p_played
  return deck - Counter(hp) - opp_played


def legal_actions_lazy(s, n_levels, P, deck, hp):
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
   bet_owner, bet_idx, pending, payoff0) = unpack(s)
  acts = []
  if pending:
    acts.append(('fold',))
    acts.append(('call',))
  if to_act == _card_turn(cur, leader):
    if to_act == P:
      for c in sorted(set(hands[P]), key=lambda c: RANK[c]):
        acts.append(('card', c))
    elif '?' in hands[to_act]:
      res = _residual(s, P, deck, hp)
      for c in sorted(res, key=lambda c: RANK[c]):
        if res[c] > 0:
          acts.append(('card', c))
  nxt = bet_idx + 1
  if nxt < n_levels and (bet_owner == -1 or bet_owner != to_act):
    acts.append(('bet', nxt))
  return acts


def next_state_lazy(s, a, n_cards, P):
  """Like next_state, but an opponent card play consumes one '?' slot."""
  to_act = s[4]
  if a[0] == 'card' and to_act != P:
    hands = s[0]
    h = list(hands[to_act])
    h.remove('?')
    h.append(a[1])
    hands = (tuple(sorted(h)), hands[1]) if to_act == 0 else (hands[0], tuple(sorted(h)))
    s = (hands,) + s[1:]
  return next_state(s, a, n_cards)


# ---------------------------------------------------------------------------

def sanity_checks():
  """Hand-crafted rule tests."""
  # 1. simple hand: p0 has Z (best card) x1 + junk, wins 2 rounds
  s = initial_state(('Z', '3', 'K'), ('2', 'Q', 'J'))
  s = next_state(s, ('card', 'Z'))
  s = next_state(s, ('card', '2'))   # Z beats 2, p0 leads again
  assert s[3] == 0 and s[4] == 0, "p0 should lead after winning"
  s = next_state(s, ('card', '3'))
  s = next_state(s, ('card', 'Q'))   # 3 beats Q -> p0 has 2 wins -> hand over
  assert is_terminal(s) and payoff(s) == 1, f"expected +1, got {payoff(s)}"

  # 2. tie then win: round1 K vs K tie; round2 p0's 3 beats Q -> p0 wins hand
  s = initial_state(('K', '3', 'J'), ('K', 'Q', '2'))
  s = next_state(s, ('card', 'K'))
  s = next_state(s, ('card', 'K'))   # tie, leader stays p0
  assert not is_terminal(s) and s[3] == 0
  s = next_state(s, ('card', '3'))
  s = next_state(s, ('card', 'Q'))   # p0 wins round after tie -> hand over
  assert is_terminal(s) and payoff(s) == 1

  # 3. win then tie -> previous winner takes hand
  s = initial_state(('3', 'K', 'K'), ('2', 'K', 'J'))
  s = next_state(s, ('card', '3'))
  s = next_state(s, ('card', '2'))   # p0 wins r1
  s = next_state(s, ('card', 'K'))
  s = next_state(s, ('card', 'K'))   # tie -> p0 (prev winner) takes hand
  assert is_terminal(s) and payoff(s) == 1

  # 4. all tie -> draw
  s = initial_state(('K', 'Q', 'J'), ('K', 'Q', 'J'))
  for c in ('K', 'K', 'Q', 'Q', 'J', 'J'):
    s = next_state(s, ('card', c))
  assert is_terminal(s) and payoff(s) == 0

  # 5. betting: truco -> fold
  s = initial_state(('Z', 'H', 'S'), ('J', 'Q', 'K'))
  s = next_state(s, ('bet', 0))      # p0 trucos (3)
  assert s[4] == 1 and s[10] is True
  s = next_state(s, ('fold',))
  assert is_terminal(s) and payoff(s) == 1, "fold before call: pot still 1"

  # 6. betting: truco -> call -> play; then re-raise to 6 -> fold pays 3
  s = initial_state(('Z', 'H', 'S'), ('J', 'Q', 'K'))
  s = next_state(s, ('bet', 0))
  s = next_state(s, ('call',))
  assert s[7] == 3 and s[4] == 0
  s = next_state(s, ('card', 'S'))
  s = next_state(s, ('bet', 1))      # p1 re-raises to 6
  s = next_state(s, ('fold',))       # p0 folds; p1 wins pot=3
  assert is_terminal(s) and payoff(s) == -3, f"got {payoff(s)}"

  # 7. facing a bet out of card turn: only fold/call/raise legal (no cards)
  s = initial_state(('Z', 'H', 'S'), ('J', 'Q', 'K'))
  s = next_state(s, ('bet', 0))      # p0 (card turn) trucos; p1 must respond
  kinds = {a[0] for a in legal_actions(s)}
  assert kinds == {'fold', 'call', 'bet'}, f"got {kinds}"

  # 8. re-raise chain puts pending bet on the card-turn player ->
  #    implicit call by playing is legal, and pot jumps to the level
  s = next_state(s, ('bet', 1))      # p1 re-raises to 6; back on p0 (card turn)
  kinds = {a[0] for a in legal_actions(s)}
  assert kinds == {'fold', 'call', 'card', 'bet'}, f"got {kinds}"
  s2 = next_state(s, ('card', 'Z'))  # implicit call of the 6
  assert s2[7] == 6 and s2[10] is False, f"pot={s2[7]} pending={s2[10]}"

  # 9. zero-sum & determinism smoke: random playthroughs
  import random
  rng = random.Random(7)
  deck_list = list(DECK.elements())
  for _ in range(2000):
    cards = rng.sample(deck_list, 6)
    s = initial_state(cards[:3], cards[3:])
    while not is_terminal(s):
      s = next_state(s, rng.choice(legal_actions(s)))
    assert payoff(s) in (0, 1, -1, 3, -3, 6, -6, 9, -9, 12, -12), payoff(s)
  print("sanity checks passed")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--sanity", action="store_true")
  ap.add_argument("--crosscheck", action="store_true",
                  help="brute vs lazy on small configs")
  ap.add_argument("--count", action="store_true", help="full HU game count")
  ap.add_argument("--levels", type=int, default=4)
  args = ap.parse_args()

  if args.sanity:
    sanity_checks()

  if args.crosscheck:
    small_deck = Counter({'Z': 1, 'D': 1, '3': 4, 'K': 4, 'J': 4})
    for (nc, nl, dk, label) in [
        (1, 1, small_deck, "1 card, 1 level, small deck"),
        (2, 2, small_deck, "2 cards, 2 levels, small deck"),
        (2, 4, DECK, "2 cards, 4 levels, FULL deck"),
    ]:
      b0, b1, nd, ns, tb = brute_count(nc, nl, True, dk)
      l0, l1 = lazy_count(nc, nl, True, dk)
      ok = (b0 == l0 and b1 == l1)
      print(f"{label}: brute I0={b0:,} I1={b1:,} ({tb:.1f}s, {nd} deals) | "
            f"lazy I0={l0:,} I1={l1:,} | {'MATCH ✓' if ok else '*** MISMATCH ***'}")
      if not ok:
        raise SystemExit(1)

  if args.count:
    print("FULL heads-up game: 3 cards, 4 bet levels, full 27-card deck")
    b0, b1, nd, ns, tb = brute_count(3, args.levels, True, DECK, progress=20)
    print(json.dumps({"p0_infosets": b0, "p1_infosets": b1,
                      "total": b0 + b1, "deal_classes": nd,
                      "states_visited": ns, "seconds": round(tb, 1)}, indent=2))


if __name__ == "__main__":
  main()
