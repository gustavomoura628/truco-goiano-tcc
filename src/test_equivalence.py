"""Equivalence test: my OpenSpiel port vs Victor's ORIGINAL notebook class.

Strategy: fix ONE deal (so no randomness), enumerate the entire play subtree with
BOTH implementations via identical DFS, and compare the set of (infoset, payoff)
encountered. If they match exactly, the port preserves Victor's semantics.

We drive Victor's original class directly (his get_next_state/get_legal_actions/
get_infoset/payoff) and compare against simple_truco.SimpleTrucoRules on the same
state dicts.
"""
import numpy as np
import simple_truco
from victor_original import SimpleTruco as VictorTruco


def enumerate_play_subtree(rules, get_obs, get_legal, get_info, get_payoff,
                           get_next, state, seen):
  """DFS over the play tree from a fixed post-deal state. Returns set of
  (infoset, frozenset(legal_actions)) and list of terminal payoffs."""
  pay = get_payoff(state)
  if pay is not None:
    return [("TERM", float(pay))]
  obs = get_obs(state)
  info = get_info(obs)
  legal = get_legal(obs)
  legal_idx = tuple(i for i in range(len(legal)) if legal[i])
  records = [(info, legal_idx)]
  for a in legal_idx:
    records += enumerate_play_subtree(rules, get_obs, get_legal, get_info,
                                      get_payoff, get_next, get_next(state, a),
                                      seen)
  return records


def fixed_state_victor(vt, hands):
  hands = np.array(hands).reshape(2, 2, vt.num_card_actions)
  hands = np.sort(hands, kind='stable')
  return {
      'hands': hands, 'hist': '', 'team': 0, 'position': 0, 'pot': 1,
      'winner': -1, 'score': np.zeros((2,)),
      'last_bet': -np.ones((3,), dtype=int), 'tie': False,
  }


def run(card_options, bet_options, hist_abs, hands):
  vt = VictorTruco(history_abstraction=hist_abs, bet_options=list(bet_options),
                   card_options=list(card_options))
  mine = simple_truco.SimpleTrucoRules(hist_abs, list(bet_options),
                                       list(card_options))

  vs = fixed_state_victor(vt, hands)
  ms = mine.initial_state_from_hands(hands)

  vrec = enumerate_play_subtree(
      vt, vt.get_observation, vt.get_legal_actions, vt.get_infoset, vt.payoff,
      vt.get_next_state, vs, set())
  mrec = enumerate_play_subtree(
      mine, mine.get_observation, mine.get_legal_actions, mine.get_infoset,
      mine.payoff, mine.get_next_state, ms, set())
  return vrec, mrec


if __name__ == "__main__":
  # a representative deal: 8 cards to 4 seats x 2 cards (default config)
  deal = ['Z', '3', 'K', 'J', '3', 'K', 'J', '3']  # team0:p0,p1 ; team1:p0,p1
  for hist_abs in (False, True):
    vrec, mrec = run(['j'], [3], hist_abs, deal)
    same = (vrec == mrec)
    v_info = set(r for r in vrec if r[0] != "TERM")
    m_info = set(r for r in mrec if r[0] != "TERM")
    v_term = [r[1] for r in vrec if r[0] == "TERM"]
    m_term = [r[1] for r in mrec if r[0] == "TERM"]
    print(f"hist_abstraction={hist_abs}: identical_trace={same}")
    print(f"   victor: {len(vrec)} records, {len(v_info)} distinct infosets, "
          f"{len(v_term)} terminals, payoff_sum={sum(v_term):.1f}")
    print(f"   mine  : {len(mrec)} records, {len(m_info)} distinct infosets, "
          f"{len(m_term)} terminals, payoff_sum={sum(m_term):.1f}")
    if not same:
      # find first divergence
      for i, (a, b) in enumerate(zip(vrec, mrec)):
        if a != b:
          print(f"   FIRST DIVERGENCE at record {i}:\n     victor={a}\n     mine  ={b}")
          break
    print()
