# Lint as python3
"""SimpleTruco implemented as an OpenSpiel Python game.

This is a faithful port of Victor Ferraz de Castro Ribeiro's SimpleTruco
(cfr_novidades.ipynb), the reference implementation for the PFC thesis
"Tecnicas para otimizar a tomada de decisao em agentes no jogo de Truco" (UFG, 2024).

Key modeling fact (from the thesis): although Truco Goiano is a 4-player 2v2 game,
Victor collapses each TEAM into a single decision-maker, giving a 2-player
ZERO-SUM imperfect-information game. `team in {0,1}` is the OpenSpiel player;
`position in {0,1,2,3}` is the seat that plays a card; `player = position//2` is
the seat index inside a team. A team's information set sees BOTH of its seats'
hands. This maps 1:1 onto OpenSpiel's 2-player zero-sum CFR + exploitability.

The ONLY change vs Victor's code is the initial deal: his `draw()` samples a
random deal; here the deal is modeled as a sequence of explicit CHANCE nodes
(deal one card at a time from the multiset deck), so OpenSpiel's exact
best-response / exploitability can traverse the full game tree.

Everything else (get_next_state, get_legal_actions, get_observation, get_infoset,
payoff, get_card_result) is Victor's logic, kept verbatim, so the resulting game
is semantically identical to his.
"""

import numpy as np
import pyspiel


# --------------------------------------------------------------------------
# Victor's SimpleTruco logic (verbatim from cfr_novidades.ipynb), minus draw().
# --------------------------------------------------------------------------
class SimpleTrucoRules:
  """Pure game logic, identical to Victor's SimpleTruco class (sans draw)."""

  def __init__(self, history_abstraction, bet_options=(3, 6, 9, 12),
               card_options=('j', 'k'), full_deck=False):
    self.full_deck = full_deck
    card_options = list(card_options)
    bet_options = list(bet_options)
    self.card_action_name = ['i'] + card_options
    self.bet_action_name = ['c', 'p'] + bet_options
    self.action_name = self.card_action_name + self.bet_action_name

    self.card_weight = {
        'J': 1, 'Q': 2, 'K': 3, 'A': 4, '2': 5,
        '3': 6, 'D': 7, 'S': 8, 'H': 9, 'Z': 10,
    }

    self.num_actions = len(self.action_name)
    self.num_card_actions = len(self.card_action_name)
    self.truco_idx = self.num_card_actions + 2
    self.hist_abstraction = history_abstraction

  # ---- deck ----
  def deck(self):
    if self.full_deck:
      # Full Truco Goiano — 27 cards (abstract weight-letters, matching card_weight):
      # 4 manilhas (Zap Z, Copas H, Espadilha S, Ouros D) + 4x Rei(K) + 4x Dama(Q)
      # + 4x Valete(J) + 4x '3' + 4x '2' + 3x Ás(A). (A-espadilha IS the S manilha,
      # so only 3 regular aces.) = 4+4+4+4+4+4+3 = 27.
      return (['Z', 'H', 'S', 'D'] + 4 * ['3'] + 4 * ['2'] + 3 * ['A']
              + 4 * ['K'] + 4 * ['Q'] + 4 * ['J'])
    # Reduced SimpleTruco deck: 2 unique manilhas + 3 ranks x4 = 14 tokens.
    return ['Z', 'D'] + 4 * ['3', 'K', 'J']

  def num_cards_to_deal(self):
    # shape (2 teams, 2 players, num_card_actions)
    return 2 * 2 * self.num_card_actions

  def initial_state_from_hands(self, hands):
    """Build the post-deal state dict (replaces the tail of Victor's draw)."""
    hands = np.array(hands).reshape(2, 2, self.num_card_actions)
    hands = np.sort(hands, kind='stable')
    return {
        'hands': hands,
        'hist': '',
        'team': 0,
        'position': 0,
        'pot': 1,
        'winner': -1,
        'score': np.zeros((2,)),
        'last_bet': -np.ones((3,), dtype=int),
        'tie': False,
    }

  def payoff(self, state):
    hist = state['hist']
    team = state['team']
    pot = state['pot']
    score = state['score']

    if len(hist) > 0:
      if hist[-1] == 'p':
        return pot

      if hist[-1] == '&':
        num_rounds = hist.count('&')

        if num_rounds > 1 or self.num_card_actions == 1:
          if score[0] == score[1]:
            if num_rounds < self.num_card_actions:
              return None
            else:
              return 0
          else:
            sign = (-1.) ** (abs(score.argmax() - team))
            return int(sign * pot)

    return None

  def get_observation(self, state):
    team = state['team']
    return {
        'team_hand': state['hands'][team],  # shape (2 players, num_cards)
        'hist': state['hist'],
        'team': team,
        'position': state['position'],
        'pot': state['pot'],
        'last_bet': state['last_bet'],
        'winner': state['winner'],
        'score': state['score'],
    }

  def get_infoset(self, observation):
    team_hand = observation['team_hand']
    hist = observation['hist']
    current_winner = observation['winner']
    pot = observation['pot']
    last_bet = observation['last_bet']

    team_hand_str = '|'.join([''.join(player_hand) for player_hand in team_hand])

    last_bet_str = ''
    if last_bet[0] >= 0:
      last_bet_str = str(last_bet[0]) + ',' + str(last_bet[1])
      if last_bet[2] >= 0:
        last_bet_str += ',' + str(last_bet[2])

    infoset = f'W:{current_winner % 2}|P:{pot}#{team_hand_str}#{hist}#B:{last_bet_str}'
    return infoset

  def get_legal_actions(self, observation):
    team_hand = observation['team_hand']
    team = observation['team']
    position = observation['position']
    last_bet = observation['last_bet']

    player = position // 2
    legal_actions = np.zeros((self.num_actions,), dtype='bool')

    if team == position % 2:
      full_spots = team_hand[player] != '.'
      legal_actions[:self.num_card_actions] = full_spots
    else:
      legal_actions[self.num_card_actions:self.truco_idx] = True

    if len(self.bet_action_name) > 2:
      if last_bet[0] < 0:
        legal_actions[self.truco_idx] = True
      else:
        if team != last_bet[0]:
          if last_bet[1] < self.bet_action_name[-1]:
            legal_actions[last_bet[1] // 3 + self.truco_idx] = True

    return legal_actions

  def get_card_result(self, card, round_str):
    if round_str == '':
      return 'win'
    card_strength = self.card_weight[card]
    max_card = np.max([self.card_weight[c] for c in round_str])
    if card_strength > max_card:
      return 'win'
    elif card_strength == max_card:
      return 'tie'
    else:
      return 'lose'

  def get_next_state(self, state, a):
    hands = state['hands'].copy()
    hist = state['hist']
    team = state['team']
    position = state['position']
    pot = state['pot']
    winner = state['winner']
    score = state['score'].copy()
    last_bet = state['last_bet'].copy()
    tie = state['tie']

    player = position // 2

    if a < self.num_card_actions:
      if last_bet[1] > 0:
        if last_bet[2] < 0:  # playing a card to call the last bet
          pot = last_bet[1]
          last_bet[2] = team

      card = hands[team, player, a]
      hands[team, player, a] = '.'
      hands = np.sort(hands, kind='stable')

      last_round = hist.split('&')[-1]
      current_result = self.get_card_result(card, last_round)

      if current_result == 'win':
        winner = position
        tie = False
      elif current_result == 'tie' and winner != team:
        winner = -1
        tie = True

      hist += card

      if self.hist_abstraction:
        ordered_hist = [''.join(np.sort(list(rnd), kind='stable'))
                        for rnd in hist.split('&')]
      else:
        ordered_hist = [''.join(rnd) for rnd in hist.split('&')]

      hist = ''.join([rnd + '&' if len(rnd) == 4 else rnd
                      for rnd in ordered_hist])

      position = (position + 1) % 4

      if hist[-1] == '&':
        position = winner
        if tie:
          score[(winner + 1) % 2] += 1
        score[winner % 2] += 1
        winner = -1
        tie = False
      team = position % 2
    else:
      a_name = self.action_name[a]
      if a_name == 'c':
        assert last_bet[1] >= 0
        pot = last_bet[1]
        last_bet[2] = team

      if a_name == 'p':
        hist += a_name

      if a_name in self.action_name[self.truco_idx:]:
        last_bet[0] = team
        last_bet[1] = a_name
        last_bet[2] = -1

      team = (team + 1) % 2

    return {
        'hands': hands,
        'hist': hist,
        'team': team,
        'position': position,
        'pot': pot,
        'winner': winner,
        'score': score,
        'last_bet': last_bet,
        'tie': tie,
    }


# --------------------------------------------------------------------------
# OpenSpiel wrapper
# --------------------------------------------------------------------------
# Parameters use unambiguous scalar types (ints + bool) so they round-trip
# cleanly through pyspiel's state-cloning serialization. They map onto Victor's
# configuration space exactly:
#   num_card_slots  -> num_card_actions (cards dealt per seat). Victor's
#                      card_options=['j'] == 2 slots. Default 2.
#   num_bet_levels  -> how many of [3,6,9,12] raise levels are available.
#                      Victor's bet_options=[3] == 1 level. 0 = no betting.
#   history_abstraction -> sort cards within a round (Victor's NH vs WH).
# Default = Victor's "config final" (thesis 4.1): 2 slots, 1 bet level, no hist abs.
_BET_LADDER = [3, 6, 9, 12]
_SLOT_LABELS = list("jklmnopqrstuvwxyz")  # arbitrary labels; logic uses deck cards


def _parse_params(params):
  num_card_slots = int(params.get("num_card_slots", 2))
  num_bet_levels = int(params.get("num_bet_levels", 1))
  hist_abs = bool(params.get("history_abstraction", False))
  full_deck = bool(params.get("full_deck", False))
  # num_card_actions = len(['i'] + card_options) = 1 + len(card_options)
  card_options = _SLOT_LABELS[:max(num_card_slots - 1, 0)]
  bet_options = _BET_LADDER[:num_bet_levels]
  return card_options, bet_options, hist_abs, full_deck


def _make_game_type():
  return pyspiel.GameType(
      short_name="python_simple_truco",
      long_name="Python SimpleTruco (Victor Ribeiro, UFG)",
      dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
      chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
      information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
      utility=pyspiel.GameType.Utility.ZERO_SUM,
      reward_model=pyspiel.GameType.RewardModel.TERMINAL,
      max_num_players=2,
      min_num_players=2,
      provides_information_state_string=True,
      provides_information_state_tensor=True,
      provides_observation_string=True,
      provides_observation_tensor=True,
      provides_factored_observation_string=False,
      parameter_specification={
          "num_card_slots": 2,
          "num_bet_levels": 1,
          "history_abstraction": False,
          "full_deck": False,
      })


_GAME_TYPE = _make_game_type()


class SimpleTrucoGame(pyspiel.Game):
  """OpenSpiel Game wrapper for SimpleTruco."""

  def __init__(self, params=None):
    params = params or dict()
    card_options, bet_options, hist_abs, full_deck = _parse_params(params)
    self._build_rules(card_options, bet_options, hist_abs, full_deck)

    max_bet = max(bet_options) if bet_options else 1
    max_bet = max(max_bet, 1)
    nc = self.rules.num_card_actions
    # generous upper bound on move count (deal + cards + betting interludes)
    max_len = self.n_deal + 4 * nc + 8 * (len(bet_options) + 1) + 8

    game_info = pyspiel.GameInfo(
        num_distinct_actions=self.rules.num_actions,
        max_chance_outcomes=len(self.card_types),
        num_players=2,
        min_utility=-float(max_bet),
        max_utility=float(max_bet),
        utility_sum=0.0,
        max_game_length=max_len)
    super().__init__(_GAME_TYPE, game_info, params)

  def _build_rules(self, card_options, bet_options, hist_abs, full_deck=False):
    self.rules = SimpleTrucoRules(hist_abs, bet_options, card_options, full_deck)
    self.card_types = sorted(set(self.rules.deck()))  # chance outcomes
    self.n_deal = self.rules.num_cards_to_deal()

  def _ensure_rules(self):
    # When the game is unpickled (e.g. inside a checkpointed solver), pyspiel
    # rebuilds the C++ object WITHOUT running __init__, so the python attrs are
    # missing. Rebuild them lazily from the (restored) parameters.
    if not hasattr(self, "rules"):
      self._build_rules(*_parse_params(dict(self.get_parameters())))

  def new_initial_state(self):
    self._ensure_rules()
    return SimpleTrucoState(self)

  def make_py_observer(self, iig_obs_type=None, params=None):
    self._ensure_rules()
    return SimpleTrucoObserver(self.rules, self.rules.num_card_actions)


class SimpleTrucoState(pyspiel.State):
  """OpenSpiel State for SimpleTruco."""

  def __init__(self, game):
    super().__init__(game)
    # Cache config as plain attributes: pyspiel's state-clone (deepcopy) does
    # NOT re-run Game.__init__, so we must not read python attrs off the game
    # object later. Plain python attrs on the state are deep-copied correctly.
    self.rules = game.rules
    self._card_types = list(game.card_types)
    self._n_deal = game.n_deal
    self._dealt = []            # list of card-type chars dealt so far
    self._deck_counts = {}      # remaining multiset
    for c in self.rules.deck():
      self._deck_counts[c] = self._deck_counts.get(c, 0) + 1
    self._state = None          # Victor-style state dict (after deal)
    self._game_over = False

  # ---- dealing phase ----
  def _is_dealing(self):
    return len(self._dealt) < self._n_deal

  def current_player(self):
    if self._game_over:
      return pyspiel.PlayerId.TERMINAL
    if self._is_dealing():
      return pyspiel.PlayerId.CHANCE
    return int(self._state['team'])

  def chance_outcomes(self):
    assert self.is_chance_node()
    total = sum(self._deck_counts[c] for c in self._card_types)
    outcomes = []
    for i, c in enumerate(self._card_types):
      cnt = self._deck_counts[c]
      if cnt > 0:
        outcomes.append((i, cnt / total))
    return outcomes

  def _legal_actions(self, player):
    assert player >= 0
    obs = self.rules.get_observation(self._state)
    legal = self.rules.get_legal_actions(obs)
    return [a for a in range(self.rules.num_actions) if legal[a]]

  def _apply_action(self, action):
    if self.is_chance_node():
      card = self._card_types[action]
      self._deck_counts[card] -= 1
      self._dealt.append(card)
      if not self._is_dealing():
        # deal complete -> build Victor's initial state
        self._state = self.rules.initial_state_from_hands(self._dealt)
      return
    # player action
    self._state = self.rules.get_next_state(self._state, action)
    if self.rules.payoff(self._state) is not None:
      self._game_over = True

  def _action_to_string(self, player, action):
    if player == pyspiel.PlayerId.CHANCE:
      return f"Deal:{self._card_types[action]}"
    return f"a{action}:{self.rules.action_name[action]}"

  def is_terminal(self):
    return self._game_over

  def returns(self):
    if not self._game_over:
      return [0.0, 0.0]
    val = self.rules.payoff(self._state)  # relative to current team
    team = int(self._state['team'])
    r = [0.0, 0.0]
    r[team] = float(val)
    r[1 - team] = -float(val)
    return r

  def information_state_string(self, player=None):
    if player is None:
      player = self.current_player()
    return self._info_string_for(player)

  def observation_string(self, player=None):
    if player is None:
      player = self.current_player()
    return self._info_string_for(player)

  def _info_string_for(self, player):
    # Build the infoset string from `player`'s perspective (their hand + public).
    st = self._state
    obs = {
        'team_hand': st['hands'][player],  # shape (2 players, num_cards)
        'hist': st['hist'],
        'team': player,
        'position': st['position'],
        'pot': st['pot'],
        'last_bet': st['last_bet'],
        'winner': st['winner'],
        'score': st['score'],
    }
    return self.rules.get_infoset(obs)

  def __str__(self):
    if self._is_dealing():
      return f"DEALING:{''.join(self._dealt)}"
    st = self._state
    hands = '/'.join('|'.join(''.join(p) for p in st['hands'][t]) for t in range(2))
    return f"H[{hands}] hist={st['hist']} team={st['team']} pos={st['position']} pot={st['pot']} score={st['score'].tolist()}"


# Fixed symbol vocabulary for tensor encoding ('.' = empty/played slot).
_SYMS = ['.', 'J', 'Q', 'K', 'A', '2', '3', 'D', 'S', 'H', 'Z']
_SYM_IDX = {c: i for i, c in enumerate(_SYMS)}
_NS = len(_SYMS)


class SimpleTrucoObserver:
  """Observer providing the information-state STRING (Victor's infoset) and a
  fixed-size TENSOR encoding of the same information, for neural algorithms.

  Tensor pieces (from the acting player's perspective):
    hand     2 seats x num_card_slots slots x one-hot(_NS)
    hist     num_card_slots rounds x count-vector(_NS)
    fold     1   (number of folds seen in history)
    pot      1   (pot / 12)
    lb_team  3   one-hot of last_bet[0] in {-1,0,1}
    lb_val   1   (last bet value / 12)
    lb_call  3   one-hot of last_bet[2] in {-1,0,1}
    position 4   one-hot of seat to act
    team     2   one-hot of the observing team
    winner   3   one-hot {team0-winning, team1-winning, none}
    score    2   (rounds won per team / num_card_slots)
  """

  def __init__(self, rules, num_card_slots):
    self.rules = rules
    self.nc = num_card_slots
    nc = num_card_slots
    pieces = [
        ("hand", 2 * nc * _NS, (2, nc, _NS)),
        ("hist", nc * _NS, (nc, _NS)),
        ("fold", 1, (1,)),
        ("pot", 1, (1,)),
        ("lb_team", 3, (3,)),
        ("lb_val", 1, (1,)),
        ("lb_call", 3, (3,)),
        ("position", 4, (4,)),
        ("team", 2, (2,)),
        ("winner", 3, (3,)),
        ("score", 2, (2,)),
    ]
    total = sum(sz for _, sz, _ in pieces)
    self.tensor = np.zeros(total, np.float32)
    self.dict = {}
    idx = 0
    for name, sz, shape in pieces:
      self.dict[name] = self.tensor[idx:idx + sz].reshape(shape)
      idx += sz

  def set_from(self, state, player):
    self.tensor.fill(0)
    st = getattr(state, "_state", None)
    if st is None:
      return  # dealing phase; nothing to encode yet
    d = self.dict
    nc = self.nc

    hand = st["hands"][player]  # (2 seats, nc)
    for s in range(2):
      for k in range(nc):
        j = _SYM_IDX.get(str(hand[s][k]))
        if j is not None:
          d["hand"][s, k, j] = 1.0

    folds = 0
    for r, rd in enumerate(st["hist"].split("&")[:nc]):
      for ch in rd:
        if ch == "p":
          folds += 1
          continue
        j = _SYM_IDX.get(ch)
        if j is not None:
          d["hist"][r, j] += 1.0
    d["fold"][0] = folds

    d["pot"][0] = st["pot"] / 12.0
    lb = st["last_bet"]
    d["lb_team"][int(lb[0]) + 1] = 1.0
    d["lb_val"][0] = (max(int(lb[1]), 0)) / 12.0
    d["lb_call"][int(lb[2]) + 1] = 1.0
    d["position"][int(st["position"]) % 4] = 1.0
    d["team"][int(player)] = 1.0
    w = int(st["winner"])
    d["winner"][2 if w < 0 else (w % 2)] = 1.0
    d["score"][0] = st["score"][0] / nc
    d["score"][1] = st["score"][1] / nc

  def string_from(self, state, player):
    return state._info_string_for(player)


pyspiel.register_game(_GAME_TYPE, SimpleTrucoGame)
