import numpy as np
from collections import OrderedDict

# ===== notebook cell 1 =====
class Node:
    def __init__(self, infoset, legal_actions):
        self.infoset = infoset
        self.regret_sum = np.zeros_like(legal_actions, dtype='float')
        self.strategy_sum = np.zeros_like(legal_actions, dtype='float')
        self.count = 0
        self.legal_actions = legal_actions

    def get_strategy(self, realization_weight):
        strategy = np.zeros_like(self.strategy_sum)
        pos_regret_sum = (self.regret_sum > 0) & (self.legal_actions)
        strategy[pos_regret_sum] = self.regret_sum[pos_regret_sum]
        normalizing_sum = strategy.sum()
        if normalizing_sum > 0:
            strategy = strategy/normalizing_sum
        else:
            strategy[self.legal_actions] += 1./sum(self.legal_actions)
        self.strategy_sum += realization_weight*strategy
        return strategy

    def get_avg_strategy(self):
        normalizing_sum = self.strategy_sum.sum()
        if normalizing_sum > 0:
            return self.strategy_sum/normalizing_sum
        self.strategy_sum[self.legal_actions] += 1./sum(self.legal_actions)
        return self.strategy_sum

    def __repr__(self):
        f_avg_strategy = [((100*s)//1)/100. for s in self.get_avg_strategy()]
        return f'{f_avg_strategy}, {self.count}'

# ===== notebook cell 3 =====
class SimpleTruco:
    def __init__(self,  history_abstraction, bet_options=[3, 6, 9, 12], card_options=['j', 'k']):
        self.card_action_name = ['i'] + card_options
        self.bet_action_name = ['c', 'p'] + bet_options
        self.action_name = self.card_action_name + self.bet_action_name

        self.card_weight = {
            'J': 1,
            'Q': 2,
            'K': 3,
            'A': 4,
            '2': 5,
            '3': 6,
            'D': 7,
            'S': 8,
            'H': 9,
            'Z': 10
        }

        self.num_actions = len(self.action_name)
        self.num_card_actions = len(self.card_action_name)
        self.truco_idx = self.num_card_actions + 2
        self.hist_abstraction = history_abstraction


    def draw(self):
        cards = np.array(['Z', 'D'] + 4*['3', 'K', 'J'])
        hands = np.random.choice(
            cards,
            replace=False,
            size=(2, 2, self.num_card_actions)
        )

        hands = np.sort(hands, kind='stable')

        initial_state = {
            'hands': hands,
            'hist': '',
            'team': 0, # 0 or 1 -> team that can play an action
            'position': 0, # 0, 1, 2 or 3 -> position of player that can play a card
            'pot': 1,
            'winner': -1,
            'score': np.zeros((2,)),
            'last_bet': -np.ones((3,), dtype=int), # (last bet team, current bet, last call team)
            'tie': False,
        }

        return initial_state

    def payoff(self, state):
        hands = state['hands']
        hist = state['hist']
        team = state['team']
        position = state['position']
        pot = state['pot']
        winner = state['winner']
        score = state['score']
        last_bet = state['last_bet']
        tie = state['tie']

        if len(hist) > 0:
            if hist[-1] == 'p':
                return pot

            if hist[-1] == '&':
                num_rounds = hist.count('&')

                if num_rounds > 1 or self.num_card_actions == 1:
                    most_rounds_won = score.max()

                    if score[0] == score[1]:
                        if num_rounds < self.num_card_actions:
                            return None
                        else:
                            return 0
                    else:
                         sign = (-1.)**(abs(score.argmax() - team))
                         return int(sign*pot)

        return None

    def get_observation(self, state):
        hist = state['hist']
        team = state['team']

        observation = {
            'team_hand': state['hands'][team].squeeze(),
            'hist': hist,
            'team': team,
            'position': state['position'],
            'pot': state['pot'],
            'last_bet': state['last_bet'],
            'winner': state['winner'],
            'score': state['score']
        }

        return observation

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

        # team_hand_str + '#' + hist + '#' + last_bet_str
        infoset = f'W:{current_winner%2}|P:{pot}#{team_hand_str}#{hist}#B:{last_bet_str}'
        return infoset

    def get_legal_actions(self, observation):
        team_hand = observation['team_hand']
        hist = observation['hist']
        team = observation['team']
        position = observation['position']
        pot = observation['pot']
        last_bet = observation['last_bet']

        player = position//2
        legal_actions = np.zeros((self.num_actions,), dtype='bool')

        if team == position%2:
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
                        legal_actions[last_bet[1]//3 + self.truco_idx] = True

        return legal_actions

    def get_card_result(self, card, round_str):
        if round_str == '':
            return 'win'

        card_strength = self.card_weight[card]
        max_card = np.max([self.card_weight[card] for card in round_str])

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

        player = position//2

        if a < self.num_card_actions: # self.action_name[a] in self.card_action_name
            if last_bet[1] > 0:
                if last_bet[2] < 0: # playing a card to call the last bet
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
                ordered_hist = [''.join(np.sort(list(round), kind='stable')) for round in hist.split('&')]
            else:
                ordered_hist = [''.join((round)) for round in hist.split('&')]

            hist = ''.join([round+'&' if len(round) == 4 else round for round in ordered_hist])

            position = (position + 1)%4

            if hist[-1] == '&':
                position = winner

                if tie:
                    score[(winner + 1)%2] += 1

                score[winner%2] += 1
                winner = -1
                tie = False
            team = position%2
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

            team = (team + 1)%2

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

# ===== notebook cell 4 =====
class RunCFR:
    def __init__(self, GAME):
        self.GAME = GAME
        self.node_dict = OrderedDict()
        self.util_hist = []

    def cfr(self, state, p0, p1):
        GAME = self.GAME
        node_util = GAME.payoff(state)

        if node_util is not None:
            return node_util

        node_util = 0.

        observation = GAME.get_observation(state)
        infoset = GAME.get_infoset(observation)

        if infoset not in self.node_dict:
            legal_actions = GAME.get_legal_actions(observation)
            self.node_dict[infoset] = Node(infoset, legal_actions)

        current_node = self.node_dict[infoset]

        team = state['team']
        realization_weight = p0 if team == 0 else p1
        strategy = current_node.get_strategy(realization_weight)
        # print(state)
        assert abs(sum(strategy) - 1.) < 1e-5
        util = np.zeros_like(strategy)
        for a in range(GAME.num_actions):
            if current_node.legal_actions[a]:
                next_state = GAME.get_next_state(state, a)
                sign = (-1)**(abs(next_state['team'] - team))
                util[a] = sign*self.cfr(next_state, p0*strategy[a], p1) if team == 0 else sign*self.cfr(next_state, p0, p1*strategy[a])
                node_util += strategy[a]*util[a]

        regret = util - node_util
        p_opponent = p1 if team == 0 else p0
        current_node.regret_sum += p_opponent*regret
        current_node.count += 1

        return node_util

# ===== notebook cell 5 =====
def train(run, iterations):
    for i in range(iterations):
        state = run.GAME.draw()
        run.util_hist += [run.cfr(state, 1, 1)]
    return run

