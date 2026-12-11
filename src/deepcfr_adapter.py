#!/usr/bin/env python3
"""Adapter: the July Deep CFR net (trained in Victor's legacy simple_truco
engine, 119-dim tensor, 9 legacy actions) as a policy over VecTruco states.
Translates each vec state into the legacy observer tensor and maps the 9
legacy actions onto the 16 vec actions. Approximations are the legacy
engine's own conventions (score counts ties for both teams; 'winner' is the
current-round leader-so-far; hands are '.'-padded string-sorted slots).
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from truco_vec import RANKS, A_FOLD, A_CALL, A_CARD0, A_BET0, N_ACT, LADDER

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CKPT = os.path.join(REPO_ROOT, "checkpoints", "deepcfr.pt")

SYMS = ['.', 'J', 'Q', 'K', 'A', '2', '3', 'D', 'S', 'H', 'Z']          # legacy one-hot vocab
RANK_TO_SYM = torch.tensor([SYMS.index(r) for r in RANKS])            # vec rank id -> sym id
# legacy slot order: np.sort of chars -> '.' first, then string order of the rank chars
STR_ORDER = sorted(range(10), key=lambda r: RANKS[r])                 # rank ids in string order


class _SonnetLinear(nn.Module):
  """Pure-PyTorch drop-in matching open_spiel.python.pytorch.deep_cfr.SonnetLinear."""

  def __init__(self, in_size, out_size, activate_relu=True):
    super().__init__()
    self._activate_relu = activate_relu
    self._weight = nn.Parameter(torch.empty(out_size, in_size))
    self._bias = nn.Parameter(torch.zeros(out_size))

  def forward(self, tensor):
    y = F.linear(tensor, self._weight, self._bias)
    return F.relu(y) if self._activate_relu else y


class _FallbackMLP(nn.Module):
  """Pure-PyTorch drop-in matching open_spiel.python.pytorch.deep_cfr.MLP."""

  def __init__(self, input_size, hidden_sizes, output_size, activate_final=False):
    super().__init__()
    layers = []
    for size in hidden_sizes:
      layers.append(_SonnetLinear(input_size, size, activate_relu=True))
      input_size = size
    layers.append(_SonnetLinear(input_size, output_size, activate_relu=activate_final))
    self.model = nn.ModuleList(layers)

  def forward(self, x):
    for layer in self.model:
      x = layer(x)
    return x


def _build_mlp(input_size, layers, num_actions):
  try:
    from open_spiel.python.pytorch import deep_cfr
    return deep_cfr.MLP(input_size, layers, num_actions)
  except ImportError:
    return _FallbackMLP(input_size, layers, num_actions)


class DeepCFRPolicy:
  name = "deepcfr"

  def __init__(self, path=DEFAULT_CKPT, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    self.net = _build_mlp(ck["input_size"], ck["layers"], ck["num_actions"]).to(device)
    self.net.load_state_dict(ck["state_dict"]); self.net.eval()
    self.dev = torch.device(device)
    self.r2s = RANK_TO_SYM.to(self.dev)
    self.str_order = torch.tensor(STR_ORDER, device=self.dev)
    assert ck["num_actions"] == 9 and ck["input_size"] == 119

  def _hand_slots(self, counts):
    """counts (M,10) -> (M,3) sym ids in legacy slot layout ('.'-padded front)."""
    M = counts.shape[0]
    # expand counts into a list of rank ids in string order, right-aligned in 3 slots
    order = counts[:, self.str_order]                                   # (M,10) counts in string order
    total = order.sum(1)                                                # cards left (<=3)
    csum = order.cumsum(1)                                              # (M,10)
    slots = torch.zeros(M, 3, dtype=torch.long, device=self.dev)        # sym 0 = '.'
    for k in range(3):                                                  # k-th card (string order)
      pos = (csum > k).float().argmax(1)                                # index in string order
      has = total > k
      rank = self.str_order[pos]
      slot = 3 - total + k                                              # right-align
      slot = slot.clamp(0, 2)
      slots[has, slot[has]] = self.r2s[rank[has]]
    return slots

  @torch.no_grad()
  def encode(self, env):
    n, dev = env.n, self.dev
    ar = torch.arange(n, device=dev)
    me = env.to_act
    x = torch.zeros(n, 119, device=dev)
    # hand: 2 seats x 3 slots x 11
    hA = self._hand_slots(env.hands[ar, me]); hB = self._hand_slots(env.hands[ar, (me + 2) % 4])
    oh = lambda idx: F.one_hot(idx, 11).float()
    x[:, 0:33] = oh(hA).view(n, 33); x[:, 33:66] = oh(hB).view(n, 33)
    # hist: 3 rounds x 11 count vectors (completed rounds + current partial)
    hist = torch.zeros(n, 3, 11, device=dev)
    for k in range(3):
      valid = env.n_rounds > k
      cards = env.rounds[:, k]                                          # (n,4) rank ids or -1
      for i in range(4):
        c = cards[:, i]; ok = valid & (c >= 0)
        hist[ar[ok], k, self.r2s[c[ok]]] += 1
    cur_k = env.n_rounds.clamp(max=2)
    for i in range(4):
      ok = env.cur_len > i
      c = env.cur[:, i]
      hist[ar[ok], cur_k[ok], self.r2s[c[ok].clamp(min=0)]] += 1
    x[:, 66:99] = hist.view(n, 33)
    x[:, 99] = 0.0                                                      # folds seen (never mid-deal)
    x[:, 100] = env.pot.float() / 12.0
    lb_team = env.bet_owner                                             # -1 none
    x[ar, 101 + lb_team + 1] = 1.0
    ladder = torch.tensor(LADDER, device=dev)
    x[:, 104] = torch.where(env.bet_idx >= 0, ladder[env.bet_idx.clamp(min=0)].float(), torch.zeros(n, device=dev)) / 12.0
    lb_call = torch.where(env.bet_idx < 0, torch.full_like(me, -1),
                          torch.where(env.pending, torch.full_like(me, -1), 1 - env.bet_owner))
    x[ar, 105 + lb_call + 1] = 1.0
    x[ar, 108 + env.card_seat()] = 1.0
    x[ar, 112 + me] = 1.0
    # winner of the current round so far: seat of the first top card, -1 on a team tie / empty
    cur = env.cur
    best = cur.max(1).values
    holders = (cur == best[:, None]) & (cur >= 0)
    pos_team = ((env.leader[:, None] + torch.arange(4, device=dev)[None, :]) % 4) % 2
    t0 = (holders & (pos_team == 0)).any(1); t1 = (holders & (pos_team == 1)).any(1)
    first = holders.int().argmax(1)
    wseat = (env.leader + first) % 4
    none = (env.cur_len == 0) | (t0 & t1)
    widx = torch.where(none, torch.full_like(me, 2), wseat % 2)
    x[ar, 114 + widx] = 1.0
    x[:, 117] = (env.wins[:, 0] + env.n_ties).float() / 3.0
    x[:, 118] = (env.wins[:, 1] + env.n_ties).float() / 3.0
    return x, hA

  @torch.no_grad()
  def probs(self, env, mask):
    x, hA = self.encode(env)
    logits = self.net(x)                                                # (n,9): slots 0..2, c, p, 3,6,9,12
    p9 = F.softmax(logits, dim=-1)
    n = env.n; dev = self.dev; ar = torch.arange(n, device=dev)
    out = torch.zeros(n, N_ACT, device=dev)
    # card slots -> rank actions (the acting seat's hand; slot layout from its own hand)
    me = env.to_act
    seat_is_A = (env.card_seat() == me)
    hseat = torch.where(seat_is_A[:, None], hA, self._hand_slots(env.hands[ar, (me + 2) % 4]))
    for k in range(3):
      sym = hseat[:, k]
      has = sym > 0
      rank = torch.zeros_like(sym)
      for r in range(10):
        rank[sym == self.r2s[r]] = r
      out[ar[has], A_CARD0 + rank[has]] += p9[has, k]
    out[:, A_CALL] += p9[:, 3]
    out[:, A_FOLD] += p9[:, 4]
    for lvl in range(4):
      out[:, A_BET0 + lvl] += p9[:, 5 + lvl]
    out = out * mask
    s = out.sum(1, keepdim=True)
    uni = mask.float() / mask.float().sum(1, keepdim=True).clamp(min=1)
    return torch.where(s > 0, out / s.clamp(min=1e-12), uni)
