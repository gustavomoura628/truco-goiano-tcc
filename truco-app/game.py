"""A Room = 4 seats (human / bot / empty) around one VecTruco(n=1) deal at a time.
Teams are seat % 2 (partners sit across). Bot seats on a team share one policy — the engine's
team is one agent that sees both hands. Deals are independent (points accumulate in a tally)."""
import asyncio, json, random, time, uuid
import torch
import bots, db
from truco_vec import VecTruco, N_ACT, A_FOLD, A_CALL, A_CARD0, A_BET0, RANKS, LADDER

SUITS = {'J': "shdc", 'Q': "shdc", 'K': "shdc", 'A': "dhc", '2': "shdc", '3': "shdc",
         'D': "d", 'S': "s", 'H': "h", 'Z': "c"}
FACE = {'J': 'j', 'Q': 'q', 'K': 'k', 'A': 'a', '2': '2', '3': '3', 'D': '7', 'S': 'a', 'H': '7', 'Z': '4'}
NAME = {'D': 'Ouros', 'S': 'Espadilha', 'H': 'Copas', 'Z': 'Zap'}
SUIT_GLYPH = {'s': '♠', 'h': '♥', 'd': '♦', 'c': '♣'}
SHOUT = {3: "TRUCO!", 6: "SEIS!", 9: "NOVE!", 12: "DOZE!"}
TEAM_NAME = ["Time azul", "Time laranja"]
DEFAULT_SETTINGS = dict(reveal=False, partner=False, bot_delay=1.0, probs=False, coach=None, live=False, auto_next=6.0)

def card_str(c):
  return f"{FACE[c['sym']].upper() if c['sym'] not in NAME else NAME[c['sym']]}{'' if c['sym'] in NAME else SUIT_GLYPH[c['suit']]}"

class Seat:
  def __init__(self, i):
    self.i, self.kind, self.name, self.token = i, "empty", "", None
    self.connected = 0
  def public(self, room):
    return dict(seat=self.i, kind=self.kind, name=self.display(room), connected=self.connected > 0,
                policy=room.team_policy[self.i % 2] if self.kind == "bot" else None,
                thinking=room.thinking == self.i, n_cards=room.n_cards(self.i))
  def display(self, room):
    if self.kind == "bot":
      return f"{bots.ROSTER[room.team_policy[self.i % 2]][0]} {'AB'[self.i // 2]}"
    return self.name or ("—" if self.kind == "empty" else f"Jogador {self.i + 1}")

class Room:
  def __init__(self, code, on_change):
    self.code, self.on_change = code, on_change
    self.seats = [Seat(i) for i in range(4)]
    self.team_policy = ["ppo_base", "ppo_base"]
    self.settings = dict(DEFAULT_SETTINGS)
    self.host_token = None
    self.phase = "lobby"
    self.tally = [0, 0]
    self.deal_no = 0
    self.env = None; self.cards = [[] for _ in range(4)]
    self.tricks, self.current, self.last_trick = [], [], None
    self.events = []
    self.result = None
    self.gid = None; self.ply = 0
    self.version = 0
    self.thinking = None
    self._task = None
    self.coach_last = {}
    self.last_active = time.time()
    self.hold_until = 0.0
    self._live = (-1, None)

  # ---- helpers ------------------------------------------------------------
  def team_of(self, seat): return seat % 2
  def humans(self): return [s for s in self.seats if s.kind == "human"]
  def seat_by_token(self, tok):
    return next((s for s in self.seats if s.token == tok and s.kind == "human"), None)
  def n_cards(self, i):
    return sum(1 for c in self.cards[i] if not c["played"]) if self.env is not None else 0
  def is_host(self, tok): return tok == self.host_token
  def touch(self):
    self.version += 1; self.last_active = time.time(); self.on_change(self)
  def event(self, text, kind="info", seat=None, probs=None):
    self.events.append(dict(t=text, k=kind, v=self.version, seat=seat, r=len(self.tricks), probs=probs))
    self.events = self.events[-60:]

  # engine scalars
  def e(self, f): return int(getattr(self.env, f)[0])
  def card_seat(self): return (self.e("leader") + self.e("cur_len")) % 4
  def to_act(self): return self.e("to_act")
  def pending(self): return bool(self.env.pending[0])
  def legal(self): return self.env.legal_mask()[0]
  def decision_seat(self):
    cs = self.card_seat()
    return cs if cs % 2 == self.to_act() else (cs + 1) % 4
  def bet_value(self):  # value on offer if a bet is pending, else the pot
    return LADDER[self.e("bet_idx")] if self.pending() else self.e("pot")
  def next_raise(self):
    nxt = self.e("bet_idx") + 1
    return LADDER[nxt] if nxt < 4 else None

  # ---- lobby -------------------------------------------------------------
  def sit(self, seat_i, token, name):
    s = self.seats[seat_i]
    if s.kind == "human" and s.token != token: return "Cadeira ocupada"
    prev = self.seat_by_token(token)
    if prev and prev.i != seat_i:
      prev.kind, prev.token, prev.name, conn = "empty", None, "", prev.connected; prev.connected = 0
      s.connected = conn
    s.kind, s.token, s.name = "human", token, (name or "").strip()[:16]
    if self.host_token is None or not self.seat_by_token(self.host_token): self.host_token = token
    if self.phase == "playing": self.thinking = None; self.schedule()
    self.touch()
  def stand(self, token):
    s = self.seat_by_token(token)
    if s: s.kind, s.token, s.name = "empty", None, ""
    if self.host_token == token:
      h = self.humans(); self.host_token = h[0].token if h else None
    self.touch()
  def set_kind(self, seat_i, kind):
    s = self.seats[seat_i]
    if s.kind == "human" and s.connected: return "Tem alguém sentado aí"
    s.kind, s.token, s.name = kind, None, ""
    if self.host_token and not self.seat_by_token(self.host_token):
      h = self.humans(); self.host_token = h[0].token if h else None
    if self.phase == "playing": self.schedule()
    self.touch()
  def set_policy(self, team, pid):
    if pid in bots.ROSTER: self.team_policy[team] = pid; self.touch()
  def patch_settings(self, patch):
    for k, v in patch.items():
      if k not in DEFAULT_SETTINGS: continue
      if k == "bot_delay": v = max(0.0, min(5.0, float(v)))
      if k == "auto_next": v = max(2.0, min(30.0, float(v)))
      if k == "coach": v = v if v in bots.ROSTER else None
      self.settings[k] = v
    if "reveal" in patch and self.gid: self.event("Cartas dos bots reveladas" if patch["reveal"] else "Cartas dos bots escondidas", "meta")
    self.touch()

  # ---- deal ----------------------------------------------------------------
  def start_deal(self):
    for s in self.seats:
      if s.kind == "empty": s.kind = "bot"
    self.env = VecTruco(1, device="cpu"); self.env.reset()
    self.deal_no += 1
    lead = (self.deal_no - 1) % 4
    self.env.leader[0] = lead; self.env.to_act[0] = lead % 2
    deal = self.env.hands[0]  # (4,10) counts
    self.cards = []
    for seat in range(4):
      hand = []
      for r in range(10):
        for _ in range(int(deal[seat, r])):
          hand.append(dict(sym=RANKS[r], rank=r, played=False))
      # cosmetic suits: distinct within a seat for equal ranks
      by = {}
      for c in hand: by.setdefault(c["sym"], []).append(c)
      for sym, cs in by.items():
        pool = random.sample(SUITS[sym], len(cs)) if len(SUITS[sym]) >= len(cs) else [random.choice(SUITS[sym]) for _ in cs]
        for c, su in zip(cs, pool): c["suit"] = su
      hand.sort(key=lambda c: c["rank"])
      for k, c in enumerate(hand):
        c["id"] = f"{self.deal_no}-{seat}-{k}"; c["face"] = FACE[c["sym"]]; c["strength"] = c["rank"]
        c["manilha"] = c["sym"] in NAME; c["name"] = NAME.get(c["sym"], f"{FACE[c['sym']].upper()}{SUIT_GLYPH[c['suit']]}")
      self.cards.append(hand)
    self.tricks, self.current, self.last_trick, self.result = [], [], None, None
    self.events, self.coach_last = [], {}
    self.ply = 0
    self.gid = uuid.uuid4().hex[:12]
    self.phase = "playing"
    db.new_game(self.gid, self.code, self.deal_no, [dict(kind=s.kind, name=s.display(self), policy=(self.team_policy[s.i % 2] if s.kind == "bot" else None)) for s in self.seats],
                self.settings, [[card_str(c) for c in h] for h in self.cards], lead)
    self.event(f"Mão {self.deal_no}. {self.seats[lead].display(self)} começa.", "meta")
    bots.new_deal(self.env)                                   # search bots start their beliefs for this deal
    self.touch(); self.schedule()

  # ---- acting --------------------------------------------------------------
  def label(self, a, card=None):
    if a == A_FOLD: return "correu"
    if a == A_CALL: return "aceitou"
    if a >= A_BET0: return "pediu " + SHOUT[LADDER[a - A_BET0]]
    return "jogou " + (card_str(card) if card else RANKS[a - A_CARD0])

  def allowed(self, seat_i, a):
    """Why a human at seat_i may not take action a (None = ok)."""
    if self.phase != "playing": return "A mão acabou"
    if not bool(self.legal()[a]): return "Jogada inválida agora"
    if seat_i % 2 != self.to_act(): return "Não é a vez do seu time"
    if A_CARD0 <= a < A_BET0 and seat_i != self.card_seat(): return "Não é a sua vez de jogar carta"
    return None

  def act(self, seat_i, a, card_id=None, think_ms=None, probs=None):
    seat = self.seats[seat_i]
    card = None
    if A_CARD0 <= a < A_BET0:
      r = a - A_CARD0
      cands = [c for c in self.cards[seat_i] if not c["played"] and c["rank"] == r]
      if not cands: return "Você não tem essa carta"
      card = next((c for c in cands if c["id"] == card_id), cands[0])
    coach_probs = None
    if seat.kind == "human" and self.settings["coach"]:
      coach_probs = self.dist(bots.load(self.settings["coach"]))
      self.coach_last[seat_i] = dict(ply=self.ply, chosen=a, probs=coach_probs)
    db.move(self.gid, self.ply, seat_i, seat_i % 2, seat.kind, a, self.label(a, card), card_str(card) if card else None,
            [int(x) for x in torch.nonzero(self.legal()).flatten()], probs if probs is not None else coach_probs, think_ms,
            self.settings["reveal"], self.settings["partner"], self.settings["live"])
    wins_before, ties_before = tuple(int(x) for x in self.env.wins[0]), self.e("n_ties")
    if card:
      card["played"] = True; self.current.append(dict(seat=seat_i, card=self.pub_card(card)))
    who = seat.display(self)
    self.event(f"{who} {self.label(a, card)}", "shout" if a >= A_BET0 else "play", seat=seat_i, probs=probs)
    bots.observe(self.env, a, seat_i % 2)                    # search bots update their belief before the step
    self.env.step(torch.tensor([a]))
    self.ply += 1; self.thinking = None
    if len(self.current) == 4 and self.e("cur_len") == 0:
      w = tuple(int(x) for x in self.env.wins[0])
      winner = None if self.e("n_ties") > ties_before else (0 if w[0] > wins_before[0] else 1)
      self.last_trick = dict(cards=self.current, winner=winner, n=len(self.tricks) + 1)
      self.tricks.append(dict(winner=winner, cards=self.current, n=len(self.tricks) + 1)); self.current = []
      self.hold_until = time.time() + 1.8
      self.event("Rodada empatada" if winner is None else f"Rodada do {TEAM_NAME[winner].lower()}", "meta")
    if bool(self.env.done[0]): self.finish(a == A_FOLD)
    else: self.schedule()
    self.touch()

  def finish(self, folded):
    p0 = self.e("payoff0")
    winner = 0 if p0 > 0 else 1 if p0 < 0 else None
    pts = abs(p0)
    if winner is not None: self.tally[winner] += pts
    self.result = dict(winner=winner, points=pts, folded=folded, hands={s: [self.pub_card(c) for c in self.cards[s]] for s in range(4)})
    self.event("Mão empachada, ninguém pontua." if winner is None else f"{TEAM_NAME[winner]} fez {pts} ponto{'s' if pts > 1 else ''}", "result")
    self.phase = "deal_over"
    db.finish_game(self.gid, p0, dict(winner=winner, points=pts, folded=folded), self.tally)
    if not self.humans(): self._task = asyncio.get_event_loop().create_task(self._auto_next(self.version + 1))

  def dist(self, policy, by_action=False):
    m = self.env.legal_mask()
    pr = policy.probs(self.env, m)[0]
    if by_action: return {a: round(float(pr[a]), 4) for a in range(N_ACT) if bool(m[0, a])}
    return {self.short(a): round(float(pr[a]), 4) for a in range(N_ACT) if bool(m[0, a])}

  def live_dist(self):
    """The técnico's distribution for the current decision (cached per version). Seen by everyone at the table."""
    if self._live[0] == self.version: return self._live[1]
    out = None
    if self.settings["live"] and self.settings["coach"] and self.phase == "playing":
      try:
        ba = self.dist(bots.load(self.settings["coach"]), by_action=True)
        out = dict(seat=self.decision_seat(), by_action=ba, probs={self.short(a): p for a, p in ba.items()})
      except Exception as ex:
        self.event(f"Técnico falhou: {ex}", "meta")
    self._live = (self.version, out)
    return out
  def short(self, a):
    if a == A_FOLD: return "correr"
    if a == A_CALL: return "aceitar"
    if a >= A_BET0: return SHOUT[LADDER[a - A_BET0]].lower().rstrip("!")
    sym = RANKS[a - A_CARD0]; return NAME.get(sym, FACE[sym].upper())

  # ---- bots -----------------------------------------------------------------
  def schedule(self):
    if self._task: self._task.cancel(); self._task = None
    if self.phase != "playing": return
    d = self.decision_seat()
    if self.seats[d].kind != "bot": self.thinking = None; return
    self.thinking = d
    self._task = asyncio.get_event_loop().create_task(self._bot_turn(d, self.version + 1))

  async def _bot_turn(self, d, ver):
    try:
      await asyncio.sleep(max(self.settings["bot_delay"] * random.uniform(0.6, 1.4), self.hold_until - time.time()))
      if self.phase != "playing" or self.decision_seat() != d or self.seats[d].kind != "bot": return
      pol = bots.load(self.team_policy[d % 2])
      m = self.env.legal_mask()
      pr = pol.probs(self.env, m)[0]
      a = int(torch.multinomial(pr.clamp(min=0), 1))
      probs = {self.short(x): round(float(pr[x]), 4) for x in range(N_ACT) if bool(m[0, x])}
      self.act(d, a, probs=probs)
    except asyncio.CancelledError:
      pass
    except Exception as ex:  # never let a bot crash the room silently
      self.event(f"Erro do bot: {ex}", "meta"); self.thinking = None; self.touch()

  async def _auto_next(self, ver):
    try:
      await asyncio.sleep(self.settings["auto_next"])
      if self.phase == "deal_over": self.start_deal()
    except asyncio.CancelledError:
      pass

  def next_deal(self):
    if self.phase in ("deal_over", "lobby"): self.start_deal()
  def to_lobby(self):
    if self._task: self._task.cancel()
    self.phase = "lobby"; self.env = None; self.result = None; self.thinking = None; self.touch()

  # ---- views ------------------------------------------------------------------
  def pub_card(self, c):
    return dict(id=c["id"], sym=c["sym"], face=c["face"], suit=c["suit"], strength=c["strength"], manilha=c["manilha"], name=c["name"])

  def view(self, token):
    me = self.seat_by_token(token)
    you = me.i if me else None
    v = dict(t="state", room=self.code, phase=self.phase, you=you, host=self.is_host(token), version=self.version,
             seats=[s.public(self) for s in self.seats], team_policy=self.team_policy, settings=self.settings,
             tally=self.tally, deal_no=self.deal_no, events=self.events[-30:], result=self.result)
    if self.env is None: return v
    if not self.settings["probs"]:
      v["events"] = [{**e, "probs": None} for e in v["events"]]
    hands = {}
    for s in range(4):
      show = (you is not None and (s == you or (self.settings["partner"] and s == (you + 2) % 4))) \
             or (self.settings["reveal"] and self.seats[s].kind == "bot") or self.phase == "deal_over"
      if show: hands[s] = [self.pub_card(c) for c in self.cards[s] if not c["played"]]
    v["hands"] = hands
    pend = self.pending()
    v["table"] = dict(current=self.current, last_trick=self.last_trick, tricks=self.tricks, pot=self.e("pot"),
                      pending=pend, bet_value=self.bet_value(), bet_owner=self.e("bet_owner") if pend or self.e("bet_owner") >= 0 else None,
                      to_act=self.to_act(), card_seat=self.card_seat(), decision_seat=self.decision_seat(),
                      wins=[int(x) for x in self.env.wins[0]], ties=self.e("n_ties"), leader=self.e("leader"))
    v["live"] = self.live_dist()
    if you is not None and self.phase == "playing":
      lg = self.legal(); my_turn_team = you % 2 == self.to_act()
      v["actions"] = dict(
        cards=[c["id"] for c in self.cards[you] if not c["played"]] if (my_turn_team and you == self.card_seat() and bool(lg[A_CARD0:A_BET0].any())) else [],
        fold=my_turn_team and bool(lg[A_FOLD]), call=my_turn_team and bool(lg[A_CALL]),
        raise_to=(self.next_raise() if my_turn_team and bool(lg[A_BET0:].any()) else None))
      if you in self.coach_last: v["coach"] = self.coach_last[you]
    return v
