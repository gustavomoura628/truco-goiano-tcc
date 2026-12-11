"""Bot roster for the interactive table: every entry is a policy with probs(env, mask) -> (1, 16).
Loaded lazily from ../checkpoints/ using the engine in ../src/."""
import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "src"))
if SRC not in sys.path:
  sys.path.insert(0, SRC)

import torch  # noqa: E402
import lbr_vec as L  # noqa: E402

CKPTS = os.path.normpath(os.path.join(HERE, "..", "checkpoints"))
SEARCH_K = int(os.environ.get("SEARCH_K", "1024"))

ROSTER = {  # id -> (label, description, spec)
  "ppo_base":       ("PPO-Base",         "Autojogo PPO (8 h, RTX 3090). Política base principal.",            ("ppo", "ppo_base.pt")),
  "ppo_pool":       ("PPO-Pool",         "Autojogo PPO com pool histórico e regularização KL.",               ("ppo", "ppo_pool.pt")),
  "explorador_rl":  ("Explorador-RL",    "Melhor resposta treinada contra PPO-Base congelado.",               ("ppo", "explorador_rl.pt")),
  "ppo_inverso":    ("PPO-Inverso",      "Treinado com recompensa invertida (calibração de exploitabilidade).", ("ppo", "ppo_inverso.pt")),
  "deepcfr":        ("Deep CFR",         "Rede de arrependimento treinada via OpenSpiel (CPU).",              ("deepcfr", "deepcfr.pt")),
  "random":         ("Aleatório",        "Ação legal uniforme em todos os estados.",                          ("heur", "random")),
  "maxcard":        ("Carta alta",       "Sempre a carta mais forte; nunca corre, nunca pede truco.",         ("heur", "maxcard")),
  "trucorunner":    ("Corredor",         "Corre de qualquer truco sem manilha.",                              ("heur", "trucorunner")),
  "maniac":         ("Maníaco",          "Pede truco/seis/nove/doze sempre que possível.",                    ("heur", "maniac")),
  "ppo_base_busca": ("PPO-Base + Busca", f"PPO-Base com busca bayesiana 1-ply (K={SEARCH_K}, argmax, GPU).",  ("search", ("ppo_base.pt", SEARCH_K, "argmax", 1.0))),
}

SEARCH_DEV = "cuda" if torch.cuda.is_available() else "cpu"
_cache = {}


def roster():
  return [{"id": k, "label": v[0], "desc": v[1], "available": _available(k)} for k, v in ROSTER.items()]


def _available(k):
  kind, spec = ROSTER[k][2]
  if kind in ("ppo", "deepcfr"):
    return os.path.exists(os.path.join(CKPTS, spec))
  if kind == "search":
    return os.path.exists(os.path.join(CKPTS, spec[0])) and SEARCH_DEV == "cuda"
  return True


def load(k):
  if k in _cache:
    return _cache[k]
  kind, spec = ROSTER[k][2]
  if kind == "heur":
    p = L.POLICIES[spec]
  elif kind == "ppo":
    from ppo_selfplay import Net, NetPolicy
    ck = torch.load(os.path.join(CKPTS, spec), map_location="cpu", weights_only=False)
    net = Net(ck["obs_dim"], ck["hidden"])
    net.load_state_dict(ck["net"])
    net.eval()
    p = NetPolicy(net, name=k)
  elif kind == "search":
    p = AppSearchPolicy(k, *spec)
  else:
    from deepcfr_adapter import DeepCFRPolicy
    p = DeepCFRPolicy(path=os.path.join(CKPTS, spec), device="cpu")
  _cache[k] = p
  return p


# ---- test-time search in the app ---------------------------------------------------------------
class AppSearchPolicy:
  is_search = True

  def __init__(self, name, ckpt, K, rule, beta):
    from ppo_selfplay import Net, NetPolicy
    from search_vec import SearchPolicy
    self.name, self.dev = name, SEARCH_DEV
    ck = torch.load(os.path.join(CKPTS, ckpt), map_location=self.dev, weights_only=False)
    net = Net(ck["obs_dim"], ck["hidden"]).to(self.dev)
    net.load_state_dict(ck["net"])
    net.eval()
    self.bp = NetPolicy(net, name="ppo_base")
    self.sp = SearchPolicy(self.bp, K=K, act=rule, beta=beta)
    self.HA, self.HB = L.hypothesis_table(self.dev)
    self.T = L.lchoose_table(self.dev)
    self.gen = torch.Generator(device=self.dev).manual_seed(int(time.time()))
    self.state = {}

  def _mirror(self, env):
    st = self.state.get(id(env))
    if st is None:
      from truco_vec import VecTruco
      m = VecTruco.empty(env.n, device=self.dev, n_cards=env.nc, n_levels=env.nl)
      for f in VecTruco.FIELDS:
        setattr(m, f, getattr(env, f).to(self.dev).clone())
      st = self.state[id(env)] = {"mirror": m, "beliefs": {}}
      if len(self.state) > 64:
        self.state.pop(next(iter(self.state)))
    else:
      m = st["mirror"]
      for f in _vectruco_fields():
        getattr(m, f).copy_(getattr(env, f).to(self.dev))
    return st

  def _belief(self, st, team):
    if team not in st["beliefs"]:
      st["beliefs"][team] = L.Belief(st["mirror"], team, self.HA, self.HB, self.T)
    return st["beliefs"][team]

  def new_deal(self, env):
    st = self._mirror(env)
    for team in (0, 1):
      self._belief(st, team)

  def observe(self, env, action, acting_team):
    """Called by the room BEFORE env.step(action): the other team's belief does its Bayes update."""
    st = self._mirror(env)
    b = self._belief(st, 1 - acting_team)
    b.observe(self.bp, torch.tensor([action], device=self.dev), torch.tensor([True], device=self.dev))

  @torch.no_grad()
  def probs(self, env, mask):
    st = self._mirror(env)
    team = int(env.to_act[0])
    b = self._belief(st, team)
    a = self.sp.act(st["mirror"], b, torch.tensor([True], device=self.dev), self.gen, self.bp)
    out = torch.zeros(1, 16)
    out[0, int(a[0])] = 1.0
    return out


def _vectruco_fields():
  from truco_vec import VecTruco
  return VecTruco.FIELDS


def new_deal(env):
  for p in _cache.values():
    if isinstance(p, AppSearchPolicy):
      p.new_deal(env)


def observe(env, action, acting_team):
  for p in _cache.values():
    if isinstance(p, AppSearchPolicy):
      p.observe(env, action, acting_team)
