"""SQLite log: one row per deal (games) and one per decision (moves). The research asset."""
import json, os, sqlite3, time, threading
HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "data", "games.db")
_lock = threading.Lock()
_conn = None

def conn():
  global _conn
  if _conn is None:
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    _conn = sqlite3.connect(PATH, check_same_thread=False)
    _conn.execute("PRAGMA journal_mode=WAL")
    _conn.executescript("""
    CREATE TABLE IF NOT EXISTS games(
      id TEXT PRIMARY KEY, room TEXT, deal_no INTEGER, created REAL, seats TEXT, settings TEXT,
      deal TEXT, leader INTEGER, finished REAL, payoff0 INTEGER, result TEXT, tally TEXT);
    CREATE TABLE IF NOT EXISTS moves(
      id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, ply INTEGER, seat INTEGER, team INTEGER,
      actor TEXT, action INTEGER, label TEXT, card TEXT, legal TEXT, probs TEXT, think_ms INTEGER,
      reveal INTEGER, partner INTEGER, ts REAL);
    CREATE INDEX IF NOT EXISTS moves_game ON moves(game_id, ply);
    """)
    cols = [r[1] for r in _conn.execute("PRAGMA table_info(moves)")]
    if "live" not in cols: _conn.execute("ALTER TABLE moves ADD COLUMN live INTEGER DEFAULT 0")
  return _conn

def new_game(gid, room, deal_no, seats, settings, deal, leader):
  with _lock:
    conn().execute("INSERT INTO games(id,room,deal_no,created,seats,settings,deal,leader) VALUES(?,?,?,?,?,?,?,?)",
                   (gid, room, deal_no, time.time(), json.dumps(seats), json.dumps(settings), json.dumps(deal), leader))
    conn().commit()

def move(gid, ply, seat, team, actor, action, label, card, legal, probs, think_ms, reveal, partner, live=False):
  with _lock:
    conn().execute("INSERT INTO moves(game_id,ply,seat,team,actor,action,label,card,legal,probs,think_ms,reveal,partner,live,ts) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (gid, ply, seat, team, actor, action, label, card, json.dumps(legal), json.dumps(probs) if probs is not None else None,
                    think_ms, int(reveal), int(partner), int(live), time.time()))
    conn().commit()

def finish_game(gid, payoff0, result, tally):
  with _lock:
    conn().execute("UPDATE games SET finished=?, payoff0=?, result=?, tally=? WHERE id=?",
                   (time.time(), payoff0, json.dumps(result), json.dumps(tally), gid))
    conn().commit()
