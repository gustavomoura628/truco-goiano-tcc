#!/usr/bin/env python3
"""Truco Goiano — phone table. FastAPI + WebSockets; one process, rooms in memory, decisions in SQLite."""
import asyncio, json, os, random, string, time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, Response, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import segno
import bots
from game import Room

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
app = FastAPI()
import logging, sys as _sys
LOG = logging.getLogger("truco"); LOG.setLevel(logging.INFO)
_h = logging.StreamHandler(_sys.stderr); _h.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(message)s", "%H:%M:%S")); LOG.addHandler(_h)
T0 = time.time()

@app.middleware("http")
async def timing_mw(request: Request, call_next):
  t0 = time.time(); resp = await call_next(request); dt = (time.time() - t0) * 1000
  LOG.info(f"HTTP {request.method} {request.url.path} -> {resp.status_code} {dt:.1f} ms client={request.client.host if request.client else '?'}")
  return resp

@app.post("/api/clientlog")
async def api_clientlog(request: Request):
  body = await request.json()
  LOG.info(f"CLIENT {json.dumps(body, ensure_ascii=False)[:400]}")
  return {"ok": True}
rooms: dict[str, Room] = {}
conns: dict[str, list] = {}   # code -> [(ws, token)]

def asset_version():
  return str(int(max(os.path.getmtime(os.path.join(STATIC, f)) for f in os.listdir(STATIC))))

def on_change(room: Room):
  t0 = time.time(); cs = list(conns.get(room.code, []))
  for ws, tok in cs:
    v = room.view(tok)
    asyncio.ensure_future(send(ws, v, room.code))
  LOG.info(f"BROADCAST room={room.code} conns={len(cs)} view_ms={(time.time()-t0)*1000:.1f} phase={room.phase} ver={room.version}")

async def send(ws, msg, code):
  t0 = time.time()
  try:
    await ws.send_text(json.dumps(msg))
    dt = (time.time() - t0) * 1000
    if dt > 200: LOG.info(f"SEND slow room={code} {dt:.0f} ms")
  except Exception as ex:
    LOG.info(f"SEND failed room={code} {ex!r}")
    conns[code] = [(w, t) for (w, t) in conns.get(code, []) if w is not ws]

def new_code():
  while True:
    c = "".join(random.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(4))
    if c not in rooms: return c

def page():
  html = open(os.path.join(STATIC, "index.html")).read().replace("{{v}}", asset_version())
  return HTMLResponse(html, headers={"Cache-Control": "no-store"})

@app.get("/")
async def home(): return page()
@app.get("/r/{code}")
async def room_page(code: str): return page()

@app.post("/api/new")
async def api_new():
  code = new_code(); rooms[code] = Room(code, on_change); conns[code] = []
  return {"code": code}

@app.get("/api/roster")
async def api_roster(): return bots.roster()

@app.get("/qr.svg")
async def qr(u: str):
  svg = segno.make(u, error="m").svg_inline(scale=6, dark="#2b0f0c", light=None)
  return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "no-store"})

@app.websocket("/ws/{code}")
async def ws_room(ws: WebSocket, code: str):
  code = code.upper(); t_ws = time.time()
  LOG.info(f"WS connect room={code} client={ws.client.host if ws.client else '?'}")
  await ws.accept()
  LOG.info(f"WS accepted room={code} {(time.time()-t_ws)*1000:.1f} ms")
  room = rooms.get(code)
  if room is None:
    await ws.send_text(json.dumps({"t": "gone"})); await ws.close(); return
  token = None
  try:
    while True:
      msg = json.loads(await ws.receive_text())
      t = msg.get("t"); err = None; t_msg = time.time()
      if t != "ping": LOG.info(f"WS msg room={code} t={t} +{(t_msg-t_ws)*1000:.0f} ms since connect")
      if t == "hello":
        token = str(msg.get("token") or "")[:64]
        conns[code].append((ws, token))
        if token and room.host_token is None: room.host_token = token
        s = room.seat_by_token(token)
        if s: s.connected += 1
        room.touch(); continue
      if token is None: continue
      is_host = room.is_host(token)
      if t == "sit": err = room.sit(int(msg["seat"]), token, msg.get("name", ""))
      elif t == "stand": room.stand(token)
      elif t == "kind" and is_host: err = room.set_kind(int(msg["seat"]), msg["kind"])
      elif t == "policy" and is_host: room.set_policy(int(msg["team"]), msg["id"])
      elif t == "settings" and is_host: room.patch_settings(msg.get("patch", {}))
      elif t == "start" and is_host and room.phase == "lobby": room.start_deal()
      elif t == "next" and room.phase == "deal_over": room.next_deal()
      elif t == "lobby" and is_host: room.to_lobby()
      elif t == "reset_tally" and is_host: room.tally = [0, 0]; room.touch()
      elif t == "act":
        s = room.seat_by_token(token)
        if s is None: err = "Você não está sentado"
        else:
          a = int(msg["action"]); err = room.allowed(s.i, a)
          if err is None: err = room.act(s.i, a, msg.get("card"), msg.get("think_ms"))
      elif t not in ("ping",): err = None
      if err: await send(ws, {"t": "error", "msg": err}, code)
      if t != "ping" and (time.time() - t_msg) * 1000 > 50: LOG.info(f"WS handled room={code} t={t} in {(time.time()-t_msg)*1000:.0f} ms")
  except WebSocketDisconnect:
    pass
  finally:
    conns[code] = [(w, tk) for (w, tk) in conns.get(code, []) if w is not ws]
    s = room.seat_by_token(token) if token else None
    if s: s.connected = max(0, s.connected - 1)
    room.touch()

app.mount("/static", StaticFiles(directory=STATIC), name="static")

@app.on_event("startup")
async def sweeper():
  async def loop():
    while True:
      await asyncio.sleep(600)
      for code, r in list(rooms.items()):
        if not conns.get(code) and time.time() - r.last_active > 6 * 3600:
          if r._task: r._task.cancel()
          rooms.pop(code, None); conns.pop(code, None)
  asyncio.ensure_future(loop())

if __name__ == "__main__":
  import uvicorn
  uvicorn.run(app, host=None, port=int(os.environ.get("PORT", 8766)), log_level="warning")   # host=None: one socket per family — Firefox opens ws://localhost on ::1 first and backs off (~10-60 s) on a refused websocket
