// Truco Goiano — phone client. Pure renderer of the server's per-seat state.
const A_FOLD = 0, A_CALL = 1, A_CARD0 = 2, A_BET0 = 12, LADDER = [3, 6, 9, 12];
const SHOUT = { 3: "Truco!", 6: "Seis!", 9: "Nove!", 12: "Doze!" };
const TEAM = ["Time azul", "Time laranja"];
const app = document.getElementById("app");
const token = localStorage.truco_token || (localStorage.truco_token = (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now()));
const code = location.pathname.startsWith("/r/") ? location.pathname.slice(3, 7).toUpperCase() : null;
let S = null, ws = null, roster = [], selected = null, turnStart = null, seenEventV = 0, sheet = null, peek = false;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const send = (m) => ws && ws.readyState === 1 && ws.send(JSON.stringify(m));
const myName = () => localStorage.truco_name || "";

// ---------------------------------------------------------------- home
function renderHome() {
  document.body.className = "";
  app.innerHTML = `
  <main class="home">
    <h1 class="shout">Truco</h1>
    <p class="sub">Truco Goiano contra os bots da pesquisa. Quatro cadeiras: sente em uma, deixe os bots nas outras.</p>
    <label class="field">Seu nome <input id="name" maxlength="16" value="${esc(myName())}" placeholder="Como te chamam na mesa"></label>
    <button class="btn primary shout" id="create">Criar mesa</button>
    <form id="join" class="row">
      <input id="code" class="code-input" maxlength="4" placeholder="ABCD" autocapitalize="characters" autocomplete="off">
      <button class="btn" type="submit">Entrar na mesa</button>
    </form>
  </main>`;
  const saveName = () => (localStorage.truco_name = app.querySelector("#name").value.trim());
  app.querySelector("#create").onclick = async () => {
    saveName();
    const r = await fetch("/api/new", { method: "POST" }).then((r) => r.json());
    location.href = "/r/" + r.code;
  };
  app.querySelector("#join").onsubmit = (e) => {
    e.preventDefault(); saveName();
    const c = app.querySelector("#code").value.trim().toUpperCase();
    if (c.length === 4) location.href = "/r/" + c;
  };
}

// ---------------------------------------------------------------- ws
function connect() {
  mark("ws-connecting");
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/${code}`);
  ws.addEventListener("open", () => mark("ws-open"));
  ws.addEventListener("error", () => mark("ws-error"));
  ws.addEventListener("close", (e) => mark("ws-close code=" + e.code));
  ws.onopen = () => send({ t: "hello", token });
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.t === "gone") { app.innerHTML = `<main class="home"><h1 class="shout">Truco</h1><p class="sub">Essa mesa não existe mais.</p><a class="btn primary" href="/">Criar outra</a></main>`; ws.onclose = null; return; }
    if (m.t === "error") return showErr(m.msg);
    if (m.t === "state") { if (!window._firstState) { window._firstState = 1; mark("first-state"); } onState(m); }
  };
  ws.onclose = () => setTimeout(connect, 1200);
  setInterval(() => send({ t: "ping" }), 25000);
}
function showErr(msg) {
  const d = document.createElement("div"); d.className = "err"; d.textContent = msg; document.body.appendChild(d);
  setTimeout(() => d.remove(), 2400);
}
function onState(m) {
  const prev = S; S = m; window.__S = m;
  if (S.phase !== "playing") selected = null;
  if (S.actions && (S.actions.cards.length || S.actions.fold || S.actions.call || S.actions.raise_to)) { if (turnStart == null) turnStart = performance.now(); }
  else turnStart = null;
  if (prev && prev.phase === "deal_over" && S.phase === "playing") peek = false;
  // shout toast for new loud events
  for (const e of S.events || []) {
    if (e.v > seenEventV && prev) {
      if (e.k === "shout" && navigator.vibrate) navigator.vibrate([60, 40, 60]);
      if (e.k === "play" && / (aceitou|correu)$/.test(e.t)) toast(e);
    }
  }
  seenEventV = Math.max(seenEventV, ...(S.events || []).map((e) => e.v), 0);
  render();
}
function toast(e) {
  const t = document.getElementById("toast");
  t.className = "toast quiet";
  t.textContent = e.t.endsWith("aceitou") ? "Desce!" : "Correu!";
  t.hidden = false; t.style.animation = "none"; void t.offsetWidth; t.style.animation = "";
  clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), 1800);
}

// ---------------------------------------------------------------- render
function render() {
  if (!S) return;
  if (S.phase === "lobby") { unmountGame(); renderLobby(); } else renderGame();
  if (sheet) renderSheet();
}
const tc = (team) => `--tc: var(--t${team})`;
function seatName(i) { return S.seats[i].name; }

function renderLobby() {
  document.body.className = "";
  const me = S.you;
  const tiles = S.seats.map((s) => {
    const cls = ["seat-tile", s.kind, s.seat === me ? "me" : ""].join(" ");
    const what = s.kind === "bot" ? (roster.find((r) => r.id === S.team_policy[s.seat % 2])?.label || S.team_policy[s.seat % 2]) + " (bot)"
      : s.kind === "human" ? (s.seat === me ? "você" : "pessoa") : "toque para sentar";
    const who = s.kind === "empty" ? "Cadeira livre" : s.name;
    const kindBtn = S.host && s.kind !== "human" ? `<button class="btn small kind-btn" data-kind="${s.kind === "bot" ? "empty" : "bot"}" data-seat="${s.seat}">${s.kind === "bot" ? "Liberar" : "Pôr bot"}</button>` : "";
    return `<div class="${cls}" role="button" tabindex="0" style="${tc(s.seat % 2)}" data-sit="${s.seat}">
      ${s.kind === "human" ? `<span class="dot ${s.connected ? "" : "off"}"></span>` : ""}
      <span class="who">${esc(who)}</span><span class="what">${esc(what)}</span>${kindBtn}</div>`;
  });
  // columns are teams (0,2 azul left; 1,3 laranja right); partners sit across
  const grid = tiles.join("");
  const teamBlocks = [0, 1].map((t) => {
    const cur = roster.find((r) => r.id === S.team_policy[t]);
    const opts = roster.map((r) => `<option value="${r.id}" ${r.id === S.team_policy[t] ? "selected" : ""} ${r.available ? "" : "disabled"}>${esc(r.label)}</option>`).join("");
    return `<div class="team-block" style="${tc(t)}"><span class="lbl">Bots do ${TEAM[t].toLowerCase()} jogam como</span>
      <select data-policy="${t}" ${S.host ? "" : "disabled"}>${opts}</select><span class="desc">${esc(cur?.desc || "")}</span></div>`;
  }).join("");
  const nHumans = S.seats.filter((s) => s.kind === "human").length;
  app.innerHTML = `
  <main class="lobby">
    <div class="lobby-head"><div class="mesa">${S.room}<small>Mesa — mão ${S.deal_no + 1}</small></div>
      <button class="btn" id="invite">Convidar</button></div>
    ${me == null ? `<label class="field">Seu nome <input id="name" maxlength="16" value="${esc(myName())}" placeholder="Como te chamam na mesa"></label>` : ""}
    <div class="seats">${grid}</div>
    <p class="hint">${me == null ? "Toque numa cadeira livre para sentar. Parceiros sentam em frente um do outro." : nHumans < 2 ? "Convide alguém para a outra cadeira do seu time, ou jogue com um bot de parceiro." : "Todo mundo sentado."}</p>
    ${teamBlocks}
    ${S.host ? settingsHTML() : ""}
    ${S.host ? `<button class="btn primary shout start" id="start">${S.deal_no ? "Continuar" : "Começar"}</button>` : `<p class="hint start">Quem criou a mesa começa o jogo.</p>`}
    ${me != null && !S.host ? "" : ""}
  </main>`;
  app.querySelectorAll("[data-sit]").forEach((b) => (b.onclick = (e) => {
    if (e.target.closest("[data-kind]")) return;
    const i = +b.dataset.sit, s = S.seats[i];
    if (s.seat === me) return send({ t: "stand" });
    if (s.kind === "human") return;
    const nm = app.querySelector("#name")?.value.trim() || myName();
    if (!nm) { showErr("Escreva seu nome primeiro"); app.querySelector("#name")?.focus(); return; }
    localStorage.truco_name = nm; send({ t: "sit", seat: i, name: nm });
  }));
  app.querySelectorAll("[data-kind]").forEach((b) => (b.onclick = (e) => { e.stopPropagation(); send({ t: "kind", seat: +b.dataset.seat, kind: b.dataset.kind }); }));
  app.querySelectorAll("[data-policy]").forEach((s) => (s.onchange = () => send({ t: "policy", team: +s.dataset.policy, id: s.value })));
  bindSettings(app);
  app.querySelector("#invite").onclick = () => openSheet("invite");
  const st = app.querySelector("#start"); if (st) st.onclick = () => send({ t: "start" });
}

function settingsHTML() {
  const s = S.settings, dis = S.host ? "" : "disabled";
  const coachOpts = `<option value="">nenhum</option>` + roster.map((r) => `<option value="${r.id}" ${s.coach === r.id ? "selected" : ""}>${esc(r.label)}</option>`).join("");
  return `<div class="toggles">
    <label class="toggle"><span class="t-lbl">Ver cartas dos bots<small>Fica registrado como trapaça</small></span><input type="checkbox" data-set="reveal" ${s.reveal ? "checked" : ""} ${dis}></label>
    <label class="toggle"><span class="t-lbl">Ver cartas do parceiro<small>Os bots sempre veem as do parceiro deles</small></span><input type="checkbox" data-set="partner" ${s.partner ? "checked" : ""} ${dis}></label>
    <label class="toggle"><span class="t-lbl">Mostrar as chances do bot<small>Com que probabilidade ele faria cada jogada</small></span><input type="checkbox" data-set="probs" ${s.probs ? "checked" : ""} ${dis}></label>
    <label class="toggle"><span class="t-lbl">Técnico<small>Depois de cada jogada sua, o que este bot faria</small></span><select data-set="coach" ${dis}>${coachOpts}</select></label>
    <label class="toggle"><span class="t-lbl">Técnico ao vivo<small>Na vez de cada um, o que o técnico faria ali, inclusive na sua. Revela informação das outras mãos; fica registrado.</small></span><input type="checkbox" data-set="live" ${s.live ? "checked" : ""} ${dis || (s.coach ? "" : "disabled")}></label>
    <label class="toggle"><span class="t-lbl">Tempo de pensar do bot<small>${s.bot_delay.toFixed(1)} s</small></span><input type="range" min="0" max="4" step="0.5" value="${s.bot_delay}" data-set="bot_delay" ${dis}></label>
  </div>`;
}
function bindSettings(root) {
  root.querySelectorAll("[data-set]").forEach((el) => (el.onchange = () => {
    const k = el.dataset.set; let v = el.type === "checkbox" ? el.checked : el.value;
    if (k === "bot_delay") v = +v; if (k === "coach") v = v || null;
    send({ t: "settings", patch: { [k]: v } });
  }));
}

// ---------------------------------------------------------------- game
// The game screen is mounted once and updated in place (keyed by card id) so transitions can run.
function cardHTML(c, cls = "", inner = "") {
  return `<div class="card ${cls} ${c.manilha ? "manilha" : ""}" data-id="${c.id}"><playing-card rank="${c.face}" suit="${c.suit}"></playing-card>${c.manilha ? `<span class="tag">${c.name}</span>` : ""}${inner}</div>`;
}
const backHTML = () => `<div class="card back"><playing-card rank="0" backcolor="#7a2a22" backtext=""></playing-card></div>`;
const htmlToEl = (h) => { const t = document.createElement("template"); t.innerHTML = h.trim(); return t.content.firstElementChild; };
const POS = ["bottom", "left", "top", "right"];
const XY = [["50%", "80%"], ["38%", "62%"], ["50%", "38%"], ["62%", "62%"]], ROT = ["-3deg", "6deg", "2deg", "-5deg"];
const relOf = (seat) => (seat - (S.you ?? 0) + 4) % 4;
let mounted = false, trick = { els: new Map(), resolvedN: 0, busy: false, pending: null }, flyFrom = new Map(), lastActionsHTML = "", bannerKey = "";
let overlayDeal = 0, overlayTimer = null;

function mountGame() {
  app.innerHTML = `<main class="game">
    <header class="strip" id="strip"></header>
    <div class="ticker" id="ticker"></div>
    <section class="table" id="table">
      ${[0, 1, 2, 3].map((r) => `<div class="badge ${POS[r]}" id="badge-${r}" hidden></div>`).join("")}
      <div class="trick" id="trick"></div>
      <button class="pips" id="pips" aria-label="Ver rodadas"></button>
      <div id="banner"></div>
    </section>
    <section class="chances" id="chances"></section>
    <section class="actions" id="actions"></section>
    <div class="coach" id="coach"></div>
    <section class="hand" id="hand"></section></main>`;
  mounted = true; trick = { els: new Map(), resolvedN: 0, busy: false, pending: null }; lastActionsHTML = ""; bannerKey = "";
  app.onclick = onGameClick;
}
function unmountGame() { mounted = false; app.onclick = null; document.querySelector(".overlay")?.remove(); }

function renderGame() {
  if (!mounted || !document.querySelector(".game")) mountGame();
  const T = S.table, me = S.you, myTeam = me != null ? me % 2 : null;
  document.body.className = T.pending ? "hot" : "";
  const tA = myTeam ?? 0, tB = 1 - tA, nos = myTeam == null ? TEAM[0] : "Nós", eles = myTeam == null ? TEAM[1] : "Eles";
  document.getElementById("strip").innerHTML = `<span class="code">${S.room}</span>
      <span class="score"><b style="${tc(tA)}">${nos} ${S.tally[tA]}</b><b style="${tc(tB)}">${eles} ${S.tally[tB]}</b></span>
      <span class="pot ${T.pot > 1 || T.pending ? "hot" : ""}">Vale ${T.pending ? T.pot + "→" + T.bet_value : T.pot}</span>
      <button class="menu" id="menu" aria-label="Menu">≡</button>`;
  const lastEv = (S.events || []).slice(-1)[0];
  const tk = document.getElementById("ticker"); tk.textContent = lastEv?.t || ""; tk.className = "ticker" + (lastEv?.k === "shout" ? " loud" : "");
  document.getElementById("table").classList.toggle("hot", !!T.pending);
  // badges
  for (const s of S.seats) {
    const r = relOf(s.seat), el = document.getElementById("badge-" + r);
    if (r === 0 && me != null) { el.hidden = true; continue; }
    el.hidden = false; el.style.cssText = tc(s.seat % 2);
    const isTurn = S.phase === "playing" && (T.pending ? T.decision_seat === s.seat : T.card_seat === s.seat);
    el.className = `badge ${POS[r]} ${isTurn ? "turn" : ""} ${s.thinking ? "think" : ""}`;
    const hand = S.hands?.[s.seat];
    const cards = hand ? `<div class="mini">${hand.map((c) => cardHTML(c)).join("")}</div>` : `<div class="backs">${Array.from({ length: s.n_cards }, backHTML).join("")}</div>`;
    const html = `<span class="nm">${esc(s.name)}</span>${cards}`;
    if (el.dataset.html !== html) { el.innerHTML = html; el.dataset.html = html; }
  }
  // pips
  document.getElementById("pips").innerHTML = [0, 1, 2].map((i) => { const t = T.tricks[i]; return `<span class="${t ? (t.winner == null ? "tie" : "t" + t.winner) : ""}"></span>`; }).join("");
  // banner (mount once per bet so the slam plays once)
  const bn = document.getElementById("banner"), key = T.pending ? `${T.bet_value}-${T.bet_owner}` : "";
  if (key !== bannerKey) {
    bannerKey = key;
    bn.innerHTML = key ? `<div class="banner"><div class="shout">${SHOUT[T.bet_value]}</div><div class="by">${T.bet_owner === myTeam ? "Nós pedimos" : myTeam == null ? TEAM[T.bet_owner] + " pediu" : "Eles pediram"}. Vale ${T.bet_value}</div></div>` : "";
  }
  updateTrick(T);
  document.getElementById("chances").innerHTML = chancesHTML();
  // actions (re-render only when they change, so the pop plays once)
  const ah = actionsHTML(), ac = document.getElementById("actions");
  if (ah !== lastActionsHTML) { lastActionsHTML = ah; ac.innerHTML = ah; ac.classList.remove("pop"); void ac.offsetWidth; ac.classList.add("pop"); }
  document.getElementById("coach").innerHTML = coachHTML();
  updateHand();
  // result overlay: let the last card land and the trick resolve first, then hold a beat
  const ov = document.querySelector(".overlay");
  if (S.phase === "deal_over" && !peek) {
    if (overlayDeal !== S.deal_no && !overlayTimer) {
      const needsResolve = trick.busy || (T.last_trick && T.last_trick.n > trick.resolvedN);
      overlayTimer = setTimeout(() => {
        overlayTimer = null;
        if (S.phase !== "deal_over" || peek || overlayDeal === S.deal_no) return;
        overlayDeal = S.deal_no; document.querySelector(".overlay")?.remove(); document.body.appendChild(htmlToEl(resultHTML()));
      }, needsResolve ? 2700 : 1500);
    }
  } else { ov?.remove(); if (overlayTimer) { clearTimeout(overlayTimer); overlayTimer = null; } }
}
function chancesHTML() {
  if (S.phase !== "playing") return "";
  const rows = [];
  const coachName = roster.find((r) => r.id === S.settings.coach)?.label || "Técnico";
  if (S.live && S.live.seat !== S.you) rows.push(`<div class="ch coachb"><span class="lbl">${esc(coachName)} faria por <b>${esc(seatName(S.live.seat))}</b></span>${probInline(S.live.probs, 3)}</div>`);
  if (S.settings.probs) {
    const last = [...(S.events || [])].reverse().find((e) => e.probs && e.seat != null);
    if (last) rows.push(`<div class="ch"><span class="lbl"><b>${esc(seatName(last.seat))}</b> ${esc(last.t.slice(seatName(last.seat).length + 1))}, chances</span>${probInline(last.probs, 3)}</div>`);
  }
  return rows.join("");
}
function probInline(probs, n) {
  return `<div class="bars-inline">` + Object.entries(probs).sort((a, b) => b[1] - a[1]).slice(0, n)
    .map(([k, p]) => `<span class="pi"><span class="k">${esc(k)}</span><i style="--p:${Math.round(p * 100)}%"></i><b>${Math.round(p * 100)}%</b></span>`).join("") + `</div>`;
}
function probRows(probs, n) {
  return Object.entries(probs).sort((a, b) => b[1] - a[1]).slice(0, n)
    .map(([k, p]) => `<div class="pr"><span>${esc(k)}</span><i style="--p:${Math.round(p * 100)}%"></i><b>${Math.round(p * 100)}%</b></div>`).join("");
}

// ---- hand: keyed diff so lift/deal transitions run
function updateHand() {
  const el = document.getElementById("hand"), me = S.you;
  if (me == null) { el.innerHTML = `<span class="spectate">Assistindo. Volte ao saguão para sentar.</span>`; return; }
  const hand = S.hands?.[me] || [], playable = new Set(S.actions?.cards || []);
  el.classList.toggle("idle", !playable.size);
  const want = new Set(hand.map((c) => c.id));
  for (const child of [...el.children]) if (!want.has(child.dataset.id)) child.remove();
  const rankCount = new Map(); hand.forEach((c) => rankCount.set(c.strength, (rankCount.get(c.strength) || 0) + 1));
  const seenRank = new Set();
  hand.forEach((c, i) => {
    let ce = el.querySelector(`[data-id="${c.id}"]`);
    const pc = ce?.querySelector("playing-card");
    if (ce && pc && (pc.getAttribute("rank") !== c.face || pc.getAttribute("suit") !== c.suit)) { ce.remove(); ce = null; }
    if (!ce) { ce = htmlToEl(cardHTML(c, "dealt")); ce.style.setProperty("--i", i); el.appendChild(ce); }
    if (el.children[i] !== ce) el.insertBefore(ce, el.children[i] || null);
    ce.classList.toggle("playable", playable.has(c.id));
    // identical ranks are one card to the game: stack them, one chip for the pile
    const behind = seenRank.has(c.strength); seenRank.add(c.strength);
    ce.classList.toggle("behind", behind);
    let pile = ce.querySelector(".pile");
    if (!behind && rankCount.get(c.strength) > 1) { if (!pile) { pile = document.createElement("span"); pile.className = "pile"; ce.appendChild(pile); } pile.textContent = "×" + rankCount.get(c.strength); }
    else pile?.remove();
    const lp = !behind && S.live && S.live.seat === me && S.phase === "playing" ? S.live.by_action[A_CARD0 + c.strength] : undefined;
    let chip = ce.querySelector(".chip");
    if (lp !== undefined) { if (!chip) { chip = document.createElement("span"); chip.className = "chip"; ce.appendChild(chip); } chip.textContent = Math.round(lp * 100) + "%"; chip.style.setProperty("--p", lp); }
    else chip?.remove();
    const lifted = selected === c.id; ce.classList.toggle("lifted", lifted);
    const go = ce.querySelector(".go");
    if (lifted && !go) ce.insertAdjacentHTML("beforeend", `<span class="go">Jogar</span>`);
    if (!lifted && go) go.remove();
  });
}

// ---- trick: cards fly in from their seat; a finished trick is held, the winner ringed, then swept to the winner
function updateTrick(T) {
  if (trick.busy) { trick.pending = T; return; }
  const area = document.getElementById("trick"), lt = T.last_trick;
  if (lt && lt.n > trick.resolvedN) {
    placeCards(lt.cards, area);
    trick.busy = true;
    const best = Math.max(...lt.cards.map((x) => x.card.strength));
    const winners = lt.cards.filter((x) => lt.winner != null && x.seat % 2 === lt.winner && x.card.strength === best);
    setTimeout(() => { area.classList.add("old"); winners.forEach((x) => trick.els.get(x.card.id)?.classList.add("won")); }, 420);
    setTimeout(() => {
      const target = winners.length ? seatRect(winners[0].seat) : null;
      for (const [id, el] of trick.els) {
        const r = el.getBoundingClientRect();
        el.style.transition = "transform .45s ease-in, opacity .4s ease-in";
        el.style.transform = target ? `translate(-50%,-50%) translate(${target.x - (r.left + r.width / 2)}px, ${target.y - (r.top + r.height / 2)}px) scale(.5)` : "translate(-50%,-50%) scale(.8)";
        el.style.opacity = "0";
      }
    }, 1500);
    setTimeout(() => {
      area.innerHTML = ""; trick.els.clear(); area.classList.remove("old");
      trick.resolvedN = lt.n; trick.busy = false;
      const p = trick.pending; trick.pending = null; if (S.phase === "playing" || p) updateTrick(p || S.table);
    }, 1980);
    return;
  }
  placeCards(T.current, area);
}
function placeCards(cards, area) {
  const want = new Set(cards.map((x) => x.card.id));
  for (const [id, el] of trick.els) if (!want.has(id)) { el.remove(); trick.els.delete(id); }
  for (const x of cards) if (!trick.els.has(x.card.id)) addTrickCard(x, area);
}
function addTrickCard(x, area) {
  const r = relOf(x.seat), el = htmlToEl(cardHTML(x.card));
  el.style.setProperty("--x", XY[r][0]); el.style.setProperty("--y", XY[r][1]); el.style.setProperty("--rot", ROT[r]);
  area.appendChild(el); trick.els.set(x.card.id, el);
  const to = el.getBoundingClientRect();
  const from = flyFrom.get(x.card.id) || seatRect(x.seat); flyFrom.delete(x.card.id);
  if (!from || !to.width) return;
  const dx = from.x - (to.left + to.width / 2), dy = from.y - (to.top + to.height / 2), sc = (from.w || to.width) / to.width;
  el.style.transition = "none";
  el.style.transform = `translate(-50%,-50%) translate(${dx}px, ${dy}px) scale(${sc}) rotate(${ROT[r]})`;
  el.style.opacity = from.w ? "1" : "0";
  requestAnimationFrame(() => requestAnimationFrame(() => {
    el.style.transition = "transform .42s cubic-bezier(.2,.8,.2,1), opacity .25s";
    el.style.transform = ""; el.style.opacity = "";
  }));
}
function seatRect(seat) {
  const r = relOf(seat);
  const el = r === 0 && S.you != null ? document.getElementById("hand") : document.getElementById("badge-" + r);
  if (!el || el.hidden) return null;
  const b = el.getBoundingClientRect(); return { x: b.left + b.width / 2, y: b.top + b.height / 2, w: 0 };
}

function actionsHTML() {
  const A = S.actions, T = S.table;
  if (S.phase !== "playing") return "";
  if (!A) return `<span class="who">Você está assistindo</span>`;
  const lv = S.live && S.live.seat === S.you ? S.live.by_action : null;
  const btn = (a, label, cls = "") => `<button class="btn shout ${cls}" data-act="${a}">${label}${lv && lv[a] !== undefined ? `<span class="chip">${Math.round(lv[a] * 100)}%</span>` : ""}</button>`;
  if (T.pending && (A.fold || A.call || A.raise_to)) {
    return (A.fold ? btn(A_FOLD, "Correr", "danger") : "") + (A.call ? btn(A_CALL, "Aceitar", "primary") : "") + (A.raise_to ? btn(A_BET0 + LADDER.indexOf(A.raise_to), SHOUT[A.raise_to], "truco") : "");
  }
  const out = [];
  if (A.raise_to) out.push(btn(A_BET0 + LADDER.indexOf(A.raise_to), SHOUT[A.raise_to], "truco"));
  if (A.cards.length) out.push(`<span class="who">Sua vez, <b>toque numa carta</b></span>`);
  else if (T.pending) out.push(`<span class="who"><b>${esc(seatName(T.decision_seat))}</b> responde ao pedido</span>`);
  else out.push(`<span class="who">Vez de <b>${esc(seatName(T.card_seat))}</b></span>`);
  return out.join("");
}
function coachHTML() {
  const c = S.coach; if (!c || S.phase !== "playing" || S.settings.live) return "";
  const name = roster.find((r) => r.id === S.settings.coach)?.label || "Técnico";
  const top = Object.entries(c.probs).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, p]) => `${k} ${Math.round(p * 100)}%`);
  return `<b>${esc(name)}</b> faria: ${esc(top.join(", "))}`;
}
function resultHTML() {
  const R = S.result, me = S.you, myTeam = me != null ? me % 2 : null;
  let head, cls;
  if (R.winner == null) { head = "Empachou"; cls = ""; }
  else if (myTeam == null) { head = `${TEAM[R.winner]} +${R.points}`; cls = "win"; }
  else if (R.winner === myTeam) { head = `Fizemos ${R.points}`; cls = "win"; }
  else { head = `Levaram ${R.points}`; cls = "lose"; }
  const sub = R.winner == null ? "Ninguém pontua nesta mão." : R.folded ? `${R.winner === myTeam ? "Eles correram" : myTeam == null ? "Correram do pedido" : "Corremos"}. A mão valia ${R.points}.` : `Mão de ${R.points} ponto${R.points > 1 ? "s" : ""}.`;
  const hands = [0, 1, 2, 3].map((i) => `<div class="r-seat" style="${tc(i % 2)}"><span class="nm">${esc(seatName(i))}</span><div class="cs">${(R.hands[i] || []).map((c) => cardHTML(c)).join("")}</div></div>`).join("");
  return `<div class="overlay"><div class="shout ${cls}">${head}</div><div class="sub">${sub}</div><div class="reveal">${hands}</div>
    <div class="row result-row"><button class="btn" id="peek">Ver mesa</button><button class="btn" id="rounds">Rodadas</button><button class="btn primary shout" id="next">Próxima mão</button></div>
    <div class="hint">${S.seats.some((s) => s.kind === "human") ? "Qualquer pessoa pode começar a próxima." : `Próxima mão em ${S.settings.auto_next | 0} s.`}</div></div>`;
}
function onGameClick(e) {
  const t = e.target;
  if (t.closest("#menu")) return openSheet("menu");
  if (t.closest("#pips")) return openSheet("rounds");
  const ab = t.closest("[data-act]"); if (ab) return act(+ab.dataset.act);
  const card = t.closest(".hand .card.playable");
  if (card) {
    const id = card.dataset.id;
    if (selected === id) {
      const c = (S.hands[S.you] || []).find((x) => x.id === id), r = card.getBoundingClientRect();
      flyFrom.set(id, { x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width });
      act(A_CARD0 + c.strength, id);
    } else { selected = id; updateHand(); }
    return;
  }
  if (t.closest(".hand")) { selected = null; updateHand(); }
}
document.addEventListener("click", (e) => {
  if (e.target.closest("#next")) send({ t: "next" });
  if (e.target.closest("#peek")) { peek = true; render(); }
  if (e.target.closest("#rounds")) openSheet("rounds");
});
function act(action, card) {
  const think = turnStart != null ? Math.round(performance.now() - turnStart) : null;
  send({ t: "act", action, card, think_ms: think }); selected = null;
}

// ---------------------------------------------------------------- sheets
function openSheet(kind) { sheet = kind; renderSheet(); }
function closeSheet() { sheet = null; document.querySelector(".sheet")?.remove(); }
function renderSheet() {
  document.querySelector(".sheet")?.remove();
  const d = document.createElement("div"); d.className = "sheet";
  if (sheet === "invite") {
    const u = location.origin + "/r/" + S.room;
    d.innerHTML = `<div class="panel"><div class="grab"></div><h2>Convide para a mesa ${S.room}</h2>
      <div class="qr"><img src="/qr.svg?u=${encodeURIComponent(u)}" alt="QR da mesa" style="width:100%;height:100%"></div>
      <div class="link">${esc(u)}</div>
      <div class="row">${navigator.share ? `<button class="btn primary" id="share">Compartilhar link</button>` : ""}<button class="btn" id="copy">Copiar link</button></div>
      <button class="btn" id="close">Fechar</button></div>`;
    d.querySelector("#share")?.addEventListener("click", () => navigator.share({ title: "Truco", text: `Mesa ${S.room}`, url: u }).catch(() => {}));
    d.querySelector("#copy").onclick = () => navigator.clipboard?.writeText(u).then(() => showErr("Link copiado"));
  } else if (sheet === "rounds") {
    const T = S.table || { tricks: [], current: [] };
    const evs = S.events || [];
    const block = (cards, n, winner, done) => {
      const best = Math.max(...cards.map((x) => x.card.strength), -1);
      const cs = cards.map((x) => `<div class="rc ${done && winner != null && x.seat % 2 === winner && x.card.strength === best ? "won" : ""}" style="${tc(x.seat % 2)}">${cardHTML(x.card)}<span>${esc(seatName(x.seat))}</span></div>`).join("");
      const calls = evs.filter((e) => e.r === n - 1 && (e.k === "shout" || / (aceitou|correu)$/.test(e.t))).map((e) => `<div class="e ${e.k}">${esc(e.t)}</div>`).join("");
      const title = !done ? (S.phase === "playing" ? `Rodada ${n}, em jogo` : `Rodada ${n}, a mão acabou aqui`) : winner == null ? `Rodada ${n}, empatada` : `Rodada ${n}, ${TEAM[winner].toLowerCase()}`;
      return `<div class="round"><h3>${title}</h3><div class="rcs">${cs || '<span class="hint">Ninguém jogou ainda.</span>'}</div>${calls}</div>`;
    };
    const n = T.tricks.length + 1, tail = evs.some((e) => e.r === n - 1 && e.k !== "meta" && e.k !== "result") || T.current.length;
    const rounds = T.tricks.map((t) => block(t.cards, t.n, t.winner, true)).join("") + (tail && n <= 3 ? block(T.current, n, null, false) : "");
    d.innerHTML = `<div class="panel"><div class="grab"></div><h2>Mão ${S.deal_no}</h2>${rounds || '<p class="hint">A mão ainda não começou.</p>'}<button class="btn" id="close">Fechar</button></div>`;
  } else {
    const log = [...(S.events || [])].reverse().map((e) => `<div class="e ${e.k}">${esc(e.t)}${e.probs ? `<div class="bars">${probRows(e.probs, 4)}</div>` : ""}</div>`).join("");
    d.innerHTML = `<div class="panel"><div class="grab"></div><h2>Mesa ${S.room}</h2>
      ${S.host ? settingsHTML() : `<p class="hint">Só quem criou a mesa mexe nas opções.</p>`}
      <h3>Histórico da mão</h3><div class="log">${log || '<div class="e">Nada ainda.</div>'}</div>
      <div class="row">
        ${S.phase === "deal_over" ? `<button class="btn primary" id="next2">Próxima mão</button>` : ""}
        ${S.host ? `<button class="btn" id="lobby">Saguão</button><button class="btn" id="zero">Zerar placar</button>` : ""}
        <button class="btn" id="invite2">Convidar</button></div>
      <button class="btn" id="close">Fechar</button></div>`;
    bindSettings(d);
    d.querySelector("#next2")?.addEventListener("click", () => { send({ t: "next" }); closeSheet(); });
    d.querySelector("#lobby")?.addEventListener("click", () => { send({ t: "lobby" }); closeSheet(); });
    d.querySelector("#zero")?.addEventListener("click", () => send({ t: "reset_tally" }));
    d.querySelector("#invite2").onclick = () => openSheet("invite");
  }
  d.querySelector("#close").onclick = closeSheet;
  d.onclick = (e) => { if (e.target === d) closeSheet(); };
  document.body.appendChild(d);
}

// ---------------------------------------------------------------- boot
const T0 = performance.now(); const marks = [];
const mark = (what) => { marks.push({ what, t: Math.round(performance.now() - T0), nav: Math.round(performance.now()) }); fetch("/api/clientlog", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ code, ua: navigator.userAgent.slice(0, 40), what, t_ms: Math.round(performance.now() - T0), since_nav_ms: Math.round(performance.now()) }), keepalive: true }).catch(() => {}); };
window.addEventListener("error", (e) => mark("js-error: " + e.message));
(async () => {
  mark("boot");
  if (!code) return renderHome();
  roster = await fetch("/api/roster").then((r) => r.json()).catch(() => []);
  mark("roster");
  app.innerHTML = `<main class="home"><h1 class="shout">Truco</h1><p class="sub">Entrando na mesa ${code}…</p></main>`;
  connect();
})();
