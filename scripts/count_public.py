#!/usr/bin/env python3
"""Exact count of PUBLIC states & histories of 2v2 Truco (sizes accelerated BR).

Public merged state = seat-and-round-attributed card plays (order within
completed rounds forgotten, past round-leaders forgotten) + current round in
play order (derived) + leader + wins/ties + bet state + terminal kind.
This is strictly finer than the engine infoset's history abstraction (sorted
rounds are derivable from it) and carries what belief-vector BR needs
(per-seat played multisets). Counted exactly:
  - distinct live public states (decision nodes, split by agent to act)
  - distinct terminal public states
  - public TREE nodes = distinct public action histories (path counting)

Method: bucketed BFS. Measure M=(cards_played, 2*(bet_idx+1)-pending) strictly
increases on every action AND is a function of the state key, so a state's
bucket is intrinsic -> within-bucket dedup is global dedup, each state expands
once. Keys pack exactly into ONE uint64 (no hashing, no collisions):
48 bits seat-play nibbles + 16 bits mixed-radix misc (64800 combos).

Resumable: ckpt_public/ (atomic npz, per bucket + every N chunks).
Logs partial results EVERY chunk (json lines).
Validation: --crosscheck brute-forces reduced configs with the real engine
(all deals x all action paths, projected to public keys/sequences) and
compares counts AND key sets against the public BFS.
"""
import argparse
import json
import os
import sys
import time
import zlib
from collections import Counter
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import truco_2v2 as t
from truco_2v2 import RANK, BET_LADDER, _round_result, _hand_over

try:
  import ctypes
  _LIBC = ctypes.CDLL("libc.so.6")
except OSError:
  _LIBC = None


def malloc_trim():
  """Release glibc arena high-water back to the OS (numpy temporaries were
  ratcheting parent RSS to ~9-12GB and getting it OOM-killed)."""
  if _LIBC is not None:
    _LIBC.malloc_trim(0)

POTS = (1, 3, 6, 9, 12)
POT_I = {p: i for i, p in enumerate(POTS)}
RANKS = sorted(RANK, key=RANK.get)          # id 1..10 == RANK[c]
ID2RANK = {RANK[c]: c for c in RANK}
CKPT = "ckpt_public"
CHUNK = 20000
CKPT_EVERY_S = 300

# ---------------------------------------------------------------------------
# key pack/unpack  (exact, single uint64)
# ---------------------------------------------------------------------------

def pack(seqs, leader, w0, w1, ties, pot, owner, bidx, pending, term):
  misc = leader
  misc = misc * 3 + w0
  misc = misc * 3 + w1
  misc = misc * 4 + ties
  misc = misc * 5 + POT_I[pot]
  misc = misc * 3 + (owner + 1)
  misc = misc * 5 + (bidx + 1)
  misc = misc * 2 + pending
  misc = misc * 3 + term
  bits = 0
  for s in range(4):
    for j, c in enumerate(seqs[s]):
      bits |= RANK[c] << 4 * (s * 3 + j)
  return (bits << 16) | misc


def unpack(key):
  misc = key & 0xFFFF
  bits = key >> 16
  misc, term = divmod(misc, 3)
  misc, pending = divmod(misc, 2)
  misc, b1 = divmod(misc, 5)
  misc, o1 = divmod(misc, 3)
  misc, pi = divmod(misc, 5)
  misc, ties = divmod(misc, 4)
  misc, w1 = divmod(misc, 3)
  leader, w0 = divmod(misc, 3)
  seqs = []
  for s in range(4):
    seq = []
    for j in range(3):
      v = (bits >> 4 * (s * 3 + j)) & 0xF
      if v == 0:
        break
      seq.append(ID2RANK[v])
    seqs.append(tuple(seq))
  return seqs, leader, w0, w1, ties, POTS[pi], o1 - 1, b1 - 1, pending, term


def bucket_of(total_cards, bidx, pending):
  return total_cards * 100 + 2 * (bidx + 1) - pending


# ---------------------------------------------------------------------------
# expansion (public transition = engine legal_actions/next_state, hands lazy)
# ---------------------------------------------------------------------------

def expand(key, n_cards, n_levels, deck):
  """-> list of (child_key, child_bucket). Caller guarantees key is live."""
  seqs, leader, w0, w1, ties, pot, owner, bidx, pending, term = unpack(key)
  total = sum(len(q) for q in seqs)
  rd, k = divmod(total, 4)                       # rounds done, cur length
  cur = tuple(seqs[(leader + i) % 4][rd] for i in range(k))
  to_act = (1 - owner) if pending else ((leader + k) % 4) % 2
  out = []

  def emit(seqs2, leader2, w02, w12, ties2, pot2, owner2, bidx2, pend2, term2,
           cards2):
    out.append((pack(seqs2, leader2, w02, w12, ties2, pot2, owner2, bidx2,
                     pend2, term2),
                bucket_of(cards2, bidx2, pend2)))

  if pending:
    emit(seqs, leader, w0, w1, ties, pot, owner, bidx, 0, 1, total)   # fold
    emit(seqs, leader, w0, w1, ties, BET_LADDER[bidx], owner, bidx, 0, 0,
         total)                                                       # call
  seat = (leader + k) % 4
  if seat % 2 == to_act and len(seqs[seat]) < n_cards:
    played = Counter()
    for q in seqs:
      played.update(q)
    npot, npend = (BET_LADDER[bidx], 0) if pending else (pot, pending)
    for c in deck:
      if deck[c] - played[c] <= 0:
        continue
      s2 = list(seqs)
      s2[seat] = seqs[seat] + (c,)
      if k + 1 < 4:
        emit(s2, leader, w0, w1, ties, npot, owner, bidx, npend, 0, total + 1)
      else:
        team, nl = _round_result(cur + (c,), leader)
        nw0, nw1, nt = w0, w1, ties
        if team == -1:
          nt += 1
        elif team == 0:
          nw0 += 1
        else:
          nw1 += 1
        outcome = _hand_over((nw0, nw1), nt, rd + 1, n_cards)
        emit(s2, nl, nw0, nw1, nt, npot, owner, bidx, npend,
             0 if outcome is None else 2, total + 1)
  nxt = bidx + 1
  if nxt < n_levels and (owner == -1 or owner != to_act):
    emit(seqs, leader, w0, w1, ties, pot, to_act, nxt, 1, 0, total)
  return out, to_act


# ---------------------------------------------------------------------------
# parallel plumbing
# ---------------------------------------------------------------------------

_W = {}


def _init(n_cards, n_levels, deck_items):
  _W.update(n_cards=n_cards, n_levels=n_levels, deck=Counter(dict(deck_items)))


def _task(arg):
  keys, paths = arg
  ch = {}
  a = [0, 0]
  for key, p in zip(keys.tolist(), paths.tolist()):
    children, to_act = expand(key, _W['n_cards'], _W['n_levels'], _W['deck'])
    a[to_act] += 1
    for ck, cb in children:
      ch.setdefault(cb, []).append((ck, p))
  out = {}
  for cb, rows in ch.items():
    arr = np.array(rows, dtype=np.uint64)
    out[cb] = unique_sum(arr[:, 0].copy(), arr[:, 1].copy())  # pre-dedup
  return out, a[0], a[1]


def unique_sum(keys, paths):
  if len(keys) == 0:
    return keys, paths
  order = np.argsort(keys, kind='stable')
  k, p = keys[order], paths[order]
  bound = np.flatnonzero(np.concatenate(([True], k[1:] != k[:-1])))
  return k[bound], np.add.reduceat(p, bound)


def buckets_rows(buckets):
  return sum(m[1] + m[2] for m in buckets.meta.values())


def mem_avail_gb():
  try:
    with open('/proc/meminfo') as f:
      for line in f:
        if line.startswith('MemAvailable'):
          return int(line.split()[1]) / 1e6
  except OSError:
    pass
  return -1


# ---------------------------------------------------------------------------
# main BFS
# ---------------------------------------------------------------------------

SHARDS = 32
COMPACT_ROWS = 10_000_000
BLOB_WIN = 20_000_000
_MIX = np.uint64(0x9E3779B97F4A7C15)


def shard_of(keys):
  with np.errstate(over='ignore'):
    return ((keys >> np.uint64(16)) * _MIX) >> np.uint64(59)


class DiskBuckets:
  """(bid, shard) -> immutable sorted zlib BLOB + raw append TAIL of
  (key, path) uint64 pairs. No transitions exist WITHIN a bid, so shards
  process independently; same key -> same shard, so per-shard dedup is
  global. Compaction merges blob+tail into a new-generation blob (~6x
  smaller on disk); old generations are deleted only AFTER the manifest
  naming the new one is committed. Restore truncates only the raw tail
  (blobs are written atomically), so a crash anywhere is consistent."""

  def __init__(self, dirpath):
    self.dir = dirpath
    os.makedirs(dirpath, exist_ok=True)
    self.meta = {}            # (bid, sh) -> [gen, blob_rows, tail_rows]
    self.pending_delete = []

  @property
  def n(self):                        # truthiness + min() compatibility
    return self.meta

  def tail_path(self, bid, sh, gen):
    return os.path.join(self.dir, f"bucket_{bid}_s{sh}_g{gen}.bin")

  def blob_path(self, bid, sh, gen):
    return os.path.join(self.dir, f"bucket_{bid}_s{sh}_g{gen}.z")

  def append_rows(self, bid, sh, arr2):
    m = self.meta.setdefault((bid, sh), [0, 0, 0])
    with open(self.tail_path(bid, sh, m[0]), 'ab') as fh:
      fh.write(arr2.tobytes())
    m[2] += len(arr2)
    if m[2] > COMPACT_ROWS:
      self.compact(bid, sh)

  def add(self, bid, keys, paths):
    if len(keys) == 0:
      return
    sh = shard_of(keys)
    arr = np.empty((len(keys), 2), dtype=np.uint64)
    arr[:, 0] = keys
    arr[:, 1] = paths
    order = np.argsort(sh, kind='stable')
    sh, arr = sh[order], arr[order]
    b = np.flatnonzero(np.concatenate(([True], sh[1:] != sh[:-1])))
    b = np.append(b, len(sh))
    for i in range(len(b) - 1):
      self.append_rows(bid, int(sh[b[i]]), arr[b[i]:b[i + 1]])

  def _load_blob(self, bid, sh):
    """-> (n, 2) array. Handles both raw-pair blobs (meta len 3) and
    delta-encoded blobs (meta len 4, fmt 'd': column 0 stores key deltas)."""
    m = self.meta[(bid, sh)]
    gen = m[0]
    with open(self.blob_path(bid, sh, gen), 'rb') as fh:
      blob = np.frombuffer(zlib.decompress(fh.read()), dtype=np.uint64)
    arr = blob.reshape(-1, 2)
    if len(m) > 3 and m[3] == 'd':
      out = np.empty_like(arr)
      np.cumsum(arr[:, 0], out=out[:, 0])
      out[:, 1] = arr[:, 1]
      return out
    return arr.copy()

  def _read_all(self, bid, sh):
    m = self.meta[(bid, sh)]
    brows, trows = m[1], m[2]
    parts = []
    if brows > 0:
      parts.append(self._load_blob(bid, sh))
    if trows > 0:
      raw = np.fromfile(self.tail_path(bid, sh, m[0]), dtype=np.uint64)
      parts.append(raw[:(len(raw) // 2) * 2].reshape(-1, 2))
    arr = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return arr

  def load_dedup(self, bid, sh):
    arr = self._read_all(bid, sh)
    return unique_sum(arr[:, 0].copy(), arr[:, 1].copy())

  def compact(self, bid, sh):
    """Streaming merge: blob is sorted+deduped, tail is small. Peak RAM =
    one window + tail, NOT the whole shard (big-blob full-sort compactions
    were OOM-killing the parent at ~12GB RSS)."""
    m = self.meta[(bid, sh)]
    gen, brows, trows = m[:3]
    in_delta = len(m) > 3 and m[3] == 'd'
    tk = tp = None
    if trows > 0:
      raw = np.fromfile(self.tail_path(bid, sh, gen), dtype=np.uint64)
      raw = raw[:(len(raw) // 2) * 2].reshape(-1, 2)
      tk, tp = unique_sum(raw[:, 0].copy(), raw[:, 1].copy())
      del raw
    else:
      tk = np.empty(0, dtype=np.uint64)
      tp = np.empty(0, dtype=np.uint64)
    newp = self.blob_path(bid, sh, gen + 1)
    comp = zlib.compressobj(1)
    n_out = 0
    ti = 0                                    # tail cursor
    carry = np.uint64(0)                      # input delta decode carry
    prev_out = np.uint64(0)                   # output delta encode carry

    def emit_delta(mk, mp):
      nonlocal prev_out, n_out
      dk = np.empty_like(mk)
      dk[0] = mk[0] - prev_out
      np.subtract(mk[1:], mk[:-1], out=dk[1:])
      prev_out = mk[-1]
      arr = np.empty((len(mk), 2), dtype=np.uint64)
      arr[:, 0], arr[:, 1] = dk, mp
      out.write(comp.compress(arr.tobytes()))
      n_out += len(mk)

    with open(newp + '.tmp', 'wb') as out:
      if brows > 0:
        WIN = BLOB_WIN
        dec = zlib.decompressobj()
        leftover = b''
        eof = False
        with open(self.blob_path(bid, sh, gen), 'rb') as fh:
          rows_read = 0
          while rows_read < brows:
            buf = leftover
            while len(buf) < WIN * 16 and not eof:
              chunk = fh.read(1 << 24)
              if not chunk:
                eof = True
                buf += dec.flush()
              else:
                buf += dec.decompress(chunk)
            cut = (len(buf) // 16) * 16
            leftover = buf[cut:]
            win = np.frombuffer(buf[:cut], dtype=np.uint64).reshape(-1, 2)
            if len(win) == 0:
              break
            rows_read += len(win)
            if in_delta:
              wk = np.cumsum(win[:, 0]) + carry
              carry = wk[-1]
            else:
              wk = win[:, 0]
            wp = win[:, 1]
            last = len(tk) if rows_read >= brows else int(
                np.searchsorted(tk, wk[-1], side='right'))
            sk, sp = tk[ti:last], tp[ti:last]
            if len(sk):
              idx = np.searchsorted(wk, sk)
              mk = np.empty(len(wk) + len(sk), dtype=np.uint64)
              mp = np.empty_like(mk)
              pos = idx + np.arange(len(sk), dtype=np.int64)
              mask = np.ones(len(mk), dtype=bool)
              mask[pos] = False
              mk[pos], mp[pos] = sk, sp
              mk[mask], mp[mask] = wk, wp
              b = np.flatnonzero(
                  np.concatenate(([True], mk[1:] != mk[:-1])))
              mk, mp = mk[b], np.add.reduceat(mp, b)
            else:
              mk, mp = wk.copy(), wp.copy()
            ti = last
            if len(mk):
              emit_delta(mk, mp)
      if ti < len(tk):                        # tail beyond blob range
        emit_delta(tk[ti:], tp[ti:])
      out.write(comp.flush())
    os.replace(newp + '.tmp', newp)
    if brows > 0:
      self.pending_delete.append(self.blob_path(bid, sh, gen))
    if trows > 0:
      self.pending_delete.append(self.tail_path(bid, sh, gen))
    self.meta[(bid, sh)] = [gen + 1, n_out, 0, 'd']
    malloc_trim()

  def delete(self, bid, sh):
    gen, brows, trows = self.meta.pop((bid, sh))[:3]
    if brows > 0:
      self.pending_delete.append(self.blob_path(bid, sh, gen))
    if trows > 0:
      self.pending_delete.append(self.tail_path(bid, sh, gen))

  def flush_deletes(self):
    for pth in self.pending_delete:
      try:
        os.remove(pth)
      except FileNotFoundError:
        pass
    self.pending_delete = []

  def restore(self, manifest):
    self.meta = {}
    keep = set()
    for skey, ent in manifest.items():
      bid, sh = (int(x) for x in skey.split(':'))
      if len(ent) == 2:               # v2 entry: raw file reinterprets as tail
        ent = [ent[0], 0, ent[1]]
      gen, brows, trows = ent[:3]
      self.meta[(bid, sh)] = list(ent)
      if brows > 0:
        bp = self.blob_path(bid, sh, gen)
        if not os.path.exists(bp):
          raise RuntimeError(f"ckpt corruption: missing {bp}")
        keep.add(os.path.basename(bp))
      if trows > 0:
        tp = self.tail_path(bid, sh, gen)
        if not os.path.exists(tp):
          raise RuntimeError(f"ckpt corruption: missing {tp}")
        os.truncate(tp, trows * 16)
        keep.add(os.path.basename(tp))
    for f in os.listdir(self.dir):
      if f.startswith('bucket_') and f.endswith(('.bin', '.z', '.tmp')) \
         and f not in keep:
        os.remove(os.path.join(self.dir, f))


def save_ckpt(ckpt_dir, counters, buckets, cur_meta):
  manifest = {f"{bid}:{sh}": m for (bid, sh), m in buckets.meta.items()}
  tmp = os.path.join(ckpt_dir, 'ckpt.tmp.json')
  with open(tmp, 'w') as fh:
    json.dump({'fmt': 3, 'counters': counters, 'manifest': manifest,
               'cur': cur_meta}, fh)
  os.replace(tmp, os.path.join(ckpt_dir, 'ckpt.json'))
  buckets.flush_deletes()


def _migrate_v1(ckpt_dir, z, buckets, counters):
  """Old format: unsharded bucket_{bid}.bin + manifest {bid: recs}. Stream
  each file into sharded files. A non-None cur (mid-bucket) is handled by
  re-adding the untallied remainder as fresh input and subtracting its
  already-made tallies (net zero once re-tallied)."""
  # wipe any sharded strays from a torn earlier migration, keep v1 files
  for f in os.listdir(ckpt_dir):
    if f.startswith('bucket_') and '_s' in f:
      os.remove(os.path.join(ckpt_dir, f))
  old = {int(k): int(v) for k, v in z['manifest'].items()}
  cur = z['cur']
  for bid, recs in old.items():
    pth = os.path.join(ckpt_dir, f"bucket_{bid}.bin")
    os.truncate(pth, recs * 16)
    if cur is not None and bid == cur['bid']:
      continue                                     # handled below
    done = 0
    while done < recs:
      n = min(64_000_000, recs - done)
      raw = np.fromfile(pth, dtype=np.uint64, count=2 * n, offset=done * 16)
      raw = raw.reshape(-1, 2)
      buckets.add(bid, raw[:, 0].copy(), raw[:, 1].copy())
      done += n
    print(f"migrated bucket {bid}: {recs:,} rows", flush=True)
  if cur is not None:
    bid = cur['bid']
    pth = os.path.join(ckpt_dir, f"bucket_{bid}.bin")
    raw = np.fromfile(pth, dtype=np.uint64).reshape(-1, 2)
    keys, paths = unique_sum(raw[:, 0].copy(), raw[:, 1].copy())
    tmask = ((keys & np.uint64(0xFFFF)) % np.uint64(3)) != 0
    keys, paths = keys[~tmask], paths[~tmask]        # v1 order: deterministic
    keys, paths = keys[cur['done_rows']:], paths[cur['done_rows']:]
    counters['live_states'] -= len(keys)             # will be re-tallied
    counters['live_hists'] -= int(paths.sum())
    buckets.add(bid, keys, paths)
    print(f"migrated mid-bucket {bid}: {len(keys):,} remainder rows "
          f"(tallies rewound)", flush=True)
  save_ckpt(ckpt_dir, counters, buckets, None)       # commit v2
  for bid in old:                                    # only now drop v1 files
    pth = os.path.join(ckpt_dir, f"bucket_{bid}.bin")
    if os.path.exists(pth):
      os.remove(pth)
  return counters, None


def load_ckpt(ckpt_dir, buckets):
  """Returns (counters, cur_meta) or None. Migrates v1 json checkpoints."""
  jpath = os.path.join(ckpt_dir, 'ckpt.json')
  if not os.path.exists(jpath):
    return None
  with open(jpath) as fh:
    z = json.load(fh)
  if z.get('fmt') in (2, 3):
    buckets.restore(z['manifest'])
    cur = z['cur']
    if cur is not None:
      cur = {'bid': tuple(cur['bid']), 'done_rows': cur['done_rows']}
    return z['counters'], cur
  print("migrating v1 checkpoint -> sharded v2...", flush=True)
  return _migrate_v1(ckpt_dir, z, buckets, z['counters'])


def run_bfs(n_cards, n_levels, deck, procs, ckpt_dir, quiet=False):
  import fcntl
  os.makedirs(ckpt_dir, exist_ok=True)
  lockf = open(os.path.join(ckpt_dir, 'lock'), 'w')
  try:
    fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    print(f"LOCKED: another counter holds {ckpt_dir}/lock — refusing to "
          "race. Exiting 4.", flush=True)
    sys.exit(4)
  lockf.write(str(os.getpid()))
  lockf.flush()
  counters = {'live_states': 0, 'term_states': 0, 'live_hists': 0,
              'term_hists': 0, 'live_a0': 0, 'live_a1': 0, 'buckets_done': 0,
              'elapsed': 0.0}
  buckets = DiskBuckets(ckpt_dir)
  cur_meta = None
  loaded = load_ckpt(ckpt_dir, buckets)
  if loaded:
    counters, cur_meta = loaded
    print(f"RESUME: {counters['buckets_done']} buckets done, "
          f"live_states={counters['live_states']:,}, cur={cur_meta}",
          flush=True)
    for (cbid, csh), ment in sorted(buckets.meta.items()):
      trows = ment[2]
      if trows > 20_000_000:
        buckets.compact(cbid, csh)
        print(f"startup-compacted {cbid}.{csh}: tail {trows:,} -> blob "
              f"{buckets.meta[(cbid, csh)][1]:,} rows", flush=True)
        save_ckpt(ckpt_dir, counters, buckets, cur_meta)  # frees disk as we go
  if not loaded and not buckets.n:
    root = pack([(), (), (), ()], 0, 0, 0, 0, 1, -1, -1, 0, 0)
    buckets.add(bucket_of(0, -1, 0),
                np.array([root], dtype=np.uint64),
                np.array([1], dtype=np.uint64))

  t0 = time.time() - counters['elapsed']
  last_ckpt = [time.time()]
  pool = (Pool(procs, initializer=_init,
               initargs=(n_cards, n_levels, tuple(deck.items())))
          if procs > 0 else None)
  _init(n_cards, n_levels, tuple(deck.items()))

  def log(b, extra):
    counters['elapsed'] = round(time.time() - t0, 1)
    if not quiet:
      lbl = f"{b[0]}.{b[1]}" if isinstance(b, tuple) else b
      print(json.dumps({'bucket': lbl, **extra, **counters,
                        'ram_avail_gb': round(mem_avail_gb(), 1)}),
            flush=True)

  while buckets.meta:
    if cur_meta is None:                      # fresh shard-bucket: tally it
      b = min(buckets.meta)
      keys, paths = buckets.load_dedup(*b)
      term = (keys & np.uint64(0xFFFF)) % np.uint64(3)
      tmask = term != 0
      counters['term_states'] += int(tmask.sum())
      counters['term_hists'] += int(paths[tmask].sum())
      keys, paths = keys[~tmask], paths[~tmask]
      counters['live_states'] += len(keys)
      counters['live_hists'] += int(paths.sum())
      cur_meta = {'bid': b, 'done_rows': 0}
      save_ckpt(ckpt_dir, counters, buckets, cur_meta)   # commit tallies
      malloc_trim()
      log(b, {'event': 'bucket_start', 'bucket_live': len(keys),
              'bucket_term': int(tmask.sum())})
    else:                                     # resumed mid-shard: NO tally
      b = cur_meta['bid']
      keys, paths = buckets.load_dedup(*b)
      tmask = ((keys & np.uint64(0xFFFF)) % np.uint64(3)) != 0
      keys, paths = keys[~tmask], paths[~tmask]
    start = cur_meta['done_rows']
    chunks = [(keys[i:i + CHUNK], paths[i:i + CHUNK])
              for i in range(start, len(keys), CHUNK)]
    nch = len(chunks)
    it = pool.imap(_task, chunks) if pool else map(_task, chunks)
    for ci, (ch, a0, a1) in enumerate(it):
      for cb, (ck, cp) in ch.items():
        if cb <= b[0]:
          raise AssertionError(f"non-monotone bucket {cb} <= {b}")
        buckets.add(cb, ck, cp)
      counters['live_a0'] += a0
      counters['live_a1'] += a1
      cur_meta['done_rows'] += len(chunks[ci][0])
      log(b, {'event': 'chunk', 'chunk': f"{ci + 1}/{nch}",
              'disk_rows': buckets_rows(buckets)})
      if (ci + 1) % 50 == 0:
        malloc_trim()
      if time.time() - last_ckpt[0] > CKPT_EVERY_S:
        save_ckpt(ckpt_dir, counters, buckets, cur_meta)
        last_ckpt[0] = time.time()
      if 0 < mem_avail_gb() < 1.5:
        save_ckpt(ckpt_dir, counters, buckets, cur_meta)
        print("RAM GUARD TRIPPED (<1.5GB avail): checkpointed, exiting 3",
              flush=True)
        sys.exit(3)
    buckets.delete(*b)
    counters['buckets_done'] += 1
    cur_meta = None
    save_ckpt(ckpt_dir, counters, buckets, cur_meta)
    log(b, {'event': 'bucket_done'})
  if pool:
    pool.close()
    pool.join()
  counters['tree_nodes'] = counters['live_hists'] + counters['term_hists']
  counters['public_states'] = counters['live_states'] + counters['term_states']
  return counters


# ---------------------------------------------------------------------------
# collection variant (small configs; returns exact key sets for validation)
# ---------------------------------------------------------------------------

def run_bfs_collect(n_cards, n_levels, deck):
  _init(n_cards, n_levels, tuple(deck.items()))
  live, term = {}, {}                       # key -> paths
  root = pack([(), (), (), ()], 0, 0, 0, 0, 1, -1, -1, 0, 0)
  frontier = {bucket_of(0, -1, 0): {root: 1}}
  while frontier:
    bid = min(frontier)
    states = frontier.pop(bid)
    for key, p in states.items():
      if (key & 0xFFFF) % 3 != 0:
        term[key] = term.get(key, 0) + p
        continue
      live[key] = live.get(key, 0) + p
      children, _ = expand(key, n_cards, n_levels, deck)
      for ck, cb in children:
        assert cb > bid
        frontier.setdefault(cb, {})
        frontier[cb][ck] = frontier[cb].get(ck, 0) + p
  return live, term


# ---------------------------------------------------------------------------
# engine-side ground truth (reduced configs)
# ---------------------------------------------------------------------------

def project(s, term_kind):
  (hands, rounds, cur, leader, to_act, wins, n_ties, pot,
   owner, bidx, pending, p0) = s
  seqs = [[], [], [], []]
  for cards, rl in rounds:
    for i, c in enumerate(cards):
      seqs[(rl + i) % 4].append(c)
  for i, c in enumerate(cur):
    seqs[(leader + i) % 4].append(c)
  return pack([tuple(q) for q in seqs], leader, wins[0], wins[1], n_ties,
              pot, owner, bidx, int(pending), term_kind)


def engine_truth(n_cards, n_levels, deck):
  live_seq, term_seq = set(), set()
  live_key, term_key = set(), set()

  def dfs(s, seq, term_kind):
    key = project(s, term_kind)
    if t.is_terminal(s):
      term_seq.add(seq)
      term_key.add(key)
      return
    live_seq.add(seq)
    live_key.add(key)
    for a in t.legal_actions(s, n_levels):
      s2 = t.next_state(s, a, n_cards, n_levels)
      tk = 1 if a[0] == 'fold' else (2 if t.is_terminal(s2) else 0)
      lab = (a[0], a[1]) if len(a) > 1 else (a[0],)
      dfs(s2, seq + (lab,), tk)

  hc = t.hand_classes(deck, n_cards)
  for h0 in hc:
    d1 = deck - Counter(h0)
    for h1 in t.hand_classes(d1, n_cards):
      d2 = d1 - Counter(h1)
      for h2 in t.hand_classes(d2, n_cards):
        d3 = d2 - Counter(h2)
        for h3 in t.hand_classes(d3, n_cards):
          dfs(t.initial_state(h0, h1, h2, h3), (), 0)
  return live_seq, term_seq, live_key, term_key


def crosscheck():
  small = Counter({'Z': 1, 'D': 1, '3': 4, 'K': 4, 'J': 4})
  tiny = Counter({'Z': 1, '3': 4, 'K': 4})
  ok_all = True
  for (nc, nl, dk, label) in [
      (1, 1, tiny, "1 card, 1 level, tiny deck"),
      (1, 4, small, "1 card, 4 levels, small deck"),
      (2, 2, tiny, "2 cards, 2 levels, tiny deck"),
      (2, 4, tiny, "2 cards, 4 levels, tiny deck"),
  ]:
    t0 = time.time()
    ls, ts, lk, tk = engine_truth(nc, nl, dk)
    blive, bterm = run_bfs_collect(nc, nl, dk)
    ok = (set(blive) == lk and set(bterm) == tk
          and sum(blive.values()) == len(ls)
          and sum(bterm.values()) == len(ts))
    ok_all &= ok
    print(f"{label}: engine live_states={len(lk):,} term_states={len(tk):,} "
          f"live_hists={len(ls):,} term_hists={len(ts):,} | "
          f"BFS {len(blive):,}/{len(bterm):,}/"
          f"{sum(blive.values()):,}/{sum(bterm.values()):,} | "
          f"{'MATCH ✓' if ok else '*** MISMATCH ***'} ({time.time()-t0:.1f}s)",
          flush=True)
  if not ok_all:
    raise SystemExit(1)


# ---------------------------------------------------------------------------

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--crosscheck", action="store_true")
  ap.add_argument("--run", action="store_true")
  ap.add_argument("--cards", type=int, default=3)
  ap.add_argument("--levels", type=int, default=4)
  ap.add_argument("--deck", default="full", choices=["full", "small", "tiny"])
  ap.add_argument("--procs", type=int, default=11)
  ap.add_argument("--ckpt", default=CKPT)
  args = ap.parse_args()
  if args.crosscheck:
    crosscheck()
  if args.run:
    deck = {"full": t.DECK,
            "small": Counter({'Z': 1, 'D': 1, '3': 4, 'K': 4, 'J': 4}),
            "tiny": Counter({'Z': 1, '3': 4, 'K': 4})}[args.deck]
    c = run_bfs(args.cards, args.levels, deck, args.procs, ckpt_dir=args.ckpt)
    print("FINAL " + json.dumps(c, indent=2), flush=True)


if __name__ == "__main__":
  main()
