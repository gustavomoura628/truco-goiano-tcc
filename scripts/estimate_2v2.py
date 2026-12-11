#!/usr/bin/env python3
"""Bracket the 2v2 infoset count: stratified exact subsample, LIVE stats every minute."""
import os, sys, random, time, json
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import truco_2v2 as t

def run_task(arg):
    agent, hA, hB = arg
    t0 = time.time()
    s = t.lazy_subproblem(agent, hA, hB, 3, 4, True, t.DECK)
    return agent, len(s), time.time() - t0

def stats(allsizes, times, N, rng, done, K, el):
    a = np.array(allsizes, dtype=float)
    k = len(a)
    boots = [float(np.mean(rng.choices(allsizes, k=k))) * N for _ in range(500)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    est = float(np.mean(a)) * N
    DUP = 0.12  # placeholder dup factor; exact measurement printed at the end
    print(json.dumps({
        "done": f"{done}/{K}", "elapsed_s": round(el),
        "mean/task": round(float(np.mean(a)),1), "median": float(np.median(a)),
        "p90": float(np.percentile(a,90)), "max": float(np.max(a)),
        "SUM_est_M": round(est/1e6,1), "ci95_M": [round(lo/1e6,1), round(hi/1e6,1)],
        "UNIQUE_bracket_M": [round(est*(1-DUP)/1e6,1), round(est/1e6,1)],
        "s/task": round(float(np.mean(times)),1),
        "full_run_ETA_h": round(float(np.mean(times))*N/11/3600,1),
    }), flush=True)

def main():
    hc = t.hand_classes(t.DECK, 3)
    all_tasks = [(a, hA, hB) for a in (0, 1) for hA in hc for hB in hc]
    N = len(all_tasks)
    rng = random.Random(2024)
    K = 400
    sample = rng.sample(all_tasks, K)
    print(f"LIVE estimator: {K}/{N} subproblems, 11 procs, stats every ~60s", flush=True)
    t0 = time.time(); last = t0
    allsizes = []; times = []
    done = 0
    with Pool(11) as pool:
        for agent, n, dt in pool.imap_unordered(run_task, sample, chunksize=1):
            allsizes.append(n); times.append(dt); done += 1
            stats(allsizes, times, N, rng, done, K, time.time() - t0)
    stats(allsizes, times, N, rng, done, K, time.time() - t0)
    print("FINAL sample stats above. Measuring exact dup factor (2-card/4-level/full-deck)...", flush=True)
    t1 = time.time()
    hc2 = t.hand_classes(t.DECK, 2)
    tot = 0; uniq = [set(), set()]; n2 = 0
    for agent in (0,1):
        for hA in hc2:
            for hB in hc2:
                s = t.lazy_subproblem(agent, hA, hB, 2, 4, True, t.DECK)
                tot += len(s); uniq[agent] |= s; n2 += 1
                if n2 % 1000 == 0:
                    u = len(uniq[0]) + len(uniq[1])
                    print(f"  dup progress {n2}/{2*len(hc2)**2}: sum={tot:,} uniq={u:,} dup={1-u/tot:.4f}", flush=True)
    u = len(uniq[0]) + len(uniq[1])
    dup = 1 - u/tot
    est = float(np.mean(allsizes)) * N
    print(json.dumps({"dup_factor_exact": round(dup,4), "midcfg_sum": tot,
                      "midcfg_unique": u, "dup_seconds": round(time.time()-t1,1)}, indent=2))
    print(f"FINAL BRACKET: unique total in [{est*(1-dup)/1e6:.1f}M, {est/1e6:.1f}M]")

if __name__ == "__main__":
    main()
