#!/usr/bin/env python3
"""Gera as 10 figuras oficiais em PT-BR (300 DPI) do TCC em figures/out/.

Uso:
    python3 figures/make_thesis_figures.py

Fontes de dados (em results/):
  - results/small_scale/{result_*c1*.json,nr_deepcfr_E6.json}
  - results/{lbr_vec_gpu.json,lbr_leak.json,lbr_overnight.json,rr_overnight_v2.json,rr_by_seat.json}
  - results/{search_vs_field.json,search_vs_field_deepcfr.json}
  - results/search_grid/{h2h.jsonl,lbr.jsonl,matrix.jsonl}
  - results/train_curves/*.jsonl.gz
"""

import gzip
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

TRAIN_CURVES = {
    "2026-09-14_ppo-long-v1": "ppo_base_eval.jsonl.gz",
    "2026-09-14_ppo-long-v2-pool-magnet": "ppo_pool_eval.jsonl.gz",
    "2026-09-15_ppo-anneal-a": "ppo_decay_eval.jsonl.gz",
    "2026-09-15_ppo-anneal-m": "ppo_decay_kl_eval.jsonl.gz",
    "2026-09-15_ppo-exploit-long-v1": "explorador_rl_curve.jsonl.gz",
}


def run_path(run_id, filename=""):
    if run_id == "2026-09-28_search-grid":
        return os.path.join(RESULTS, "search_grid", filename)
    return os.path.join(RESULTS, filename)


def os_path(filename):
    return os.path.join(RESULTS, "small_scale", filename)


# ---------------------------------------------------------------------------
# Estilo tipográfico e paleta (daltônico-segura, fundo branco, 300 DPI)
# ---------------------------------------------------------------------------
C = dict(
    blue="#1f6fb8",      # PPO-Base / positivo / pé
    orange="#d95f02",    # PPO-Pool / mão
    teal="#1b9e77",      # PPO-Decay / bayes β=3
    amber="#d49a00",     # PPO-Decay+KL
    magenta="#c51b8a",   # Explorador-RL / bayes β=30
    violet="#6a3d9a",    # Deep CFR
    red="#c9302c",       # PPO-Inverso / negativo / vazamento
    slate="#4a5568",     # Neutro escuro
)
INK = "#111111"
INK2 = "#444444"
MUTED = "#767676"
GRID = "#e5e5e5"
WHITE = "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.85,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.75,
    "axes.axisbelow": True,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "legend.frameon": True,
    "legend.facecolor": WHITE,
    "legend.edgecolor": "#dcdcdc",
    "legend.framealpha": 0.92,
    "legend.fontsize": 10.0,
})

POL_META = {
    "ppo_base_search1024": ("PPO-Base + Busca (K=1.024)", C["teal"]),
    "ppo_long_v1": ("PPO-Base", C["blue"]),
    "ppo_long_v2": ("PPO-Pool", C["orange"]),
    "ppo_anneal_a": ("PPO-Decay", C["teal"]),
    "ppo_anneal_m": ("PPO-Decay+KL", C["amber"]),
    "ppo_exploit_v1": ("Explorador-RL", C["magenta"]),
    "ppo_loser": ("PPO-Inverso", C["red"]),
    "deepcfr": ("Deep CFR", C["violet"]),
    "maxcard-fold": ("MaxCard-Fold", MUTED),
    "maxcard-p10": ("MaxCard-p10", MUTED),
    "trucorunner": ("TrucoRunner", MUTED),
    "maxcard-p50": ("MaxCard-p50", MUTED),
    "maxcard-p90": ("MaxCard-p90", MUTED),
    "maxcard": ("MaxCard", MUTED),
    "random": ("Random", MUTED),
    "maniac": ("Maniac", MUTED),
}

SHORT_PT = {
    "ppo_long_v2": "PPO-Pool",
    "ppo_long_v1": "PPO-Base",
    "ppo_exploit_v1": "Explorador-RL",
    "deepcfr": "Deep CFR",
    "trucorunner": "TrucoRunner",
    "random": "Random",
    "maxcard": "MaxCard",
    "maniac": "Maniac",
    "ppo_loser": "PPO-Inverso",
}


def fmt_pt_dec(x, digits=1):
    return f"{x:.{digits}f}".replace(".", ",")


def save_fig(fig, filename):
    path = os.path.join(OUT, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor=WHITE)
    plt.close(fig)
    print(f"[OK] {path}")


def load_train_log(run_id):
    p = os.path.join(RESULTS, "train_curves", TRAIN_CURVES[run_id])
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.startswith("{")]


def smooth(y, k):
    y = np.asarray(y, dtype=float)
    k = max(1, min(k, len(y)))
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = np.empty_like(y)
    for i in range(len(y)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


# ---------------------------------------------------------------------------
# Carregadores e agregadores da grade de busca (2026-09-28_search-grid)
# ---------------------------------------------------------------------------
def load_grid_jsonl(exp):
    p = run_path("2026-09-28_search-grid", f"{exp}.jsonl")
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def cell_key(cell):
    rule = cell["rule"]
    beta = None if rule == "argmax" else float(cell.get("beta", 1.0))
    return (rule, beta, int(cell["K"]))


def pool_h2h(rows):
    acc = {}
    for r in rows:
        k = cell_key(r["cell"])
        n = r["n"]
        half = n // 2
        m = r["mpd"] / 1000.0
        var_pair = (r["ci95_paired"] / 1000.0 / 1.96 * 2.0 * math.sqrt(half)) ** 2
        d = acc.setdefault(k, {"n": 0, "half": 0, "sum": 0.0, "ss": 0.0, "mao": 0.0, "pe": 0.0, "blocks": 0})
        d["n"] += n
        d["half"] += half
        d["sum"] += m * n
        d["mao"] += r["mpd_as_mao"] / 1000.0 * half
        d["pe"] += r["mpd_as_pe"] / 1000.0 * half
        d["ss"] += (var_pair + (2.0 * m) ** 2) * half
        d["blocks"] += 1
    out = {}
    for k, d in acc.items():
        mean = d["sum"] / d["n"]
        var_pair = max(d["ss"] / d["half"] - (2.0 * mean) ** 2, 0.0)
        out[k] = {
            "mpd": 1000.0 * mean,
            "ci": 1000.0 * 1.96 * math.sqrt(var_pair) / (2.0 * math.sqrt(d["half"])),
            "mao": 1000.0 * d["mao"] / d["half"],
            "pe": 1000.0 * d["pe"] / d["half"],
            "n": d["n"],
            "blocks": d["blocks"],
        }
    return out


def pool_lbr(rows):
    acc = {}
    for r in rows:
        k = cell_key(r["cell"])
        d = acc.setdefault(k, {"mao": [], "pe": [], "blocks": 0})
        d["blocks"] += 1
        for seat in ("mao", "pe"):
            n = r["n_pairs"]
            m = r[f"lbr_{seat}"]
            sd = r[f"ci95_{seat}"] * math.sqrt(n) / 1.96
            d[seat].append((n, m, sd))
    out = {}
    for k, d in acc.items():
        o = {"blocks": d["blocks"]}
        for seat in ("mao", "pe"):
            n = sum(x[0] for x in d[seat])
            m = sum(x[0] * x[1] for x in d[seat]) / n
            var = sum(x[0] * (x[2] ** 2 + x[1] ** 2) for x in d[seat]) / n - m ** 2
            o[seat] = m
            o[f"ci_{seat}"] = 1.96 * math.sqrt(max(var, 0.0)) / math.sqrt(n)
            o[f"n_{seat}"] = n
        o["mean"] = 0.5 * (o["mao"] + o["pe"])
        o["ci_mean"] = 0.5 * math.hypot(o["ci_mao"], o["ci_pe"])
        out[k] = o
    return out


def vlab(v):
    if v == "bare":
        return "bare"
    s = f"K{v['K']}-{v['rule']}"
    if v["rule"] != "argmax":
        s += f"-b{v['beta']:g}"
    return s


def pool_matrix(rows, dfn_bp=None):
    acc = {}
    for r in rows:
        if r["cell"].get("dfn_bp") != dfn_bp:
            continue
        k = (vlab(r["cell"]["att"]), vlab(r["cell"]["dfn"]))
        d = acc.setdefault(k, {
            "n": 0, "half": 0, "sum": 0.0, "ss": 0.0, "blocks": 0,
            "att": r["cell"]["att"], "dfn": r["cell"]["dfn"],
        })
        n = r["n"]
        half = n // 2
        m = r["mpd"] / 1000.0
        var_pair = (r["ci95_paired"] / 1000.0 / 1.96 * 2.0 * math.sqrt(half)) ** 2
        d["n"] += n
        d["half"] += half
        d["sum"] += m * n
        d["ss"] += (var_pair + (2.0 * m) ** 2) * half
        d["blocks"] += 1
    out = {}
    for k, d in acc.items():
        mean = d["sum"] / d["n"]
        var_pair = max(d["ss"] / d["half"] - (2.0 * mean) ** 2, 0.0)
        out[k] = {
            "mpd": 1000.0 * mean,
            "ci": 1000.0 * 1.96 * math.sqrt(var_pair) / (2.0 * math.sqrt(d["half"])),
            "blocks": d["blocks"],
            "att": d["att"],
            "dfn": d["dfn"],
        }
    return out


def grid_series(data, rule, beta, key="mpd", ci="ci"):
    pts = sorted(
        (k[2], data[k][key], data[k][ci])
        for k in data
        if k[0] == rule and k[1] == beta
    )
    return [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]


def mseries(mat, side, fixed, rule, beta):
    pts = []
    for (_, _), v in mat.items():
        sw, fx = (v["att"], v["dfn"]) if side == "att" else (v["dfn"], v["att"])
        if fx != fixed or sw == "bare":
            continue
        if sw["rule"] == rule and (rule == "argmax" or float(sw["beta"]) == beta):
            pts.append((int(sw["K"]), v["mpd"], v["ci"]))
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]


# ===========================================================================
# FIGURA 1: Convergência exata de NashConv no subjogo de 1 carta e 1 aposta
# ===========================================================================
def make_fig01():
    # Nota: result_*c1*.json armazena [iter, nashconv]; nr_deepcfr_E6.json armazena
    # [iter, exploitability], sendo NashConv = 2 * exploitability em jogo soma-zero de 2 jogadores.
    specs = [
        ("result_c1_b1_cfrplus.json", 1.0, "CFR+ (400 iter.)", C["blue"], "o", "-"),
        ("result_c1_b1_cfr.json", 1.0, "CFR tradicional (100 iter.)", C["orange"], "s", "-"),
        ("nr_deepcfr_E6.json", 2.0, "Deep CFR (800 iter.)", C["violet"], "^", "-"),
        ("result_ext_mccfr_c1_b1_h0.json", 1.0, "MCCFR — amostragem externa (30k)", C["teal"], "D", "--"),
        ("result_out_mccfr_c1_b1_h0.json", 1.0, "MCCFR — amostragem de resultado (30k)", C["red"], "v", "-."),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    endpoints = []
    for fname, scale, label, col, mk, ls in specs:
        fpath = os_path(fname)
        if not os.path.exists(fpath):
            continue
        d = json.load(open(fpath, encoding="utf-8"))
        xs = np.array([p[0] for p in d["curve"]], dtype=float)
        ys = np.array([p[1] * scale for p in d["curve"]], dtype=float)
        markevery = max(1, len(xs) // 10)
        ax.plot(xs, ys, color=col, lw=2.0, ls=ls, marker=mk, ms=4.8, markevery=markevery, label=label)
        endpoints.append((xs[-1], ys[-1], col, fname))

    # Rótulos limpos nos pontos finais (sem sobreposição)
    end_offsets = {
        "result_c1_b1_cfrplus.json": (8, 0, "left", "center"),
        "result_c1_b1_cfr.json": (-4, -14, "center", "top"),
        "nr_deepcfr_E6.json": (8, -2, "left", "center"),
        "result_ext_mccfr_c1_b1_h0.json": (7, 0, "left", "center"),
        "result_out_mccfr_c1_b1_h0.json": (7, 0, "left", "center"),
    }
    for x_end, y_end, col, fname in endpoints:
        dx, dy, ha, va = end_offsets[fname]
        val_txt = f"{y_end:.4f}".replace(".", ",") if y_end < 0.005 else f"{y_end:.3f}".replace(".", ",")
        ax.annotate(
            val_txt,
            xy=(x_end, y_end),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10.2,
            fontweight="bold",
            color=col,
            ha=ha,
            va=va,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 180000)
    ax.set_ylim(2e-4, 2.2)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["1", "10", "100", "1.000", "10.000"])
    ax.set_xlabel("Iterações (escala log)")
    ax.set_ylabel("NashConv exato (pontos/mão, escala log)")
    ax.grid(True, which="major", color=GRID, lw=0.75)
    ax.grid(True, which="minor", color="#f2f2f2", lw=0.45)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.53, 1.04),
        ncol=2, frameon=False, fontsize=9.6, columnspacing=1.2, handlelength=1.8,
    )
    fig.suptitle(
        "Convergência exata no subjogo de 1 carta e 1 nível de aposta (2.099 infosets)",
        x=0.02, y=1.105, ha="left", fontsize=12.0, fontweight="bold", color=INK,
    )
    save_fig(fig, "fig01_cfr_1card.png")


# ===========================================================================
# FIGURA 2: Escada de exploitabilidade (LBR) de todas as políticas
# ===========================================================================
def make_fig02(L1):
    ladder = json.load(open(run_path("2026-09-14_lbr-baseline-ladder", "lbr_vec_gpu.json"), encoding="utf-8"))
    leak = json.load(open(run_path("2026-09-16_lbr-leak-decomposition", "lbr_leak.json"), encoding="utf-8"))
    over = json.load(open(run_path("2026-09-15_ppo-exploit-long-v1", "lbr_overnight.json"), encoding="utf-8"))

    by_pol = {}
    for src in (ladder, leak, over):
        for k, v in src.items():
            if "/ex" in k and isinstance(v, dict):
                pol, ex = k.split("/")
                by_pol.setdefault(pol, {})[ex] = (v["lbr_mpd"], v["ci95"])

    # Nota: ex1 = explorador no assento 1 -> política defende como MÃO (assento 0)
    #       ex0 = explorador no assento 0 -> política defende como PÉ (assento 1)
    rows = []
    for pol, d in by_pol.items():
        mao, ci_m = d["ex1"]
        pe, ci_p = d["ex0"]
        mean = 0.5 * (mao + pe)
        ci = 0.5 * math.hypot(ci_m, ci_p)
        rows.append((pol, mean, ci, mao, pe))

    # Adiciona PPO-Base + Busca K=1024 (argmax) da grade agregada (5.120 pares/assento)
    s1024 = L1[("argmax", None, 1024)]
    print(
        f"[fig02] K=1024 argmax: mean={s1024['mean']:.2f}±{s1024['ci_mean']:.2f}, "
        f"mao={s1024['mao']:.2f}±{s1024['ci_mao']:.2f}, pe={s1024['pe']:.2f}±{s1024['ci_pe']:.2f}"
    )
    rows.append(("ppo_base_search1024", s1024["mean"], s1024["ci_mean"], s1024["mao"], s1024["pe"]))
    rows.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(8.0, 6.5))
    ax.axvspan(-320, 0, color="#eef5fc", alpha=0.85, zorder=0)
    ax.axvline(0, color=INK2, lw=0.9, zorder=1)
    ax.axvline(1000, color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=1)

    for i, (pol, mean, ci, mao, pe) in enumerate(rows):
        label, col = POL_META[pol]
        # Linha horizontal ligando pé e mão (deslocada levemente abaixo)
        ax.plot([pe, mao], [i + 0.25, i + 0.25], color="#bbbbbb", lw=1.2, zorder=2)
        ax.plot(mao, i + 0.25, "^", color=C["orange"], ms=5.0, zorder=4)
        ax.plot(pe, i + 0.25, "v", color=C["blue"], ms=5.0, zorder=4)
        # Média ± IC 95%
        ax.errorbar(
            mean, i - 0.05, xerr=ci, fmt="o", color=col, ecolor=col,
            elinewidth=1.8, capsize=2.4, ms=6.4, zorder=5,
        )
        # Rótulo numérico da média sem colidir com marcadores nem bordas
        if mean > 4500:
            ax.text(mean * 0.78, i - 0.05, f"{mean:.0f}", va="center", ha="right", fontsize=10.2, fontweight="bold", color=INK)
        elif mean < 0:
            lbl_neg = f"{mean:+.0f}".replace("-", "−")
            ax.text(mean - ci - 16, i - 0.07, lbl_neg, va="center", ha="right", fontsize=10.2, fontweight="bold", color=col)
        else:
            # Coloca à direita do máximo entre (mean+ci) e um pequeno deslocamento
            x_txt = max(mean + ci, mean) * (1.12 if mean >= 200 else 1.0) + (20 if mean < 200 else 0)
            if pol == "ppo_long_v1":
                x_txt = 315
            elif pol == "ppo_long_v2":
                x_txt = 340
            elif pol == "deepcfr":
                x_txt = 3050
            elif pol == "ppo_loser":
                x_txt = 4200
            ax.text(x_txt, i - 0.05, f"{mean:.0f}", va="center", ha="left", fontsize=10.2,
                    fontweight="bold" if pol in ("ppo_long_v1", "ppo_long_v2", "deepcfr", "ppo_loser") else "normal",
                    color=INK)

    ax.set_xscale("symlog", linthresh=200, linscale=0.65)
    ticks = [-200, 0, 100, 200, 500, 1000, 2000, 5000]
    ax.set_xlim(-310, 10500)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["−200", "0", "100", "200", "500", "1.000", "2.000", "5.000"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([POL_META[r[0]][0] for r in rows], color=INK, fontsize=10.5)
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.20, -1.30)
    ax.grid(axis="y", visible=False)

    ax.text(1000, -0.85, "MaxCard-Fold (1.000 mp/d)", color=INK2, fontsize=10.0, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc=WHITE, ec="none", alpha=0.88))
    ax.text(-155, -0.85, "LBR perde (< 0)", color=C["blue"], fontsize=9.8, ha="center", va="center", style="italic")

    # Legenda compacta dos marcadores no canto inferior esquerdo (amplo espaço vazio)
    h_mean = plt.Line2D([0], [0], marker="o", color=INK2, lw=1.5, ms=6.2, label="Média ± IC 95%")
    h_mao = plt.Line2D([0], [0], marker="^", color="none", markerfacecolor=C["orange"], markeredgecolor=C["orange"], ms=6.0, label="Mão (assento 0)")
    h_pe = plt.Line2D([0], [0], marker="v", color="none", markerfacecolor=C["blue"], markeredgecolor=C["blue"], ms=6.0, label="Pé (assento 1)")
    ax.legend(handles=[h_mean, h_mao, h_pe], loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=10.0, handletextpad=0.5)

    ax.set_xlabel("LBR — ganho da melhor resposta local (mp/d; menor = mais próximo do equilíbrio)")
    ax.set_title("Escada de exploitabilidade (LBR) de todas as políticas no Truco 2v2", loc="left", fontsize=12.5, pad=10)
    save_fig(fig, "fig02_lbr_escada.png")


# ===========================================================================
# FIGURA 3: Evolução do LBR durante o treino de autojogo PPO
# ===========================================================================
def make_fig03():
    runs = [
        ("2026-09-14_ppo-long-v1", "ppo_long_v1"),
        ("2026-09-14_ppo-long-v2-pool-magnet", "ppo_long_v2"),
        ("2026-09-15_ppo-anneal-a", "ppo_anneal_a"),
        ("2026-09-15_ppo-anneal-m", "ppo_anneal_m"),
    ]
    logs = {k: load_train_log(r) for r, k in runs}

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 4.5), sharey=True, gridspec_kw={"wspace": 0.16})
    panels = [
        ("lbr_mean", "Média dos assentos"),
        ("lbr_ex1", "Mão (assento 0)"),
        ("lbr_ex0", "Pé (assento 1)"),
    ]
    for idx, (ax, (key, title)) in enumerate(zip(axes, panels)):
        for k, rows in logs.items():
            ev = [x for x in rows if "lbr_mean" in x]
            t = np.array([x["elapsed_s"] for x in ev], dtype=float) / 3600.0
            y = np.array([x[key] for x in ev], dtype=float)
            lab, col = POL_META[k]
            ax.plot(t, y, color=col, lw=0.55, alpha=0.20)
            ax.plot(t, smooth(y, 10), color=col, lw=2.0, label=lab)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0.25, color=MUTED, lw=0.9, ls=":")
        ax.set_xlim(0, 11.0)
        ax.set_ylim(-40, 560)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_xlabel("Tempo de treino (h, RTX 3090)")
        ax.set_title(title, loc="left", fontsize=12.0, pad=7)

    axes[0].set_ylabel("LBR durante o treino (mp/d)")
    axes[0].annotate(
        "Platô em ~15 min",
        xy=(0.25, 240),
        xytext=(1.1, 490),
        fontsize=10.0,
        color=INK2,
        arrowprops=dict(arrowstyle="->", color=INK2, lw=1.0, connectionstyle="arc3,rad=0.18"),
    )
    axes[0].annotate(
        "PPO-Decay piora\n(211 → 294)",
        xy=(8.4, 322),
        xytext=(4.2, 395),
        fontsize=9.8,
        color=C["teal"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C["teal"], lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
        ncol=4, frameon=False, fontsize=10.5, columnspacing=1.0, handlelength=1.6,
    )
    fig.suptitle(
        "Autojogo PPO: exploitabilidade (LBR) ao longo do treinamento (média móvel de 10 avaliações)",
        x=0.01, y=1.12, ha="left", fontsize=13.0, fontweight="bold", color=INK,
    )
    save_fig(fig, "fig03_ppo_treino.png")


# ===========================================================================
# FIGURA 4: Explorador-RL vs. PPO-Base congelado + extrapolação computacional
# ===========================================================================
def make_fig04():
    ex = load_train_log("2026-09-15_ppo-exploit-long-v1")
    rr = json.load(open(run_path("2026-09-15_ppo-exploit-long-v1", "rr_overnight_v2.json"), encoding="utf-8"))
    leak = json.load(open(run_path("2026-09-16_lbr-leak-decomposition", "lbr_leak.json"), encoding="utf-8"))

    lbr_v1 = 0.5 * (leak["ppo_long_v1/ex0"]["lbr_mpd"] + leak["ppo_long_v1/ex1"]["lbr_mpd"])  # 194.35
    match_mpd = rr["ppo_exploit_v1|ppo_long_v1"]["mpd"]          # 356.05
    match_ci = rr["ppo_exploit_v1|ppo_long_v1"]["ci95_paired"]   # 34.51

    t = np.array([x["elapsed_s"] for x in ex], dtype=float) / 3600.0
    y = np.array([x["train_vs_pool"] for x in ex], dtype=float)

    # Bins de 5 minutos (descarta os primeiros 15 min = 0,25 h)
    nb = int(t[-1] / (5.0 / 60.0))
    tb, yb = [], []
    for i in range(nb):
        m = (t >= i * 5.0 / 60.0) & (t < (i + 1) * 5.0 / 60.0)
        if np.any(m) and t[m].mean() > 0.25:
            tb.append(t[m].mean())
            yb.append(y[m].mean())
    tb, yb = np.array(tb), np.array(yb)

    f_pow = lambda tt, A, B, c: A - B * (tt ** (-c))
    f_log = lambda tt, a, b: a + b * np.log(tt)
    p_pow, _ = curve_fit(f_pow, tb, yb, p0=[450.0, 150.0, 0.2], maxfev=30000)
    p_log, _ = curve_fit(f_log, tb, yb, p0=[300.0, 25.0])
    rmse_pow = float(np.sqrt(np.mean((f_pow(tb, *p_pow) - yb) ** 2)))
    rmse_log = float(np.sqrt(np.mean((f_log(tb, *p_log) - yb) ** 2)))

    # Figura 4a: curva de treino do Explorador-RL vs. PPO-Base congelado
    fig1, ax1 = plt.subplots(figsize=(7.6, 4.4))
    ax1.plot(t, y, color=C["magenta"], lw=0.45, alpha=0.22)
    ax1.plot(t, smooth(y, 100), color=C["magenta"], lw=2.2, label="Explorador-RL (média móvel, 100 atual.)")
    ax1.axhline(lbr_v1, color=C["blue"], lw=1.4, ls=(0, (4, 3)))
    ax1.text(12.2, lbr_v1 - 12, f"LBR de precisão (PPO-Base) = {lbr_v1:.0f} mp/d",
             color=C["blue"], fontsize=10.2, ha="right", va="top", fontweight="bold")
    ax1.axhline(match_mpd, color=INK, lw=1.35, ls=(0, (2, 2)))
    ax1.text(12.2, match_mpd + 10, f"Duelo espelhado (32k mãos): +{match_mpd:.0f} ± {match_ci:.0f}",
             color=INK, fontsize=10.2, ha="right", va="bottom", fontweight="bold")
    ax1.axhline(0, color=INK2, lw=0.8)
    ax1.set_xlim(0, 12.5)
    ax1.set_ylim(-60, 435)
    ax1.set_xlabel("Tempo de treino do Explorador-RL (h, RTX 3090)")
    ax1.set_ylabel("Ganho contra PPO-Base congelado (mp/d)")
    ax1.set_title("Explorador-RL supera o LBR de PPO-Base em ~1,8×", loc="left", fontsize=12.2, pad=8)
    ax1.legend(loc="lower right", fontsize=9.8)
    save_fig(fig1, "fig04a_explorador_curva.png")

    # Figura 4b: extrapolação lei de potência vs. logarítmica
    fig2, ax2 = plt.subplots(figsize=(7.6, 4.5))
    tt = np.logspace(np.log10(0.25), np.log10(1600.0), 400)
    ax2.plot(tb, yb, "o", color=C["magenta"], ms=4.6, alpha=0.68, mec=WHITE, mew=0.35,
             label="Dados observados (médias de 5 min)")
    ax2.plot(
        tt, f_pow(tt, *p_pow), color=C["blue"], lw=2.2,
        label=f"Lei de potência saturante (A ≈ {p_pow[0]:.0f}, RMSE {fmt_pt_dec(rmse_pow)})",
    )
    ax2.plot(
        tt, f_log(tt, *p_log), color=C["orange"], lw=2.1, ls=(0, (5, 2.5)),
        label=f"Curva logarítmica (b = {p_log[1]:.0f}, RMSE {fmt_pt_dec(rmse_log)})",
    )
    ax2.axhline(p_pow[0], color=C["blue"], lw=1.05, ls=":")
    ax2.text(35, p_pow[0] + 6, f"Assíntota (lei de potência) ≈ {p_pow[0]:.0f} mp/d",
             color=C["blue"], fontsize=10.0, ha="center", va="bottom", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec="none", alpha=0.88))

    ax2.axvline(12.25, color=INK2, lw=1.0, ls="--")
    ax2.text(10.8, 255, "Fim\n12,3 h", color=INK2, fontsize=9.6, ha="right", va="bottom")

    for h, tag in ((122.5, "10×"), (1225.0, "100×")):
        ax2.axvline(h, color="#cccccc", lw=1.0, ls="-")
        vp = f_pow(h, *p_pow)
        vl = f_log(h, *p_log)
        ax2.text(
            h * 0.88, 255, f"{tag}\npot: {vp:.0f}\nlog: {vl:.0f}",
            color=INK2, fontsize=9.6, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec="none", alpha=0.85),
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.24, 1750)
    ax2.set_ylim(246, 555)
    ax2.set_xticks([0.5, 1, 3, 10, 30, 100, 300, 1000])
    ax2.set_xticklabels(["0,5", "1", "3", "10", "30", "100", "300", "1.000"])
    ax2.set_xlabel("Tempo de treino do Explorador-RL (h, escala log)")
    ax2.set_ylabel("Ganho previsto contra PPO-Base (mp/d)")
    ax2.set_title("Extrapolação do Explorador-RL para 10× e 100× de computação", loc="left", fontsize=12.2, pad=8)
    ax2.legend(loc="upper left", fontsize=9.6)
    save_fig(fig2, "fig04b_explorador_extrapolacao.png")


# ===========================================================================
# FIGURA 5: Decomposição de vazamento por categoria de mão × assento
# ===========================================================================
def make_fig05():
    leak = json.load(open(run_path("2026-09-16_lbr-leak-decomposition", "lbr_leak.json"), encoding="utf-8"))
    type_pt = {
        "no raise (card play only)": "Sem truco (só cartas)",
        "exploiter raised first -> showdown": "LBR trucou → confronto",
        "exploiter raised first -> exploiter folds": "LBR trucou → LBR correu",
        "exploiter raised first -> defender folds": "LBR trucou → política correu",
        "defender raised first -> showdown": "Política trucou → confronto",
        "defender raised first -> exploiter folds": "Política trucou → LBR correu",
        "defender raised first -> defender folds": "Política trucou → política correu",
    }
    pols = [("ppo_long_v1", "PPO-Base"), ("ppo_long_v2", "PPO-Pool"), ("deepcfr", "Deep CFR")]

    fig, axes = plt.subplots(
        3, 2, figsize=(8.8, 8.6), sharey=True,
        gridspec_kw={"hspace": 0.44, "wspace": 0.18},
    )

    for i, (pol, lab) in enumerate(pols):
        is_dcfr = (pol == "deepcfr")
        for j, ex_key in enumerate(("ex1", "ex0")):
            ax = axes[i, j]
            L = leak[f"{pol}/{ex_key}"]["leak"]
            names = [type_pt[t["type"]] for t in L["by_type"]]
            vals = [t["contrib_mpd"] for t in L["by_type"]]
            freqs = [t["freq"] for t in L["by_type"]]
            cols = [C["red"] if v > 0 else C["blue"] for v in vals]

            ax.barh(range(len(vals)), vals, color=cols, height=0.62, edgecolor="none")
            ax.axvline(0, color=INK2, lw=0.85)

            xlim = (-2600, 4800) if is_dcfr else (-1300, 1150)
            pad = 100 if is_dcfr else 28
            ax.set_xlim(*xlim)

            for y_idx, (v, f_) in enumerate(zip(vals, freqs)):
                txt = f"{v:+.0f} ({100 * f_:.0f}%)".replace("-", "−")
                ha = "left" if v >= 0 else "right"
                ax.text(v + (pad if v >= 0 else -pad), y_idx, txt,
                        va="center", ha=ha, fontsize=9.6, color=INK)

            ax.set_yticks(range(len(vals)))
            ax.set_yticklabels(names, fontsize=10.4, color=INK)
            ax.grid(axis="y", visible=False)

            seat_str = "Mão" if ex_key == "ex1" else "Pé"
            ax.set_title(f"{lab} — {seat_str} (LBR = {L['lbr_mpd']:.0f} mp/d)", loc="left", fontsize=11.0, pad=6)
            if i == 2:
                ax.set_xlabel("Contribuição (mp/d) [escala 4×]", fontsize=10.5)
            elif i == 1:
                ax.set_xlabel("Contribuição (mp/d)", fontsize=10.5)

    axes[0, 0].invert_yaxis()
    h_pos = mpatches.Patch(color=C["red"], label="Vazamento (LBR ganha pontos)")
    h_neg = mpatches.Patch(color=C["blue"], label="Defesa ganha pontos")
    fig.legend(handles=[h_pos, h_neg], loc="upper center", bbox_to_anchor=(0.56, 1.005), ncol=2, frameon=False, fontsize=10.5)
    fig.suptitle(
        "Decomposição do LBR por desfecho da mão (barras somam o LBR; % = frequência)",
        x=0.01, y=1.045, ha="left", fontsize=12.4, fontweight="bold", color=INK,
    )
    save_fig(fig, "fig05_decomposicao_vazamento.png")


# ===========================================================================
# FIGURA 6: Mapa de calor 9×9 do torneio todos-contra-todos por assento
# ===========================================================================
def make_fig06():
    rrs = json.load(open(run_path("2026-09-28_round-robin-by-seat", "rr_by_seat.json"), encoding="utf-8"))
    order = [
        "ppo_long_v2", "ppo_long_v1", "ppo_exploit_v1", "deepcfr",
        "trucorunner", "random", "maxcard", "maniac", "ppo_loser",
    ]
    N = len(order)
    F1 = np.array([[rrs[f"{a}|{b}"]["mpd_as_first"] for b in order] for a in order], dtype=float)
    mask = ~np.eye(N, dtype=bool)
    mean_mao = np.array([F1[i, mask[i]].mean() for i in range(N)])
    mean_pe = np.array([(-F1[mask[:, j], j]).mean() for j in range(N)])  # ganho médio da coluna como pé (8 op.)
    print("[fig06] Médias marginais sem autojogo (8 oponentes):")
    for i, pol in enumerate(order):
        print(f"  {pol:16s} | Mão: {mean_mao[i]:+7.2f} ({mean_mao[i]:+.0f}) | Pé: {mean_pe[i]:+7.2f} ({mean_pe[i]:+.0f})")

    cmap = LinearSegmentedColormap.from_list(
        "div_truco", ["#8b1a1a", "#d64541", "#f4f4f2", "#2b7ec1", "#0f4378"]
    )
    norm = TwoSlopeNorm(vmin=-2500, vcenter=0, vmax=2500)

    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    im = ax.imshow(F1, cmap=cmap, norm=norm, aspect="equal")
    ax.grid(False)

    for i in range(N):
        for j in range(N):
            v = F1[i, j]
            dark_cell = abs(norm(v) - 0.5) > 0.30
            ax.text(
                j, i, f"{v:+.0f}", ha="center", va="center", fontsize=9.4,
                color=WHITE if dark_cell else INK,
                fontweight="bold" if i == j else "normal",
            )
        # Borda discreta na diagonal (autojogo)
        rect = mpatches.Rectangle((i - 0.49, i - 0.49), 0.98, 0.98, fill=False, edgecolor=INK, lw=1.25)
        ax.add_patch(rect)

    # Margens: média como mão (à direita) e média como pé (embaixo)
    ax.axvline(N - 0.5, color=INK2, lw=1.1)
    ax.axhline(N - 0.5, color=INK2, lw=1.1)
    for i, v in enumerate(mean_mao):
        ax.text(N - 0.16, i, f"{v:+.0f}".replace("-", "−"), va="center", ha="left", fontsize=9.8,
                fontweight="bold", color=C["blue"] if v > 0 else C["red"])
    ax.text(N - 0.16, -0.58, "Média mão\n(8 op.)", ha="left", va="bottom", fontsize=9.2, fontweight="bold", color=INK2)

    for j, v in enumerate(mean_pe):
        ax.text(j, N - 0.18, f"{v:+.0f}".replace("-", "−"), va="top", ha="center", fontsize=9.8,
                fontweight="bold", color=C["blue"] if v > 0 else C["red"])
    ax.text(-0.62, N - 0.24, "Média pé\n(8 op.)", ha="right", va="top", fontsize=9.2, fontweight="bold", color=INK2)

    labels = [SHORT_PT[k] for k in order]
    ax.set_xticks(range(N))
    ax.set_xticklabels(labels, rotation=45, ha="left", color=INK, fontsize=10.5)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_yticks(range(N))
    ax.set_yticklabels(labels, color=INK, fontsize=10.5)
    ax.set_xlim(-0.5, N + 1.38)
    ax.set_ylim(N + 0.55, -0.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)

    ax.set_xlabel("Coluna atua como Pé (assento 1 — joga por último)", labelpad=10, fontsize=11.2, fontweight="bold")
    ax.set_ylabel("Linha atua como Mão (assento 0 — abre a 1ª vaza)", labelpad=6, fontsize=11.2, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.03, shrink=0.78)
    cbar.set_label("Ganho da Mão sobre o Pé (mp/d)", fontsize=10.8)
    cbar.ax.tick_params(labelsize=10.0)

    fig.suptitle(
        "Torneio todos-contra-todos por assento (16.384 mãos/célula; diagonal = autojogo)",
        x=0.02, y=1.08, ha="left", fontsize=12.6, fontweight="bold", color=INK,
    )
    save_fig(fig, "fig06_round_robin_assentos.png")


# ===========================================================================
# FIGURA 7: Busca 1-ply — curvas de ganho vs. orçamento K e cruzamento a priori
# ===========================================================================
def make_fig07(H1):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 8.2), gridspec_kw={"hspace": 0.34})

    # Painel A: panorama completo de K ∈ [4, 8192]
    ax1.axhspan(410, 435, color=C["blue"], alpha=0.10, lw=0)
    ax1.axhline(0, color=INK2, lw=0.8)

    curves_a = [
        ("argmax", None, "argmax (guloso)", INK, "-", "o"),
        ("bayes", 30.0, "bayes (β = 30)", C["magenta"], "-", "s"),
        ("bayes", 3.0, "bayes (β = 3)", C["teal"], "-", "^"),
        ("softmax", 30.0, "softmax (β = 30)", C["violet"], "--", "D"),
        ("softmax", 10.0, "softmax (β = 10)", C["orange"], "--", "v"),
        ("softmax", 3.0, "softmax (β = 3)", C["red"], ":", "x"),
    ]
    for rule, b, lab, col, ls, mk in curves_a:
        x, y, e = grid_series(H1, rule, b)
        ax1.errorbar(x, y, yerr=e, fmt=f"{mk}{ls}", color=col, lw=1.9, ms=5.2, capsize=2.5, label=lab)

    ax1.text(4.6, 423, "Teto ≈ +420 mp/d", color=C["blue"], fontsize=10.2, fontweight="bold", va="center")
    ax1.text(
        0.02, 0.03,
        "softmax β=0,3: −820 mp/d\n(gaps de Q ~ 0,1–0,5 pt)",
        transform=ax1.transAxes, fontsize=9.4, color=C["red"], va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.24", fc=WHITE, ec="#ebd0d0", alpha=0.95),
    )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([4, 16, 64, 256, 1024, 4096])
    ax1.set_xticklabels(["4", "16", "64", "256", "1.024", "4.096"])
    ax1.set_xlim(3.2, 10500)
    ax1.set_ylim(-275, 495)
    ax1.set_xlabel("Orçamento de rollouts por ação legal (K)")
    ax1.set_ylabel("Ganho vs. PPO-Base puro (mp/d)")
    ax1.set_title("A) Ganho vs. orçamento K por regra de seleção", loc="left", fontsize=12.2, pad=8)
    ax1.legend(loc="lower right", fontsize=9.4, ncol=2, columnspacing=1.0, handlelength=1.6, borderpad=0.35)

    # Painel B: zoom no cruzamento bayes vs. argmax em K pequeno/médio
    ax2.axhline(0, color=INK2, lw=0.8)
    ax2.axvline(64, color=INK2, lw=1.05, ls=(0, (4, 3)))
    ax2.axvspan(3.2, 64, color="#eef8f4", alpha=0.75, zorder=0)

    curves_b = [
        ("argmax", None, "argmax (sem a priori)", INK, "-", "o"),
        ("bayes", 30.0, "bayes (β = 30)", C["magenta"], "-", "s"),
        ("bayes", 10.0, "bayes (β = 10)", C["orange"], "-", "D"),
        ("bayes", 3.0, "bayes (β = 3, a priori forte)", C["teal"], "-", "^"),
    ]
    for rule, b, lab, col, ls, mk in curves_b:
        x, y, e = grid_series(H1, rule, b)
        pts = [(xi, yi, ei) for xi, yi, ei in zip(x, y, e) if xi <= 1024]
        ax2.errorbar(
            [p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
            fmt=f"{mk}{ls}", color=col, lw=2.1, ms=5.5, capsize=2.6, label=lab,
        )

    ax2.text(14.3, 560, "K < 64: a priori vence\n(+269 vs. +161 em K=16)", color=C["teal"],
             fontsize=9.6, ha="center", va="top", fontweight="bold")
    ax2.text(300, 560, "K > 64: guloso / β alto vence", color=INK,
             fontsize=9.6, ha="center", va="top", fontweight="bold")
    ax2.text(72, 130, "K ≈ 64", color=INK2, fontsize=10.2, ha="left", va="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.16", fc=WHITE, ec="none", alpha=0.85))

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([4, 16, 32, 64, 128, 256, 1024])
    ax2.set_xticklabels(["4", "16", "32", "64", "128", "256", "1.024"])
    ax2.set_xlim(3.2, 1350)
    ax2.set_ylim(-145, 580)
    ax2.set_xlabel("Orçamento de rollouts por ação legal (K)")
    ax2.set_ylabel("Ganho vs. PPO-Base puro (mp/d)")
    ax2.set_title("B) Cruzamento: a priori da política base vs. guloso", loc="left", fontsize=12.2, pad=8)
    ax2.legend(loc="lower right", fontsize=9.6)

    save_fig(fig, "fig07_busca_curvas_K.png")


# ===========================================================================
# FIGURA 8: LBR de PPO-Base + Busca por assento (mão vs. pé + média)
# ===========================================================================
def make_fig08(L1):
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.axhspan(-380, 0, color="#eef5fc", alpha=0.80, zorder=0)
    ax.axhline(0, color=INK2, lw=0.9, zorder=1)

    # Referências do PPO-Base puro na mesma máquina/grade (mão 291, pé 81, média 186)
    ax.axhline(291, color=C["orange"], lw=1.05, ls=(0, (4, 3)), alpha=0.85)
    ax.axhline(81, color=C["blue"], lw=1.05, ls=(0, (4, 3)), alpha=0.85)
    ax.text(4.0, 302, "PPO-Base puro — mão: 291", color=C["orange"], fontsize=9.8, va="bottom")
    ax.text(
        7.8, 90, "PPO-Base puro\npé: 81", color=C["blue"], fontsize=9.1,
        ha="center", va="bottom", linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.14", fc=WHITE, ec="none", alpha=0.88),
    )

    x_m, y_m, e_m = grid_series(L1, "argmax", None, "mao", "ci_mao")
    x_p, y_p, e_p = grid_series(L1, "argmax", None, "pe", "ci_pe")
    x_a, y_a, e_a = grid_series(L1, "argmax", None, "mean", "ci_mean")

    ax.errorbar(x_m, y_m, yerr=e_m, fmt="^-", color=C["orange"], lw=2.1, ms=5.8, capsize=2.8, label="Mão (assento 0) — argmax")
    ax.errorbar(x_a, y_a, yerr=e_a, fmt="D--", color=INK, lw=1.7, ms=4.8, capsize=2.4, alpha=0.85, label="Média dos assentos — argmax")
    ax.errorbar(x_p, y_p, yerr=e_p, fmt="v-", color=C["blue"], lw=2.1, ms=5.8, capsize=2.8, label="Pé (assento 1) — argmax")

    # Anotações dos pisos em K=1024 (em zonas de amplo espaço livre)
    ax.annotate(
        "Mão estabiliza em ~82\n(± 32 em K=1.024)",
        xy=(1024, L1[("argmax", None, 1024)]["mao"] + 34),
        xytext=(125, 215),
        fontsize=9.6,
        color=C["orange"],
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.0, connectionstyle="arc3,rad=-0.10"),
    )
    ax.annotate(
        "Pé cai para −198 (± 34 em K=1.024)",
        xy=(1024, L1[("argmax", None, 1024)]["pe"] - 36),
        xytext=(1550, -348),
        fontsize=9.6,
        color=C["blue"],
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.0),
    )
    ax.text(4.0, -348, "LBR < 0: melhor resposta local perde", color=C["blue"],
            fontsize=9.5, ha="left", va="bottom", style="italic")

    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 16, 64, 256, 1024, 4096, 8192])
    ax.set_xticklabels(["4", "16", "64", "256", "1.024", "4.096", "8.192"])
    ax.set_xlim(3.2, 11500)
    ax.set_ylim(-375, 420)
    ax.set_xlabel("Orçamento de rollouts por ação legal (K)")
    ax.set_ylabel("LBR de PPO-Base + Busca (mp/d; IC 95%)")
    ax.set_title("Exploitabilidade (LBR) da busca 1-ply por assento:\npé fica negativo (−198) e mão cai 72% (291 → 82)",
                 loc="left", fontsize=12.0, pad=8)
    ax.legend(loc="upper right", fontsize=9.6)
    save_fig(fig, "fig08_busca_lbr_assento.png")


# ===========================================================================
# FIGURA 9: Defesa contra o Explorador-RL + Generalização para PPO-Pool
# ===========================================================================
def make_fig09(H2, L2, M1):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 8.2), gridspec_kw={"hspace": 0.34})

    BEST_ATT = {"K": 1024, "rule": "argmax", "beta": 1.0}
    ref_bare = 373.0
    ref_att1024 = M1[(vlab(BEST_ATT), "bare")]["mpd"]  # +605

    # Painel A: curva de defesa (defensor aumenta K contra Explorador-RL puro e com busca)
    ax1.axhline(0, color=INK2, lw=0.8)
    ax1.axhline(ref_bare, color=C["blue"], lw=1.05, ls=(0, (4, 3)), alpha=0.8)
    ax1.axhline(ref_att1024, color=C["magenta"], lw=1.05, ls=(0, (4, 3)), alpha=0.8)
    ax1.text(4800, ref_bare - 12, f"Explorador-RL puro vs. PPO-Base puro: +{ref_bare:.0f}",
             color=C["blue"], fontsize=9.6, ha="right", va="top")
    ax1.text(4800, ref_att1024 + 12, f"Explorador-RL + Busca vs. PPO-Base puro: +{ref_att1024:.0f}",
             color=C["magenta"], fontsize=9.6, ha="right", va="bottom")

    x1, y1, e1 = mseries(M1, "dfn", "bare", "argmax", None)
    x2, y2, e2 = mseries(M1, "dfn", BEST_ATT, "argmax", None)
    x3, y3, e3 = mseries(M1, "dfn", BEST_ATT, "bayes", 3.0)

    ax1.errorbar(x1, y1, yerr=e1, fmt="o-", color=C["blue"], lw=2.1, ms=5.8, capsize=2.6,
                 label="Atacante: Explorador-RL puro (def. argmax)")
    ax1.errorbar(x2, y2, yerr=e2, fmt="s-", color=C["magenta"], lw=2.1, ms=5.8, capsize=2.6,
                 label="Atacante: Explorador-RL + K=1.024 (def. argmax)")
    ax1.errorbar(x3, y3, yerr=e3, fmt="^--", color=C["teal"], lw=1.8, ms=5.2, capsize=2.4,
                 label="Atacante: Explorador-RL + K=1.024 (def. bayes β=3)")

    ax1.annotate("+4", xy=(4096, y1[-1] + e1[-1]), xytext=(0, 6), textcoords="offset points",
                 ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=C["blue"])
    ax1.annotate("+66", xy=(1024, y2[-1]), xytext=(12, 4), textcoords="offset points",
                 ha="left", fontsize=10.4, fontweight="bold", color=C["magenta"])

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([16, 64, 256, 1024, 4096])
    ax1.set_xticklabels(["16", "64", "256", "1.024", "4.096"])
    ax1.set_xlim(11, 5900)
    ax1.set_ylim(-85, 715)
    ax1.set_xlabel("Orçamento K do defensor (PPO-Base + Busca)")
    ax1.set_ylabel("Ganho do Explorador-RL (mp/d)")
    ax1.set_title("A) Defesa: busca contém o Explorador-RL", loc="left", fontsize=12.2, pad=8)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.715), fontsize=9.4, labelspacing=0.35)

    # Painel B: generalização para PPO-Pool (h2h vs política base + LBR por assento)
    ax2.axhline(0, color=INK2, lw=0.8)
    xh, yh, eh = grid_series(H2, "argmax", None, "mpd", "ci")
    xm, ym, em = grid_series(L2, "argmax", None, "mao", "ci_mao")
    xp, yp, ep = grid_series(L2, "argmax", None, "pe", "ci_pe")

    ax2.errorbar(xh, yh, yerr=eh, fmt="o-", color=C["teal"], lw=2.1, ms=5.8, capsize=2.6,
                 label="Ganho h2h vs. PPO-Pool puro")
    ax2.errorbar(xm, ym, yerr=em, fmt="^-", color=C["orange"], lw=2.1, ms=5.8, capsize=2.6,
                 label="LBR como mão (puro: 314)")
    ax2.errorbar(xp, yp, yerr=ep, fmt="v-", color=C["blue"], lw=2.1, ms=5.8, capsize=2.6,
                 label="LBR como pé (puro: 108)")

    ax2.axhline(314, color=C["orange"], lw=0.95, ls=(0, (4, 3)), alpha=0.65)
    ax2.axhline(108, color=C["blue"], lw=0.95, ls=(0, (4, 3)), alpha=0.65)

    ax2.annotate(f"+{yh[-1]:.0f}", xy=(1024, yh[-1]), xytext=(-8, 12), textcoords="offset points",
                 ha="right", fontsize=10.4, fontweight="bold", color=C["teal"])
    ax2.annotate(f"+{ym[-1]:.0f}", xy=(1024, ym[-1]), xytext=(-10, -17), textcoords="offset points",
                 ha="right", fontsize=10.4, fontweight="bold", color=C["orange"])
    ax2.annotate(f"{yp[-1]:+.0f}".replace("-", "−"), xy=(1024, yp[-1]), xytext=(-10, -18), textcoords="offset points",
                 ha="right", fontsize=10.4, fontweight="bold", color=C["blue"])

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([16, 64, 256, 1024])
    ax2.set_xticklabels(["16", "64", "256", "1.024"])
    ax2.set_xlim(11, 1550)
    ax2.set_ylim(-360, 550)
    ax2.set_xlabel("Orçamento K sobre PPO-Pool (argmax)")
    ax2.set_ylabel("Ganho h2h ou LBR por assento (mp/d)")
    ax2.set_title("B) Generalização em PPO-Pool (h2h e LBR)", loc="left", fontsize=12.2, pad=8)
    ax2.legend(loc="lower left", fontsize=9.6)

    save_fig(fig, "fig09_busca_matriz_defesa.png")


# ===========================================================================
# FIGURA 10: Busca contra todo o campo (incompatibilidade de modelo) + latência
# ===========================================================================
def make_fig10(H1):
    rr = json.load(open(run_path("2026-09-15_ppo-exploit-long-v1", "rr_overnight_v2.json"), encoding="utf-8"))
    vf = {}
    for fname in ("search_vs_field.json", "search_vs_field_deepcfr.json"):
        p = run_path("2026-09-28_search-vs-field", fname)
        if os.path.exists(p):
            vf.update(json.load(open(p, encoding="utf-8")))

    opps = [
        "ppo_exploit_v1", "ppo_long_v1", "ppo_long_v2", "trucorunner",
        "maxcard", "deepcfr", "ppo_loser", "random", "maniac",
    ]
    v_k16 = "ppo_long_v1+search(K=16,bayes,b=3)"
    v_k256 = "ppo_long_v1+search(K=256,argmax)"

    bp_vals = [0.0 if o == "ppo_long_v1" else rr[f"ppo_long_v1|{o}"]["mpd"] for o in opps]
    bp_cis = [0.0 if o == "ppo_long_v1" else rr[f"ppo_long_v1|{o}"]["ci95_paired"] for o in opps]
    k16_vals = [vf[f"{v_k16}|{o}"]["mpd"] if f"{v_k16}|{o}" in vf else np.nan for o in opps]
    k16_cis = [vf[f"{v_k16}|{o}"]["ci95_paired"] if f"{v_k16}|{o}" in vf else 0.0 for o in opps]
    k256_vals = [vf[f"{v_k256}|{o}"]["mpd"] if f"{v_k256}|{o}" in vf else np.nan for o in opps]
    k256_cis = [vf[f"{v_k256}|{o}"]["ci95_paired"] if f"{v_k256}|{o}" in vf else 0.0 for o in opps]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.6, 8.4),
        gridspec_kw={"hspace": 0.34, "height_ratios": [1.15, 1.0]},
    )

    # Painel A: PPO-Base puro vs. busca contra todos os 9 adversários
    ys = np.arange(len(opps))
    h = 0.26
    ax1.barh(ys - h, bp_vals, xerr=bp_cis, height=h, color="#b0b0b0",
             error_kw={"elinewidth": 0.9, "ecolor": INK2}, label="PPO-Base puro (política base)")
    ax1.barh(ys, k16_vals, xerr=k16_cis, height=h, color=C["teal"],
             error_kw={"elinewidth": 0.9, "ecolor": INK2}, label="+ Busca K=16 (bayes β=3)")
    ax1.barh(ys + h, k256_vals, xerr=k256_cis, height=h, color=C["blue"],
             error_kw={"elinewidth": 0.9, "ecolor": INK2}, label="+ Busca K=256 (argmax)")

    ax1.axvline(0, color=INK2, lw=0.85)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([SHORT_PT[o] for o in opps], color=INK, fontsize=10.6)
    ax1.invert_yaxis()
    ax1.grid(axis="y", visible=False)
    ax1.set_xlim(-620, 5600)
    ax1.set_xlabel("Ganho de PPO-Base contra o adversário (mp/d)")
    ax1.set_title("A) Busca vs. o campo (compromisso do modelo de oponente)", loc="left", fontsize=12.2, pad=8)

    ax1.annotate(
        "Neutraliza Explorador-RL (−356 → −3)",
        xy=(50, 0.26), xytext=(1200, 0.45),
        fontsize=9.8, color=C["blue"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.0),
    )
    ax1.annotate(
        "Queda vs. bots irracionais\n(modelo assume oponente forte)",
        xy=(1180, 8.26), xytext=(2250, 6.85),
        fontsize=9.6, color=C["red"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.0),
    )
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=9.6)

    # Painel B: ganho h2h vs. latência por decisão na RTX 3050 (notebook)
    LAT = {16: 60, 64: 64, 256: 76, 1024: 51, 4096: 137}
    x, y, e = grid_series(H1, "argmax", None)
    l1 = ax2.errorbar(x, y, yerr=e, fmt="o-", color=INK, lw=2.1, ms=5.8, capsize=2.6, label="Ganho h2h (argmax)")
    ax2.axhline(0, color=INK2, lw=0.8)
    ax2.axhspan(410, 435, color=C["blue"], alpha=0.09, lw=0)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(C["orange"])
    ax2_r.tick_params(axis="y", colors=C["orange"], labelsize=10.5)
    ax2_r.grid(False)

    lat_k = sorted(LAT.keys())
    lat_ms = [LAT[k] for k in lat_k]
    l2, = ax2_r.plot(lat_k, lat_ms, "s--", color=C["orange"], lw=2.0, ms=6.0, label="Latência (ms, RTX 3050)")

    lat_offsets = {16: (0, -22), 64: (0, 10), 256: (0, 10), 1024: (0, 12), 4096: (0, 10)}
    for k, ms in LAT.items():
        dx, dy = lat_offsets[k]
        ax2_r.annotate(f"{ms} ms", xy=(k, ms), xytext=(dx, dy), textcoords="offset points",
                       ha="center", fontsize=9.8, fontweight="bold", color=C["orange"])

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([4, 16, 64, 256, 1024, 4096])
    ax2.set_xticklabels(["4", "16", "64", "256", "1.024", "4.096"])
    ax2.set_xlim(3.2, 11500)
    ax2.set_ylim(-155, 620)
    ax2_r.set_ylim(0, 275)
    ax2.set_xlabel("Orçamento de rollouts por ação legal (K)")
    ax2.set_ylabel("Ganho vs. PPO-Base puro (mp/d)")
    ax2_r.set_ylabel("Latência por decisão (ms, RTX 3050)", color=C["orange"])
    ax2.set_title("B) Ganho e latência por decisão em função de K", loc="left", fontsize=12.2, pad=8)

    ax2.text(
        0.025, 0.96,
        "Até K=1.024: 51–76 ms/jogada (custo fixo de GPU).\nAcima de K=4.096 cresce linearmente (541 ms em 16k).",
        transform=ax2.transAxes, fontsize=9.3, color=INK2, va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec="#e0e0e0", alpha=0.94),
    )

    ax2.legend(handles=[l1, l2], loc="lower right", fontsize=9.6)
    save_fig(fig, "fig10_busca_campo_latencia.png")


# ===========================================================================
# Execução principal
# ===========================================================================
def main():
    h2h_all = load_grid_jsonl("h2h")
    lbr_all = load_grid_jsonl("lbr")
    mat_all = load_grid_jsonl("matrix")

    H1 = pool_h2h([r for r in h2h_all if not r["cell"].get("bp")])
    L1 = pool_lbr([r for r in lbr_all if not r["cell"].get("bp")])
    H2 = pool_h2h([r for r in h2h_all if r["cell"].get("bp") == "long_v2"])
    L2 = pool_lbr([r for r in lbr_all if r["cell"].get("bp") == "long_v2"])
    M1 = pool_matrix(mat_all, dfn_bp=None)

    make_fig01()
    make_fig02(L1)
    make_fig03()
    make_fig04()
    make_fig05()
    make_fig06()
    make_fig07(H1)
    make_fig08(L1)
    make_fig09(H2, L2, M1)
    make_fig10(H1)
    print("Concluído: 10 figuras geradas em", OUT)


if __name__ == "__main__":
    main()
