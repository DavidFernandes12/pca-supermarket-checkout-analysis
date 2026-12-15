"""Pipeline completo: EDA + PCA dos dados POS agregados (posto x hora).

Uso (a partir da pasta principal do trabalho):
    python 2_Codigo/analysis.py
Opções: --a N (nº de PCs; 0 = escolha automática pelo critério de Kaiser)
        --subset todas|operador
Lê 3_Dados/originais e escreve em 3_Dados/processados e 4_Resultados.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
for _f in ("Rubik-Regular.ttf", "Rubik-SemiBold.ttf"):
    font_manager.fontManager.addfont(os.path.join(os.path.dirname(__file__), "fonts", _f))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # pasta principal do trabalho
PROC = os.path.join(ROOT, "3_Dados", "processados")
TAB = os.path.join(ROOT, "4_Resultados", "tabelas")
import pca_utils as pu  # noqa: E402
from pos_data import VARIAVEIS, DIAS, add_checkout, aggregate, load_raw  # noqa: E402

# ---- estilo (paleta de referência validada; fundo claro para slides) ----
C = ["#2b5fa5", "#a0bcd1", "#7a8582", "#bec6c3"]  # paleta do projeto: azuis + cinzentos
BG = "#FEFDF5"
INK, INK2, MUTED, GRID, AXIS = "#1F2A37", "#4A5568", "#7a8582", "#e8e6d8", "#bec6c3"
CRIT, WARN = "#ee3e31", "#8a9491"  # laranja só nos limites
DIVERG = LinearSegmentedColormap.from_list("div", ["#ee3e31", "#fcf9da", "#2b5fa5"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#e3ecf3", "#a0bcd1", "#2b5fa5", "#16335c"])
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 12, "axes.titlesize": 14,
    "axes.labelsize": 12, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "semibold", "axes.titlecolor": INK, "legend.frameon": False,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "font.family": ["Rubik", "DejaVu Sans"],
})
SHORT = {
    "n_trans": "Transações/h", "t_trans_med": "Tempo transação", "t_trans_cv": "CV tempo",
    "t_pausa_med": "Pausa entre clientes", "ocupacao": "Ocupação", "artigos_med": "Artigos/cesto",
    "velocidade": "Velocidade leitura", "valor_med": "Valor/transação", "pct_cartao": "% cartão",
    "carga_loja": "Carga da loja",
}


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), bbox_inches="tight")
    plt.close(fig)


def main(raw, out, a_user, subset):
    os.makedirs(out, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    res = {}
    t, logs = load_raw(raw)
    t, how = add_checkout(t, logs)
    res["n_transacoes"] = int(len(t))
    res["caixa_origem"] = how
    df = aggregate(t)
    if subset == "operador":
        df = df[df.tipo == "Caixa com operador"].reset_index(drop=True)
    os.makedirs(PROC, exist_ok=True)
    df.to_csv(os.path.join(PROC, "caixa_hora.csv"), index=False)
    vars_ = list(VARIAVEIS)
    X = df[vars_]
    res.update(n_obs=int(len(df)), n_caixas=int(df.caixa.nunique()),
               tipos=df.tipo.value_counts().to_dict(), periodos=df.periodo.value_counts().to_dict())

    # ---------------- EDA ----------------
    desc = X.describe().T[["mean", "std", "min", "max"]]
    desc["CV"] = desc["std"] / desc["mean"]
    desc["assimetria"] = X.skew()
    desc.round(3).to_csv(os.path.join(TAB, "tab_descritiva.csv"))
    res["descritiva"] = desc.round(3).to_dict(orient="index")

    fig, axs = plt.subplots(2, 5, figsize=(16, 6))
    for ax, v in zip(axs.flat, vars_):
        for k, (tp, d) in enumerate(df.groupby("tipo")):
            ax.hist(d[v], bins=40, color=C[k], alpha=0.65, label=tp)
        ax.set_title(SHORT[v], fontsize=12)
        ax.grid(axis="x", visible=False)
    axs.flat[0].legend(fontsize=9)
    save(fig, out, "01_histogramas.png")

    R = X.corr()
    res["corr"] = R.round(3).to_dict()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(R.values, cmap=DIVERG, vmin=-1, vmax=1)
    ax.set_xticks(range(len(vars_)), [SHORT[v] for v in vars_], rotation=45, ha="right")
    ax.set_yticks(range(len(vars_)), [SHORT[v] for v in vars_])
    for i in range(len(vars_)):
        for j in range(len(vars_)):
            ax.text(j, i, f"{R.values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color=INK if abs(R.values[i, j]) < 0.6 else "white")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlação de Pearson")
    save(fig, out, "02_correlacoes.png")
    up = R.where(np.triu(np.ones(R.shape, bool), 1)).abs().stack().dropna()
    res["pares_corr_fortes"] = int((up > 0.5).sum())
    res["n_pares"] = int(len(up))

    # ---------------- PCA ----------------
    m = pu.fit_pca(X)
    vt = m.variance_table()
    vt.round(3).to_csv(os.path.join(TAB, "tab_variancia.csv"))
    pa = pu.parallel_analysis(X)
    k_kaiser, k_80, k_pa = pu.kaiser(m), pu.n_for_cumvar(m, 0.80), int((m.eigvals > pa).sum())
    a = a_user or max(2, k_kaiser)
    res.update(variancia=vt.round(3).to_dict(orient="index"), kaiser=k_kaiser, n80=k_80,
               paralela=k_pa, a=a, var_acum_a=float(vt["% acumulada"].iloc[a - 1]))

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    idx = np.arange(1, len(m.eigvals) + 1)
    axs[0].bar(idx, m.eigvals, color=[C[0] if i <= a else AXIS for i in idx], width=0.6)
    axs[0].plot(idx, pa, color=INK2, lw=1.5, ls="--", marker="o", ms=4, label="Análise paralela (95%)")
    axs[0].axhline(1, color=CRIT, lw=1.5, label="Kaiser (λ = 1)")
    axs[0].set(xlabel="Componente principal", ylabel="Valor próprio", xticks=idx,
               title="Scree plot")
    axs[0].legend()
    cum = vt["% acumulada"].values
    axs[1].plot(idx, cum, color=C[0], lw=2, marker="o", ms=7)
    axs[1].axhline(80, color=MUTED, lw=1, ls=":")
    axs[1].annotate(f"{cum[a-1]:.1f}% com {a} PCs", (a, cum[a - 1]), xytext=(a + 0.6, cum[a - 1] - 12),
                    color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    axs[1].set(xlabel="Nº de componentes", ylabel="% variância acumulada", xticks=idx,
               ylim=(0, 102), title="Variância acumulada")
    save(fig, out, "03_scree.png")

    L = m.loadings.iloc[:, :a]
    L.round(3).to_csv(os.path.join(TAB, "tab_loadings.csv"))
    res["loadings"] = L.round(3).to_dict()
    fig, axs = plt.subplots(1, a, figsize=(4.2 * a, 5), sharey=True)
    axs = np.atleast_1d(axs)
    for j, ax in enumerate(axs):
        lv = L.iloc[:, j]
        ax.barh([SHORT[v] for v in vars_], lv, color=[C[0] if x >= 0 else C[1] for x in lv], height=0.6)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_title(f"PC{j+1} ({m.explained[j]*100:.1f}%)")
        ax.set_xlim(-1, 1)
        ax.grid(axis="y", visible=False)
    axs[0].invert_yaxis()
    save(fig, out, "04_loadings_barras.png")

    def loading_plot(i, j, fname):
        fig, ax = plt.subplots(figsize=(7, 6.5))
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(th) * .0, np.sin(th) * .0)
        for v in vars_:
            x, y = m.loadings.loc[v, f"PC{i}"], m.loadings.loc[v, f"PC{j}"]
            ax.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="-|>", color=C[0], lw=1.6))
            ax.text(x * 1.08, y * 1.08, SHORT[v], fontsize=11, color=INK,
                    ha="left" if x >= 0 else "right", va="center")
        ax.axhline(0, color=AXIS, lw=1); ax.axvline(0, color=AXIS, lw=1)
        lim = 1.0
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
               xlabel=f"PC{i} ({m.explained[i-1]*100:.1f}%)", ylabel=f"PC{j} ({m.explained[j-1]*100:.1f}%)",
               title=f"Loadings PC{i} vs PC{j}")
        save(fig, out, fname)
    loading_plot(1, 2, "05_loadings_pc1_pc2.png")
    if a >= 3:
        loading_plot(1, 3, "05b_loadings_pc1_pc3.png")

    S = m.scores
    df_s = pd.concat([df, S.iloc[:, :a]], axis=1)
    df_s[[f"PC{k+1}" for k in range(a)] + ["hora_ini", "caixa", "tipo", "periodo", "dia", "hora"]].to_csv(
        os.path.join(PROC, "scores.csv"), index=False)

    def score_plot(color_by, fname, title, i=1, j=2):
        fig, ax = plt.subplots(figsize=(8, 6.5))
        if color_by == "hora":
            sc = ax.scatter(S[f"PC{i}"], S[f"PC{j}"], c=df.hora, cmap=SEQ, s=10, alpha=0.7, lw=0)
            fig.colorbar(sc, ax=ax, label="Hora do dia")
        else:
            for k, (g, ix) in enumerate(df.groupby(color_by).groups.items()):
                ax.scatter(S.loc[ix, f"PC{i}"], S.loc[ix, f"PC{j}"], s=10, alpha=0.55, lw=0, color=C[k],
                           label=f"{g} (n={len(ix)})")
            ax.legend(markerscale=2.5, loc="best")
        ax.axhline(0, color=AXIS, lw=1); ax.axvline(0, color=AXIS, lw=1)
        xs, ys = S[f"PC{i}"], S[f"PC{j}"]
        xl, yl = xs.quantile([.001, .999]).values, ys.quantile([.001, .999]).values
        px, py = (xl[1] - xl[0]) * .08, (yl[1] - yl[0]) * .08
        ax.set_xlim(xl[0] - px, xl[1] + px); ax.set_ylim(yl[0] - py, yl[1] + py)
        n_out = int(((xs < xl[0] - px) | (xs > xl[1] + px) | (ys < yl[0] - py) | (ys > yl[1] + py)).sum())
        if n_out:
            ax.text(0.99, 0.01, f"{n_out} obs. fora da escala (ver T²/Q)", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=9, color=MUTED)
        ax.set(xlabel=f"PC{i} ({m.explained[i-1]*100:.1f}%)", ylabel=f"PC{j} ({m.explained[j-1]*100:.1f}%)",
               title=title)
        save(fig, out, fname)
    score_plot("tipo", "06_scores_tipo.png", "Scores por tipo de caixa")
    score_plot("periodo", "07_scores_periodo.png", "Scores por período")
    score_plot("hora", "08_scores_hora.png", "Scores por hora do dia")
    if a >= 3:
        score_plot("tipo", "06b_scores_pc1_pc3_tipo.png", "Scores PC1 vs PC3 por tipo", 1, 3)

    # biplot (scores normalizados + loadings)
    fig, ax = plt.subplots(figsize=(8, 7))
    sn = S.iloc[:, :2] / S.iloc[:, :2].abs().quantile(0.999)  # robusto ao outlier #1
    for k, (g, ix) in enumerate(df.groupby("tipo").groups.items()):
        ax.scatter(sn.loc[ix, "PC1"], sn.loc[ix, "PC2"], s=8, alpha=0.35, lw=0, color=C[k], label=g)
    for v in vars_:
        x, y = m.loadings.loc[v, "PC1"], m.loadings.loc[v, "PC2"]
        ax.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4))
        ax.text(x * 1.1, y * 1.1, SHORT[v], fontsize=10, color=INK, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.axhline(0, color=AXIS, lw=1); ax.axvline(0, color=AXIS, lw=1)
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal",
           xlabel=f"PC1 ({m.explained[0]*100:.1f}%)", ylabel=f"PC2 ({m.explained[1]*100:.1f}%)",
           title="Biplot: scores normalizados (•) e loadings (→)")
    ax.text(0.99, 0.01, "scores escalados pelo percentil 99,9%", transform=ax.transAxes, ha="right",
            fontsize=9, color=MUTED)
    ax.legend(markerscale=3, loc="lower left")
    save(fig, out, "09_biplot.png")

    # ---------------- outliers: T2 e Q ----------------
    T2 = pu.hotelling_t2(m, a)
    Q = pu.spe(m, X, a)
    t2l95, t2l99 = pu.t2_limit(m.n_obs, a, 0.05), pu.t2_limit(m.n_obs, a, 0.01)
    ql95, ql99 = pu.q_limit(m, a, 0.05), pu.q_limit(m, a, 0.01)
    df_s["T2"], df_s["Q"] = T2.values, Q.values
    res.update(t2_lim99=float(t2l99), q_lim99=float(ql99),
               pct_t2_99=float((T2 > t2l99).mean() * 100), pct_q_99=float((Q > ql99).mean() * 100),
               pct_ambos_99=float(((T2 > t2l99) & (Q > ql99)).mean() * 100))
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for k, (g, ix) in enumerate(df.groupby("tipo").groups.items()):
        ax.scatter(T2[ix], Q[ix], s=10, alpha=0.5, lw=0, color=C[k], label=g)
    ax.axvline(t2l99, color=CRIT, lw=1.5, label="Limites 99%")
    ax.axhline(ql99, color=CRIT, lw=1.5)
    ax.axvline(t2l95, color=WARN, lw=1, ls="--", label="Limites 95%")
    ax.axhline(ql95, color=WARN, lw=1, ls="--")
    ax.set(xscale="log", yscale="log", xlabel=f"T² de Hotelling ({a} PCs)", ylabel="Q / SPE",
           title="Diagnóstico de observações anómalas")
    top = (T2 / t2l99 + Q / ql99).sort_values(ascending=False).index[:3]
    for r, ix in enumerate(top, 1):
        ax.annotate(f"#{r}", (T2[ix], Q[ix]), xytext=[(-22, 6), (-26, -4), (8, -14)][r - 1], textcoords="offset points",
                    fontsize=11, color=INK, weight="semibold")
    ax.legend(markerscale=2.5, loc="lower right")
    save(fig, out, "10_t2_q.png")

    # contribuições para as 3 observações mais anómalas
    Ct2 = pu.t2_contributions(m, X, a).loc[top]
    Eq = pu.residuals(m, X, a).loc[top] ** 2
    fig, axs = plt.subplots(2, 3, figsize=(16, 8), sharey="row")
    res["top_anomalias"] = []
    for c, ix in enumerate(top):
        row = df.loc[ix]
        lab = f"#{c+1}: caixa {row.caixa}, {row.dia} {row.hora_ini:%d/%m/%Y %Hh}"
        res["top_anomalias"].append({
            "id": lab, "tipo": row.tipo, "T2": float(T2[ix]), "Q": float(Q[ix]),
            "valores": {v: float(row[v]) for v in vars_},
            "contrib_T2": Ct2.loc[ix].round(2).to_dict(), "contrib_Q": Eq.loc[ix].round(2).to_dict()})
        for r, (M, nm) in enumerate([(Ct2, "Contribuição para T²"), (Eq, "Contribuição para Q")]):
            ax = axs[r, c]
            vals = M.loc[ix]
            ax.bar(range(len(vars_)), vals, color=[C[0] if x >= 0 else C[1] for x in vals], width=0.6)
            ax.set_xticks(range(len(vars_)), [SHORT[v] for v in vars_], rotation=60, ha="right", fontsize=9)
            ax.axhline(0, color=AXIS, lw=1)
            ax.grid(axis="x", visible=False)
            if c == 0:
                ax.set_ylabel(nm)
            if r == 0:
                ax.set_title(lab, fontsize=11)
            if r == 0:
                ax.set_xticklabels([])
    save(fig, out, "11_contribuicoes.png")

    # ---------------- análises complementares ----------------
    r2 = pu.explained_per_variable(m, a) * 100
    res["r2_var"] = r2.round(1).to_dict()
    fig, ax = plt.subplots(figsize=(8, 5))
    o = r2.sort_values()
    ax.barh([SHORT[v] for v in o.index], o.values, color=C[0], height=0.6)
    for y, x in enumerate(o.values):
        ax.text(x + 1, y, f"{x:.0f}%", va="center", fontsize=10, color=INK2)
    ax.set(xlim=(0, 105), xlabel=f"% da variância explicada por {a} PCs", title="Variância de cada variável captada pelo modelo")
    ax.grid(axis="y", visible=False)
    save(fig, out, "12_r2_variaveis.png")

    # perfil médio de PC1 por hora e dia (padrões de procura)
    prof = df_s.groupby(["tipo", "hora"])[["PC1", "PC2"]].mean().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
    for p, ax in zip(["PC1", "PC2"], axs):
        for k, (g, d) in enumerate(prof.groupby("tipo")):
            ax.plot(d.hora, d[p], color=C[k], lw=2, marker="o", ms=5, label=g)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set(xlabel="Hora do dia", ylabel=f"Score médio {p}", title=f"{p} médio ao longo do dia")
    axs[0].legend()
    save(fig, out, "13_perfil_horario.png")
    pr = df_s.groupby(["tipo", "hora"])["PC1"].mean()
    res["perfil_pc1_hora"] = {f"{k[0]}|{k[1]}": round(float(v), 2) for k, v in pr.items()}
    res["pc_media_tipo"] = df_s.groupby("tipo")[[f"PC{k+1}" for k in range(a)]].mean().round(2).to_dict()
    res["pc_media_periodo"] = df_s.groupby("periodo")[[f"PC{k+1}" for k in range(a)]].mean().round(2).to_dict()
    res["pc_media_dia"] = df_s.groupby("dia")[["PC1", "PC2"]].mean().reindex(DIAS).round(2).to_dict()
    res["medias_tipo"] = df.groupby("tipo")[vars_].mean().round(2).to_dict(orient="index")

    # estabilidade: PCA sem observações fora do limite de T² a 99%
    keep = T2 <= t2l99
    m2 = pu.fit_pca(X[keep])
    cos = [abs(float(m.loadings.iloc[:, k] @ m2.loadings.iloc[:, k])) for k in range(a)]
    res["estabilidade_cos"] = [round(c, 3) for c in cos]
    res["var_sem_outliers"] = (m2.explained[:a] * 100).round(1).tolist()

    with open(os.path.join(TAB, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: res[k] for k in ["n_transacoes", "caixa_origem", "n_obs", "n_caixas", "tipos",
                                          "kaiser", "n80", "paralela", "a", "var_acum_a"]},
                     ensure_ascii=False, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "3_Dados", "originais"))
    ap.add_argument("--out", default=os.path.join(ROOT, "4_Resultados", "figuras"))
    ap.add_argument("--a", type=int, default=0)
    ap.add_argument("--subset", default="todas", choices=["todas", "operador"])
    args = ap.parse_args()
    main(args.raw, args.out, args.a, args.subset)
