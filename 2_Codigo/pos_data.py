"""Leitura e agregação dos dados POS (Antczak & Weron, 2019, Data 4(2):67).

Unidade de análise: uma caixa (checkout) durante uma hora de funcionamento.
Cada observação resume as transações dessa caixa nessa hora em indicadores
operacionais contínuos, como faria uma consultora a analisar o serviço de caixas.
"""
from __future__ import annotations

import csv
import glob
import os
import re

import numpy as np
import pandas as pd

PERIODOS = {
    "20171207-20171219": "dez 2017",
    "20190213-20190226": "fev 2019",
    "20190328-20190410": "mar-abr 2019",
}
TIPO = {1: "Caixa com operador", 8: "Self-checkout"}
DIAS = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]

# pausas acima deste valor (s) são tratadas como caixa fechada / sem procura
BREAK_CAP_S = 600
MIN_TRANS_HORA = 3

VARIAVEIS = {
    "n_trans": "Transações/hora",
    "t_trans_med": "Tempo médio de transação (s)",
    "t_trans_cv": "Variabilidade do tempo de transação (CV)",
    "t_pausa_med": "Pausa mediana entre clientes (s)",
    "ocupacao": "Ocupação da caixa (%)",
    "artigos_med": "Artigos por cesto",
    "velocidade": "Velocidade de leitura (artigos/min)",
    "valor_med": "Valor médio por transação",
    "pct_cartao": "Pagamentos com cartão (%)",
    "carga_loja": "Transações na loja nessa hora",
}


def _read(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        sample = f.read(4096)
    sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def _periodo(path: str) -> str:
    m = re.search(r"(\d{8}-\d{8})", os.path.basename(path).replace(" ", ""))
    return PERIODOS.get(m.group(1), m.group(1)) if m else "?"


def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "t", "yes"])


def load_raw(raw_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, lg = [], []
    for p in sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True)):
        name = os.path.basename(p).lower()
        df = _read(p)
        df["periodo"] = _periodo(p)
        if "transaction" in name:
            tr.append(df)
        elif "operator" in name or "log" in name:
            lg.append(df)
    if not tr:
        raise FileNotFoundError(f"Sem ficheiros POS_transactions em {raw_dir}")
    t = pd.concat(tr, ignore_index=True)
    l = pd.concat(lg, ignore_index=True) if lg else pd.DataFrame()
    for c in ["BeginDateTime", "EndDateTime"]:
        t[c] = pd.to_datetime(t[c], errors="coerce")
    if len(l):
        l["BeginDateTime"] = pd.to_datetime(l["BeginDateTime"], errors="coerce")
    for c in ["TNcash", "TNcard"]:
        if c in t:
            t[c] = _bool(t[c])
    for c in ["TranTime", "BreakTime", "ArtNum", "Amount"]:
        t[c] = pd.to_numeric(t[c].astype(str).str.replace(",", "."), errors="coerce")
    t["TranID"] = t["TranID"].astype(str).str.replace(r"\.0$", "", regex=True)
    if len(l):
        l["TranID"] = l["TranID"].astype(str).str.replace(r"\.0$", "", regex=True)
    return t, l


def infer_checkout_slice(logs: pd.DataFrame) -> tuple[int, int] | None:
    """Descobre em que posições do TranID está o nº da caixa, comparando
    com WorkstationID nos registos dos operadores."""
    if logs.empty or "WorkstationID" not in logs:
        return None
    d = logs[["TranID", "WorkstationID"]].dropna().astype(str)
    d = d[d.TranID.str.len() == d.TranID.str.len().mode()[0]]
    if d.empty:
        return None
    L = d.TranID.str.len().iloc[0]
    ws = pd.to_numeric(d.WorkstationID, errors="coerce")
    best, best_hit = None, 0.0
    for i in range(L):
        for j in range(i + 1, min(L, i + 5) + 1):
            sub = pd.to_numeric(d.TranID.str[i:j], errors="coerce")
            hit = (sub == ws).mean()
            if hit > best_hit + 1e-9:
                best, best_hit = (i, j), hit
    return best if best_hit > 0.9 else None


def add_checkout(t: pd.DataFrame, logs: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Unidade = posto de trabalho identificado pelo OperatorID.
    O nº da caixa não é descodificável de forma inequívoca a partir do TranID
    (prefixo de loja e nº de dígitos variáveis); um operador ocupa uma caixa de
    cada vez e, nos self-checkouts, cada OperatorID corresponde a um posto fixo."""
    t["caixa"] = t["OperatorID"]
    return t, "OperatorID"


def aggregate(t: pd.DataFrame) -> pd.DataFrame:
    t = t.dropna(subset=["BeginDateTime", "TranTime"]).copy()
    t = t[(t.TranTime > 0) & (t.TranTime < 3600)]
    t["hora_ini"] = t.BeginDateTime.dt.floor("h")
    t["pausa"] = t.BreakTime.where((t.BreakTime >= 0) & (t.BreakTime <= BREAK_CAP_S))

    carga = t.groupby("hora_ini").size().rename("carga_loja")
    g = t.groupby(["hora_ini", "WorkstationGroupID", "caixa"])
    agg = pd.DataFrame({
        "periodo": g.periodo.first(),
        "n_trans": g.size(),
        "t_trans_med": g.TranTime.mean(),
        "t_trans_cv": g.TranTime.std() / g.TranTime.mean(),
        "t_pausa_med": g.pausa.median(),
        "ocupacao": g.TranTime.sum() / 3600 * 100,
        "artigos_med": g.ArtNum.mean(),
        "velocidade": g.ArtNum.sum() / g.TranTime.sum() * 60,
        "valor_med": g.Amount.mean(),
        "pct_cartao": g.TNcard.mean() * 100,
    }).reset_index()
    agg = agg.join(carga, on="hora_ini")
    agg = agg[agg.n_trans >= MIN_TRANS_HORA]
    agg["ocupacao"] = agg.ocupacao.clip(upper=100)
    agg["tipo"] = agg.WorkstationGroupID.map(TIPO).fillna("Outro")
    agg["dia"] = agg.hora_ini.dt.dayofweek.map(dict(enumerate(DIAS)))
    agg["hora"] = agg.hora_ini.dt.hour
    agg["data"] = agg.hora_ini.dt.date
    return agg.dropna(subset=list(VARIAVEIS)).reset_index(drop=True)
