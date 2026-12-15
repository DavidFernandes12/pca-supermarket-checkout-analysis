"""Funções de PCA para análise exploratória (DSQI – Trabalho de Grupo I).

Segue a sequência das aulas: autoscaling -> PCA -> valores próprios (scree, Kaiser,
% acumulada) -> loadings -> scores -> T² de Hotelling e Q/SPE -> contribuições.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class PCAModel:
    mean: pd.Series
    std: pd.Series
    eigvals: np.ndarray          # todos os valores próprios (variância de cada PC)
    loadings: pd.DataFrame       # variáveis x PCs (todas)
    scores: pd.DataFrame         # observações x PCs (todas)
    n_obs: int

    @property
    def explained(self) -> np.ndarray:
        return self.eigvals / self.eigvals.sum()

    def variance_table(self) -> pd.DataFrame:
        ev = self.explained * 100
        return pd.DataFrame(
            {"Valor próprio": self.eigvals, "% variância": ev, "% acumulada": ev.cumsum()},
            index=[f"PC{i+1}" for i in range(len(ev))],
        )


def autoscale(X: pd.DataFrame, mean: pd.Series | None = None, std: pd.Series | None = None):
    mean = X.mean() if mean is None else mean
    std = X.std(ddof=1) if std is None else std
    return (X - mean) / std, mean, std


def fit_pca(X: pd.DataFrame) -> PCAModel:
    """PCA por SVD dos dados autoescalados. Sinal dos loadings fixado para
    que a maior componente (em valor absoluto) de cada PC seja positiva."""
    Z, mean, std = autoscale(X)
    U, s, Vt = np.linalg.svd(Z.values, full_matrices=False)
    n = Z.shape[0]
    eig = s**2 / (n - 1)
    V = Vt.T
    for j in range(V.shape[1]):
        if V[np.argmax(np.abs(V[:, j])), j] < 0:
            V[:, j] *= -1
    pcs = [f"PC{i+1}" for i in range(V.shape[1])]
    L = pd.DataFrame(V, index=X.columns, columns=pcs)
    T = pd.DataFrame(Z.values @ V, index=X.index, columns=pcs)
    return PCAModel(mean, std, eig, L, T, n)


def kaiser(model: PCAModel) -> int:
    return int((model.eigvals > 1).sum())


def n_for_cumvar(model: PCAModel, target: float = 0.80) -> int:
    return int(np.searchsorted(model.explained.cumsum(), target) + 1)


def parallel_analysis(X: pd.DataFrame, n_iter: int = 100, q: float = 95, seed: int = 42) -> np.ndarray:
    """Análise paralela de Horn: percentil q dos valores próprios de dados
    aleatórios (colunas permutadas) com a mesma dimensão."""
    rng = np.random.default_rng(seed)
    Z = autoscale(X)[0].values
    out = []
    for _ in range(n_iter):
        P = np.column_stack([rng.permutation(Z[:, j]) for j in range(Z.shape[1])])
        out.append(np.sort(np.linalg.eigvalsh(np.corrcoef(P, rowvar=False)))[::-1])
    return np.percentile(np.array(out), q, axis=0)


def hotelling_t2(model: PCAModel, a: int) -> pd.Series:
    T = model.scores.iloc[:, :a].values
    return pd.Series((T**2 / model.eigvals[:a]).sum(axis=1), index=model.scores.index, name="T2")


def t2_limit(n: int, a: int, alpha: float = 0.01) -> float:
    """Limite de T² (fase I, distribuição F)."""
    return a * (n - 1) * (n + 1) / (n * (n - a)) * stats.f.ppf(1 - alpha, a, n - a)


def residuals(model: PCAModel, X: pd.DataFrame, a: int) -> pd.DataFrame:
    Z = autoscale(X, model.mean, model.std)[0]
    P = model.loadings.iloc[:, :a].values
    E = Z.values - Z.values @ P @ P.T
    return pd.DataFrame(E, index=X.index, columns=X.columns)


def spe(model: PCAModel, X: pd.DataFrame, a: int) -> pd.Series:
    E = residuals(model, X, a)
    return pd.Series((E**2).sum(axis=1), name="Q")


def q_limit(model: PCAModel, a: int, alpha: float = 0.01) -> float:
    """Limite de Q (Jackson & Mudholkar, 1979)."""
    lam = model.eigvals[a:]
    if len(lam) == 0:
        return np.nan
    t1, t2, t3 = lam.sum(), (lam**2).sum(), (lam**3).sum()
    h0 = 1 - 2 * t1 * t3 / (3 * t2**2)
    c = stats.norm.ppf(1 - alpha)
    return t1 * (c * np.sqrt(2 * t2 * h0**2) / t1 + 1 + t2 * h0 * (h0 - 1) / t1**2) ** (1 / h0)


def t2_contributions(model: PCAModel, X: pd.DataFrame, a: int) -> pd.DataFrame:
    """Contribuição de cada variável para o T² (soma sobre PCs de
    t_k/lambda_k * p_jk * z_j); soma por linha = T²."""
    Z = autoscale(X, model.mean, model.std)[0].values
    P = model.loadings.iloc[:, :a].values
    T = Z @ P
    C = (T / model.eigvals[:a]) @ P.T * Z
    return pd.DataFrame(C, index=X.index, columns=X.columns)


def explained_per_variable(model: PCAModel, a: int) -> pd.Series:
    """R² de cada variável (autoescalada) explicada pelas a PCs retidas."""
    P = model.loadings.iloc[:, :a].values
    return pd.Series((P**2 * model.eigvals[:a]).sum(axis=1), index=model.loadings.index)
