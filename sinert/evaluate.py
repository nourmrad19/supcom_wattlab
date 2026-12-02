"""Phase 4 : évaluation multi-critères, classement TOPSIS, front de Pareto,
intervalles conformes pour les alertes de dépassement."""
import numpy as np
import pandas as pd

EPS = 1e-9


def point_metrics(Y, Yh, mape_floor=0.1):
    """Y, Yh : (M, D, 96, 4) en unités physiques. Moyenne sur les compteurs."""
    M = Y.shape[0]
    out = {k: [] for k in ["MAPE_%", "PDE_P_%", "PDE_S_%", "RMSE_Ea", "MAE_Ea", "RMSE_P", "MAE_P", "R2_Ea", "R2_P", "R2_moy"]}
    for m in range(M):
        y, yh = Y[m], Yh[m]
        ea, eah = y[..., 0].ravel(), yh[..., 0].ravel()
        mask = ea > mape_floor * ea.mean()
        out["MAPE_%"].append(100 * np.mean(np.abs(eah[mask] - ea[mask]) / ea[mask]))
        for k, nm in ((2, "P"), (3, "S")):
            pk, pkh = y[..., k].max(-1), yh[..., k].max(-1)
            out[f"PDE_{nm}_%"].append(100 * np.mean(np.abs(pkh - pk) / pk))
        out["RMSE_Ea"].append(np.sqrt(np.mean((eah - ea) ** 2)))
        out["MAE_Ea"].append(np.mean(np.abs(eah - ea)))
        p, ph = y[..., 2].ravel(), yh[..., 2].ravel()
        out["RMSE_P"].append(np.sqrt(np.mean((ph - p) ** 2)))
        out["MAE_P"].append(np.mean(np.abs(ph - p)))
        r2 = []
        for k in range(4):
            a, b = y[..., k].ravel(), yh[..., k].ravel()
            r2.append(1 - np.sum((a - b) ** 2) / (np.sum((a - a.mean()) ** 2) + EPS))
        out["R2_Ea"].append(r2[0]); out["R2_P"].append(r2[2]); out["R2_moy"].append(np.mean(r2))
    res = {k: float(np.mean(v)) for k, v in out.items()}
    res["PDE_%"] = (res["PDE_P_%"] + res["PDE_S_%"]) / 2
    return res


# ------------------------------------------------------------------ TOPSIS
DEFAULT_CRITERIA = {      # critère : (poids, sens)  -1 = à minimiser, +1 = à maximiser
    "MAPE_%": (0.20, -1), "PDE_%": (0.20, -1), "|ΔFacture_%|": (0.20, -1), "RMSE_Ea": (0.10, -1),
    "MAE_Ea": (0.10, -1), "R2_moy": (0.10, +1), "log10_params": (0.05, -1), "train_s": (0.05, -1),
}


def topsis(df: pd.DataFrame, criteria=None) -> pd.Series:
    """Score de proximité à la solution idéale (1 = idéal)."""
    crit = criteria or DEFAULT_CRITERIA
    cols = list(crit)
    X = df[cols].astype(float).to_numpy()
    w = np.array([crit[c][0] for c in cols]); w = w / w.sum()
    s = np.array([crit[c][1] for c in cols])
    R = X / (np.sqrt((X ** 2).sum(0)) + EPS) * w
    best = np.where(s > 0, R.max(0), R.min(0)); worst = np.where(s > 0, R.min(0), R.max(0))
    dp = np.sqrt(((R - best) ** 2).sum(1)); dm = np.sqrt(((R - worst) ** 2).sum(1))
    return pd.Series(dm / (dp + dm + EPS), index=df.index, name="score_TOPSIS")


def pareto_front(df, x="train_s", y="MAPE_%"):
    """Modèles non dominés (minimiser x et y)."""
    pts = df[[x, y]].to_numpy()
    nd = [not np.any(np.all(pts <= p, 1) & np.any(pts < p, 1)) for p in pts]
    return pd.Series(nd, index=df.index, name="pareto")


# ------------------------------------------------------------------ conformal
def conformal_peak(Y_val, Yh_val, alpha=(0.5, 0.8, 0.9, 0.95)):
    """Résidus relatifs de la pointe journalière (tous compteurs) sur la validation."""
    pk, pkh = Y_val[..., 2].max(-1).ravel(), Yh_val[..., 2].max(-1).ravel()
    r = (pk - pkh) / pkh
    return {"residus": r, "quantiles": {a: float(np.quantile(r, a)) for a in alpha}}


def exceed_probability(pred_peak, threshold, residuals):
    """P(pointe réelle > seuil) estimée par la distribution empirique des résidus."""
    pred_peak = np.atleast_1d(pred_peak)
    return np.array([np.mean(p * (1 + residuals) > threshold) for p in pred_peak])
