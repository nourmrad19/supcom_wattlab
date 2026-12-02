"""Phase 3 : modèle tarifaire STEG Moyenne Tension « postes horaires ».

facture_mois = énergie (par poste) ± ajustement cos φ
             + redevance de puissance sur Pr (+ dépassements)
             + surtaxe municipale (+ FTE optionnel)
             + TVA 19 %
Toutes les valeurs sont en dinars tunisiens (1 DT = 1000 millimes).
"""
import numpy as np
import pandas as pd

from . import config as C
from .calendar_tn import steg_poste

POSTES = ["jour", "pointe", "pointe_matin_ete", "soir", "nuit"]


def pf_adjustment(pf: float, mode: str = C.PF_MODE) -> float:
    """Coefficient multiplicatif appliqué au montant de l'énergie active.

    mode "steg"   : bande neutre 0.80-0.90, bonus 0.5 %/centième au-dessus de 0.90,
                    majorations cumulatives en dessous de 0.80 (0.5/1/1.5/2 %).
    mode "cahier" : règle du cahier des charges, pénalité dès PF < 0.90
                    (1 %/centième), bonus 0.5 %/centième au-dessus de 0.90.
    """
    c = round(pf * 100, 6)
    if c >= 90:
        return 1 - 0.005 * min(c - 90, 10)
    if mode == "cahier":
        return 1 + 0.01 * (90 - c) + (0.01 * (80 - c) if c < 80 else 0)
    if c >= 80:
        return 1.0
    pen = 0.0
    bands = [(80, 75, 0.005), (75, 70, 0.01), (70, 60, 0.015), (60, 0, 0.02)]
    for hi, lo, rate in bands:
        if c < hi:
            pen += rate * (hi - max(c, lo))
    return 1 + pen


def monthly_bill(df: pd.DataFrame, p_sous: dict = None, pf_mode: str = C.PF_MODE, tarif: dict = None) -> pd.DataFrame:
    """df : index 15 min, colonnes Ea (kWh/pas), Er (kVARh/pas), Pmax (kW).
    Retourne une ligne par mois avec la décomposition complète."""
    T = tarif or C.STEG
    p_sous = p_sous or C.P_SOUSCRITE
    poste = steg_poste(df.index)
    d = df.assign(poste=poste, mois=df.index.to_period("M"))
    rows = []
    for mois, g in d.groupby("mois"):
        r = {"mois": str(mois)}
        e_post = g.groupby("poste")["Ea"].sum()
        energy_cost = 0.0
        for p in POSTES:
            kwh = float(e_post.get(p, 0.0))
            r[f"kWh_{p}"] = kwh
            r[f"DT_{p}"] = kwh * T["price_mill_kwh"][p] / 1000
            energy_cost += r[f"DT_{p}"]
        ea, er = g["Ea"].sum(), g["Er"].sum()
        pf = ea / np.hypot(ea, er) if ea > 0 else 1.0
        k = pf_adjustment(pf, pf_mode)
        r["kWh_total"], r["kVARh_total"], r["cos_phi"] = ea, er, pf
        r["DT_energie"] = energy_cost
        r["DT_ajust_cosphi"] = energy_cost * (k - 1)
        # Redevance : Pr souscrite et Pr atteinte (dépassements)
        pmax_post = g.groupby("poste")["Pmax"].max()
        w = T["pr_weights"]
        pr_sous = sum(w[p] * p_sous[p] for p in w)
        pr_reel = sum(w[p] * max(p_sous[p], float(pmax_post.get(p, 0.0))) for p in w)
        for p in w:
            r[f"Pmax_{p}"] = float(pmax_post.get(p, np.nan))
        r["Pr_souscrite_kW"], r["Pr_atteinte_kW"] = pr_sous, pr_reel
        r["DT_redevance"] = pr_sous * T["redevance_mill_kw_mois"] / 1000
        r["DT_depassement"] = (pr_reel - pr_sous) * T["depassement_dt_kw"]
        r["DT_taxes_kwh"] = ea * (T["surtaxe_municipale_mill_kwh"] + T["fte_mill_kwh"]) / 1000
        ht = r["DT_energie"] + r["DT_ajust_cosphi"] + r["DT_redevance"] + r["DT_depassement"] + r["DT_taxes_kwh"]
        r["DT_HT"] = ht
        r["DT_TVA"] = ht * T["tva"]
        r["DT_TTC"] = ht * (1 + T["tva"])
        rows.append(r)
    return pd.DataFrame(rows).set_index("mois")


def bill_gap(real: pd.DataFrame, pred: pd.DataFrame, **kw):
    """ΔFacture absolu (DT) et relatif (%) par mois et global."""
    br, bp = monthly_bill(real, **kw), monthly_bill(pred, **kw)
    out = pd.DataFrame({"réel_TTC": br["DT_TTC"], "prédit_TTC": bp["DT_TTC"]})
    out["Δ_DT"] = out["prédit_TTC"] - out["réel_TTC"]
    out["Δ_%"] = 100 * out["Δ_DT"] / out["réel_TTC"]
    tot = out[["réel_TTC", "prédit_TTC", "Δ_DT"]].sum()
    return out, float(tot["Δ_DT"]), float(100 * tot["Δ_DT"] / tot["réel_TTC"])


def optimise_souscription(df: pd.DataFrame, grid=range(200, 501, 10), **kw):
    """Recherche la puissance souscrite (identique sur tous les postes, puis affinée
    par poste) minimisant le coût annuel redevance + dépassements."""
    best = None
    for p in grid:
        ps = {k: p for k in C.P_SOUSCRITE}
        cost = monthly_bill(df, p_sous=ps, **kw)[["DT_redevance", "DT_depassement"]].sum().sum()
        if best is None or cost < best[1]:
            best = (ps, cost)
    ps = dict(best[0])
    for poste in ps:                                   # descente coordonnée par poste
        for p in grid:
            trial = dict(ps, **{poste: p})
            cost = monthly_bill(df, p_sous=trial, **kw)[["DT_redevance", "DT_depassement"]].sum().sum()
            if cost < best[1]:
                best, ps = (trial, cost), trial
    return best
