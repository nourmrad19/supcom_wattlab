"""Calendrier tunisien et universitaire de SUP'COM (2024-2026).

Fournit, pour chaque pas de 15 min :
  * le « régime » du campus (cours, examens, vacances, séance unique, férié...)
  * un indice d'activité continu dans [0, 1] (7e variable calendaire)
  * le poste horaire STEG (jour / pointe / pointe_matin_ete / soir / nuit)
"""
import numpy as np
import pandas as pd

# Jours fériés civils fixes
FIXED_HOLIDAYS = ["01-01", "03-20", "04-09", "05-01", "07-25", "08-13", "10-15", "12-17"]
# Fêtes religieuses (dates approximatives, calendrier lunaire)
RELIGIOUS = [
    "2024-09-15",                                   # Mouled 1446
    "2025-03-30", "2025-03-31", "2025-04-01",       # Aïd el-Fitr
    "2025-06-06", "2025-06-07",                     # Aïd el-Idha
    "2025-06-26",                                   # Ras el Am el Hijri
    "2025-09-04",                                   # Mouled 1447
    "2026-03-20", "2026-03-21",                     # Aïd el-Fitr
    "2026-05-27", "2026-05-28",                     # Aïd el-Idha
    "2026-06-16",                                   # Ras el Am el Hijri
]
RAMADAN = [("2025-03-01", "2025-03-29"), ("2026-02-18", "2026-03-19")]

# Calendrier universitaire (hypothèse réaliste INDP / SUP'COM)
PERIODS = [
    # (début, fin, régime)
    ("2024-09-01", "2024-09-15", "vacances_ete"),
    ("2024-09-16", "2024-12-14", "cours"),
    ("2024-12-15", "2024-12-21", "examens"),
    ("2024-12-22", "2025-01-05", "vacances"),
    ("2025-01-06", "2025-01-18", "examens"),
    ("2025-01-19", "2025-01-26", "vacances"),
    ("2025-01-27", "2025-03-15", "cours"),
    ("2025-03-16", "2025-03-23", "vacances"),
    ("2025-03-24", "2025-05-17", "cours"),
    ("2025-05-18", "2025-06-14", "examens"),
    ("2025-06-15", "2025-06-30", "soutenances"),
    ("2025-07-01", "2025-07-31", "vacances_ete"),
    ("2025-08-01", "2025-08-31", "fermeture"),
    ("2025-09-01", "2025-09-14", "vacances_ete"),
    ("2025-09-15", "2025-12-13", "cours"),
    ("2025-12-14", "2025-12-20", "examens"),
    ("2025-12-21", "2026-01-04", "vacances"),
    ("2026-01-05", "2026-01-17", "examens"),
    ("2026-01-18", "2026-01-25", "vacances"),
    ("2026-01-26", "2026-03-14", "cours"),
    ("2026-03-15", "2026-03-22", "vacances"),
    ("2026-03-23", "2026-05-16", "cours"),
    ("2026-05-17", "2026-06-13", "examens"),
    ("2026-06-14", "2026-06-30", "soutenances"),
    ("2026-07-01", "2026-07-31", "vacances_ete"),
    ("2026-08-01", "2026-08-31", "fermeture"),
]
REGIME_LEVEL = {"cours": 1.0, "examens": 0.8, "soutenances": 0.55, "vacances": 0.25,
                "vacances_ete": 0.2, "fermeture": 0.07, "ferie": 0.05}


def holidays():
    days = set(pd.to_datetime(RELIGIOUS))
    for y in (2024, 2025, 2026):
        days |= set(pd.to_datetime([f"{y}-{d}" for d in FIXED_HOLIDAYS]))
    return days


def day_table(start, end):
    """Une ligne par jour : régime, férié, ramadan, séance unique."""
    d = pd.DataFrame(index=pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D"))
    d["regime"] = "cours"
    for a, b, r in PERIODS:
        d.loc[a:b, "regime"] = r
    hol = holidays()
    d["ferie"] = d.index.isin(hol)
    d.loc[d["ferie"], "regime"] = "ferie"
    d["ramadan"] = False
    for a, b in RAMADAN:
        d.loc[a:b, "ramadan"] = True
    # Séance unique de la fonction publique : juillet-août + Ramadan
    d["seance_unique"] = d["ramadan"] | d.index.month.isin([7, 8])
    d["dow"] = d.index.dayofweek
    d["semaine_etudes"] = d["regime"].isin(["cours", "examens"])
    return d


def occupancy(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Profil d'occupation en [0,1] pas à pas + indicateurs calendaires."""
    days = day_table(idx.min(), idx.max())
    dkey = idx.normalize()
    info = days.reindex(dkey)
    info.index = idx
    h = idx.hour + idx.minute / 60.0
    level = info["regime"].map(REGIME_LEVEL).to_numpy(float)
    dow = idx.dayofweek.to_numpy()
    su = info["seance_unique"].to_numpy()

    def bump(h, a, b, ramp=0.75):
        return np.clip((h - a) / ramp, 0, 1) * np.clip((b - h) / ramp, 0, 1)

    normal = bump(h, 7.75, 18.25) * (1 - 0.25 * bump(h, 12.25, 13.75, 0.4))  # creux du déjeuner
    single = bump(h, 7.75, 14.25)
    prof = np.where(su, single, normal)
    sat = dow == 5
    prof = np.where(sat, bump(h, 8, 13.25) * 0.55, prof)   # samedi matin : TP, rattrapages
    prof = np.where(dow == 6, 0.0, prof)                   # dimanche
    out = pd.DataFrame(index=idx)
    out["occ"] = prof * level
    out["level"] = level
    out["regime"] = info["regime"].to_numpy()
    out["ramadan"] = info["ramadan"].to_numpy()
    out["seance_unique"] = su
    out["ferie"] = info["ferie"].to_numpy()
    return out


def calendar_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Les 7 variables calendaires & cycliques des fenêtres d'apprentissage."""
    h = idx.hour + idx.minute / 60.0
    doy = idx.dayofyear.to_numpy()
    dow = idx.dayofweek.to_numpy()
    occ = occupancy(idx)
    f = pd.DataFrame(index=idx)
    f["h_sin"], f["h_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    # indice d'activité attendu (connu à l'avance : emploi du temps + calendrier)
    f["activity"] = occ["occ"].to_numpy()
    return f


def steg_poste(idx: pd.DatetimeIndex) -> np.ndarray:
    """Poste horaire STEG MT pour chaque pas.

    01/09 -> 31/05 : jour 7h-18h, pointe 18h-21h, nuit 21h-7h
    01/06 -> 31/08 : jour 6h30-8h30 & 13h30-19h, pointe matin été 8h30-13h30,
                     soir 19h-22h, nuit 22h-6h30
    Dimanche : tout au tarif nuit.
    """
    h = idx.hour + idx.minute / 60.0
    summer = idx.month.isin([6, 7, 8])
    p = np.full(len(idx), "nuit", dtype=object)
    w = ~summer
    p[w & (h >= 7) & (h < 18)] = "jour"
    p[w & (h >= 18) & (h < 21)] = "pointe"
    s = summer
    p[s & (((h >= 6.5) & (h < 8.5)) | ((h >= 13.5) & (h < 19)))] = "jour"
    p[s & (h >= 8.5) & (h < 13.5)] = "pointe_matin_ete"
    p[s & (h >= 19) & (h < 22)] = "soir"
    p[idx.dayofweek == 6] = "nuit"
    return p
