"""Jumeau numérique du campus SUP'COM : génère des exports VMU-C réalistes.

Utilisé UNIQUEMENT si les vrais fichiers du concentrateur SInERT ne sont pas
présents dans data/SINERT_DATA_CONCENTRATOR/. Le format produit est celui
attendu par ingest.py, donc le reste du pipeline est identique sur données
réelles et simulées.

Physique modélisée :
  * météo de Tunis (cycle annuel + diurne + perturbations AR(1))
  * occupation (emploi du temps, examens, vacances, Ramadan, séance unique)
  * climatisation réversible (seuils froid/chaud), éclairage extérieur,
    data center 24/7, restaurant (pics de midi)
  * énergie réactive par type de charge, panne de la batterie de
    condensateurs du Bloc A (janv.-févr. 2026)
  * défauts d'acquisition : lacunes courtes/longues, coupure du
    concentrateur, pics, compteur figé, remise à zéro, doublons
"""
import numpy as np
import pandas as pd

from . import config as C
from .calendar_tn import occupancy


def tunis_weather(idx, rng):
    doy = idx.dayofyear.to_numpy()
    h = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    annual = 19.2 - 8.3 * np.cos(2 * np.pi * (doy - 20) / 365.25)          # min fin janvier, max début août
    diurnal = (4.0 + 1.5 * np.sin(2 * np.pi * (doy - 110) / 365.25)) * np.cos(2 * np.pi * (h - 15) / 24)
    n = len(idx)
    e = rng.normal(0, 1, n // 96 + 2)
    ar = np.zeros_like(e)
    for i in range(1, len(e)):                                              # anomalies synoptiques journalières
        ar[i] = 0.8 * ar[i - 1] + 1.3 * e[i]
    daily = np.repeat(ar, 96)[:n]
    sirocco = np.zeros(n)
    for start in rng.choice(np.arange(n - 300), 6, replace=False):         # épisodes de sirocco
        if idx[start].month in (6, 7, 8, 9):
            sirocco[start:start + 96 * 2] += 6
    return annual + diurnal + daily + sirocco + rng.normal(0, 0.4, n)


def _profiles(idx, T, occ, rng):
    n = len(idx)
    h = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    o = occ["occ"].to_numpy()
    lvl = occ["level"].to_numpy()
    years = (idx - idx[0]).days.to_numpy() / 365.25
    growth = 1 + 0.035 * years                                    # nouveaux équipements (+3.5 %/an)
    cool = np.clip(T - 24, 0, None)
    heat = np.clip(14 - T, 0, None)
    noise = lambda s: rng.normal(1, s, n)
    night_light = ((h >= 18.5) | (h < 6.25)).astype(float)

    P = {}
    # Bloc A : amphis, forte dépendance occupation & clim (splits + rooftop)
    P["BLOC_A"] = (7 + 68 * o + (4.2 * cool + 3.0 * heat) * (0.25 + 0.75 * o)) * noise(0.06) * growth
    # Bloc B : labos (PC, bancs RF, serveurs de TP) – base plus élevée
    P["BLOC_B"] = (16 + 52 * o + (2.8 * cool + 2.2 * heat) * (0.3 + 0.7 * o) + 4 * (lvl > 0.5)) * noise(0.05) * growth
    # Admin & bibliothèque : horaires administratifs + éclairage extérieur
    admin_occ = np.clip(o * 1.0 + 0.12 * (lvl < 0.3) * (o > 0), 0, 1)
    P["ADMIN"] = (5 + 30 * admin_occ + 2.4 * cool * (0.2 + 0.8 * admin_occ) + 1.8 * heat * admin_occ
                  + 7 * night_light) * noise(0.06) * growth
    # Data center : charge IT quasi constante + refroidissement 24/7
    it = 42 + 4 * o + 1.5 * np.sin(2 * np.pi * years * 12)
    P["DATACENTER"] = (it * (1 + 0.32 + 0.012 * np.clip(T - 18, 0, None))) * noise(0.015) * growth
    # Restaurant : chambres froides 24/7 + cuisson 10h30-14h + petit-déjeuner
    meal = np.exp(-0.5 * ((h - 12.4) / 0.9) ** 2) * 1.0 + 0.35 * np.exp(-0.5 * ((h - 7.6) / 0.5) ** 2)
    open_ = (lvl >= 0.5) & (idx.dayofweek.to_numpy() < 6) & ~occ["ramadan"].to_numpy()
    ftr = occ["ramadan"].to_numpy() & (lvl >= 0.5) & (np.abs(h - 18.3) < 1.2)   # ftour servi pendant Ramadan
    P["RESTO"] = (4 + 0.25 * cool + 46 * meal * open_ + 30 * ftr) * noise(0.08) * growth

    PF = {
        "BLOC_A": np.clip(0.87 - 0.002 * cool + rng.normal(0, 0.01, n), 0.6, 0.99),
        "BLOC_B": np.clip(0.91 + rng.normal(0, 0.008, n), 0.6, 0.99),
        "ADMIN": np.clip(0.89 + rng.normal(0, 0.01, n), 0.6, 0.99),
        "DATACENTER": np.clip(0.955 + rng.normal(0, 0.005, n), 0.6, 0.99),
        "RESTO": np.clip(0.83 + rng.normal(0, 0.015, n), 0.6, 0.99),
    }
    # Incident : batterie de condensateurs du Bloc A hors service
    fail = (idx >= "2026-01-08") & (idx < "2026-02-06")
    PF["BLOC_A"] = np.where(fail, PF["BLOC_A"] - 0.13, PF["BLOC_A"])
    return P, PF


def generate(start=C.START, end=C.END, seed=C.SEED):
    """Retourne (dict compteur -> DataFrame propre, météo) avant injection des défauts."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq=f"{C.STEP_MIN}min")
    T = tunis_weather(idx, rng)
    occ = occupancy(idx)
    P, PF = _profiles(idx, T, occ, rng)
    out = {}
    tot_P = np.zeros(len(idx)); tot_Q = np.zeros(len(idx)); tot_pk = np.zeros(len(idx))
    for m in P:
        p = np.clip(P[m], 0.3, None)
        q = p * np.tan(np.arccos(PF[m]))
        peak = 1 + np.abs(rng.normal(0, 0.07 if m != "DATACENTER" else 0.015, len(idx)))
        pk = p * peak
        out[m] = pd.DataFrame({"Ea": p * 0.25, "Er": q * 0.25, "Pmax": pk,
                               "Smax": np.sqrt(pk ** 2 + (q * peak) ** 2)}, index=idx)
        tot_P += p; tot_Q += q; tot_pk += (pk - p)
    # TGBT : somme des départs + pertes transfo (~1.5 %) ; les pointes ne sont pas coïncidentes
    p = tot_P * 1.015
    q = tot_Q * 1.02 + 6
    pk = p + 0.45 * tot_pk
    out["TGBT"] = pd.DataFrame({"Ea": p * 0.25, "Er": q * 0.25, "Pmax": pk,
                                "Smax": np.sqrt(pk ** 2 + (q * pk / p) ** 2)}, index=idx)
    weather = pd.DataFrame({"T_air": T}, index=idx)
    return out, weather


def _inject_defects(df, rng, outages):
    """df : Ea, Er, Pmax, Smax propres -> format brut VMU-C avec défauts."""
    raw = pd.DataFrame(index=df.index)
    raw["kWh [ABS]"] = 15000 + df["Ea"].cumsum()
    raw["kVARh [ABS]"] = 6000 + df["Er"].cumsum()
    raw["kW dmd [MAX]"] = df["Pmax"].round(2)
    raw["kVA dmd [MAX]"] = df["Smax"].round(2)
    raw["PF [AVG]"] = (df["Ea"] / np.hypot(df["Ea"], df["Er"])).round(3)
    n = len(raw)
    # compteur figé 10-16 h (valeurs cumulées constantes puis rattrapage)
    s = int(rng.integers(5000, n - 5000)); L = int(rng.integers(40, 64))
    raw.iloc[s:s + L, 0:2] = raw.iloc[s - 1, 0:2].to_numpy()
    raw.iloc[s:s + L, 2:4] = raw.iloc[s - 1, 2:4].to_numpy()
    # pics aberrants sur la demande max
    k = rng.choice(n, 25, replace=False)
    raw.iloc[k, 2] *= rng.uniform(6, 20, 25)
    raw.iloc[rng.choice(n, 10, replace=False), 3] = -1.0
    # remise à zéro du compteur (remplacement EM24)
    r = int(rng.integers(n // 3, 2 * n // 3))
    raw.iloc[r:, 0] -= raw.iloc[r, 0] - 3.2
    raw.iloc[r:, 1] -= raw.iloc[r, 1] - 1.1
    keep = np.ones(n, bool)
    # lacunes courtes (1-4 pas) et moyennes (1-8 h)
    for _ in range(int(n * 0.004)):
        a = int(rng.integers(0, n)); keep[a:a + int(rng.integers(1, 5))] = False
    for _ in range(12):
        a = int(rng.integers(0, n)); keep[a:a + int(rng.integers(4, 33))] = False
    for a, b in outages:                      # coupures du concentrateur (tous compteurs)
        keep[(raw.index >= a) & (raw.index < b)] = False
    raw = raw[keep]
    dup = raw.sample(frac=0.002, random_state=int(rng.integers(1e6)))
    raw = pd.concat([raw, dup]).sort_index()
    return raw


def write_vmuc_exports(folder=C.DATA_DIR, seed=C.SEED):
    """Écrit un fichier CSV par compteur et par mois, comme l'export du VMU-C."""
    rng = np.random.default_rng(seed + 1)
    clean, weather = generate(seed=seed)
    outages = [("2025-02-11 09:30", "2025-02-13 16:00"), ("2025-11-03 22:00", "2025-11-04 13:15"),
               ("2026-04-21 03:00", "2026-04-22 11:45")]
    folder.mkdir(parents=True, exist_ok=True)
    for m, df in clean.items():
        raw = _inject_defects(df, rng, outages)
        d = folder / m
        d.mkdir(exist_ok=True)
        for per, chunk in raw.groupby(raw.index.to_period("M")):
            c = chunk.copy()
            c.insert(0, "Time", c.index.strftime("%H:%M"))
            c.insert(0, "Date", c.index.strftime("%d/%m/%Y"))
            c.to_csv(d / f"{m}_{per}.csv", sep=";", index=False)
    weather.to_csv(folder / "meteo_tunis_carthage.csv", sep=";", index_label="timestamp")
    # vérité terrain non bruitée, utile pour valider l'imputation (non utilisée par les modèles)
    pd.concat(clean, axis=1).to_parquet(C.ART_DIR / "_ground_truth_clean.parquet")
    return folder
