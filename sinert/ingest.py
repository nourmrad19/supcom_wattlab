"""Phase 1 : ingestion, nettoyage, imputation et structuration.

Idée originale : l'imputation « conservative ». Les compteurs EM24 exportent
des énergies CUMULÉES : après une lacune, la différence d'index donne
exactement l'énergie consommée pendant le trou. On reconstruit donc la
FORME de la courbe (interpolation / profil type) puis on la remet à
l'échelle pour respecter ce total physique -> zéro kWh inventé ou perdu,
la facture reste juste même sur une coupure de 2 jours.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from . import config as C
from .calendar_tn import calendar_features, occupancy


# ------------------------------------------------------------------ chargement
def load_raw(folder: Path = C.DATA_DIR) -> dict:
    """Charge et concatène tous les CSV VMU-C, un DataFrame par compteur."""
    meters = {}
    for d in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        files = sorted(d.glob("*.csv"))
        parts = [pd.read_csv(f, sep=";") for f in files]
        df = pd.concat(parts, ignore_index=True)
        df.index = pd.to_datetime(df.pop("Date") + " " + df.pop("Time"), format="%d/%m/%Y %H:%M")
        meters[d.name] = df.sort_index()
    return meters


def load_weather(folder: Path = C.DATA_DIR):
    f = Path(folder) / "meteo_tunis_carthage.csv"
    if not f.exists():
        return None
    w = pd.read_csv(f, sep=";", index_col=0, parse_dates=True)
    return w["T_air"]


def inventory(raw: dict) -> pd.DataFrame:
    rows = []
    for m, df in raw.items():
        full = pd.date_range(df.index.min().floor("D"), df.index.max().ceil("D") - pd.Timedelta("15min"), freq="15min")
        rows.append({"compteur": m, "libellé": C.METERS.get(m, m), "début": df.index.min(), "fin": df.index.max(),
                     "mesures": len(df), "doublons": int(df.index.duplicated().sum()),
                     "pas attendus": len(full), "taux manquant %": round(100 * (1 - df.index.nunique() / len(full)), 2),
                     "colonnes": len(df.columns)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ nettoyage
def _runs(mask):
    """Liste (début, longueur) des séquences True."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
    return list(zip(s, e - s))


def clean_meter(df: pd.DataFrame, idx=None, freeze_min_steps=8) -> tuple[pd.DataFrame, dict]:
    log = {}
    log["doublons_supprimés"] = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="first")]
    if idx is None:
        idx = pd.date_range(df.index.min().floor("D"), df.index.max().floor("D") + pd.Timedelta("23h45min"), freq="15min")
    df = df.reindex(idx)
    out = pd.DataFrame(index=idx)
    gap = df["kWh [ABS]"].isna().to_numpy()
    log["pas_manquants"] = int(gap.sum())

    for raw_col, col in (("kWh [ABS]", "Ea"), ("kVARh [ABS]", "Er")):
        cum = df[raw_col].ffill()
        d = cum.diff().to_numpy(copy=True)
        d[0] = np.nan
        # remise à zéro du compteur : delta négatif -> inconnu
        neg = d < -1e-6
        log[f"{col}_resets"] = int(neg.sum())
        d[neg] = np.nan
        d[gap] = np.nan
        # masse d'énergie à redistribuer après chaque lacune (conservation d'index) :
        # le pas de reprise contient l'énergie de tout le trou -> on le rend inconnu aussi
        reprise = ~gap & np.r_[False, gap[:-1]]
        out[col + "_carry"] = np.where(reprise & ~neg, d, np.nan)
        d[reprise] = np.nan
        out[col] = d

    # compteur figé : deltas nuls prolongés alors que la puissance est non nulle -> rattrapage
    frozen = (out["Ea"].to_numpy() == 0)
    nfz = 0
    for s, L in _runs(frozen):
        if L >= freeze_min_steps and s + L < len(out):
            jump = out["Ea"].iat[s + L]
            out.iloc[s:s + L + 1, out.columns.get_loc("Ea")] = np.nan
            out.iloc[s:s + L + 1, out.columns.get_loc("Er")] = np.nan
            out.iat[s + L, out.columns.get_loc("Ea_carry")] = jump
            out.iat[s + L, out.columns.get_loc("Er_carry")] = df["kVARh [ABS]"].ffill().diff().iat[s + L]
            nfz += 1
    log["gels_compteur"] = nfz

    P = df["kW dmd [MAX]"].to_numpy(float).copy()
    S = df["kVA dmd [MAX]"].to_numpy(float).copy()
    Pavg = out["Ea"].to_numpy() / 0.25
    # Valeurs physiquement impossibles + filtre de Hampel (fenêtre 1 jour)
    # (1) bornes physiques, (2) filtre de Hampel local (fenêtre 2 h 15) sous forme de ratio
    bad_P = (P < 0) | (P > 3 * np.nanpercentile(P, 99.5)) | (P < 0.9 * Pavg)
    med = pd.Series(P).rolling(9, center=True, min_periods=3).median().to_numpy()
    bad_P |= P > 2.5 * med + 5
    bad_S = (S < 0) | (S < 0.98 * P) | (S > 3 * np.nanpercentile(S, 99.5))
    log["Pmax_aberrants"] = int(np.nansum(bad_P & ~np.isnan(P)))
    log["Smax_aberrants"] = int(np.nansum(bad_S & ~np.isnan(S)))
    P[bad_P] = np.nan; S[bad_S | bad_P] = np.nan
    # demandes figées en même temps que l'index
    for s, L in _runs(np.isnan(out["Ea"].to_numpy()) & ~gap):
        P[s:s + L] = np.nan; S[s:s + L] = np.nan
    out["Pmax"], out["Smax"] = P, S
    return out, log


def _typical_profile(s: pd.Series):
    """Profil type médian par (jour de semaine, quart d'heure) sur 4 semaines glissantes."""
    key = s.index.dayofweek * 96 + s.index.hour * 4 + s.index.minute // 15
    df = pd.DataFrame({"v": s.to_numpy(), "k": key}, index=s.index)
    prof = df.groupby([df.index.to_period("M"), "k"])["v"].median()
    look = pd.MultiIndex.from_arrays([s.index.to_period("M"), key])
    vals = prof.reindex(look).to_numpy()
    glob = df.groupby("k")["v"].median().reindex(key).to_numpy()
    return np.where(np.isnan(vals), glob, vals)


def impute(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Imputation selon la durée du trou :
       <= 1 h   : interpolation linéaire
       1 h-24 h : profil type (même jour de semaine / même mois) recalé aux bords
       > 24 h   : profil type pur
    puis, pour Ea/Er, remise à l'échelle pour respecter l'énergie mesurée par l'index."""
    out = df[["Ea", "Er", "Pmax", "Smax"]].copy()
    flag = pd.DataFrame(0, index=df.index, columns=out.columns)   # 0 mesuré, 1 lin., 2 profil, 3 long
    for col in out.columns:
        s = out[col]
        na = s.isna().to_numpy()
        lin = s.interpolate(limit_area="inside").to_numpy()
        prof = _typical_profile(s)
        v = s.to_numpy().copy()
        for a, L in _runs(na):
            sl = slice(a, a + L)
            if L <= 4:
                v[sl] = lin[sl]; flag.iloc[sl, flag.columns.get_loc(col)] = 1
            else:
                p = prof[sl].copy()
                if L <= 96 and a > 0 and a + L < len(v):           # recalage aux bords
                    left = v[a - 1] - prof[a - 1]; right = v[a + L] - prof[a + L]
                    p += np.linspace(left, right, L)
                v[sl] = np.maximum(p, 0)
                flag.iloc[sl, flag.columns.get_loc(col)] = 2 if L <= 96 else 3
        out[col] = v
        # conservation de l'énergie : le trou + le pas de reprise doivent sommer au "carry"
        if col in ("Ea", "Er"):
            carry = df[col + "_carry"].to_numpy()
            for a, L in _runs(na):
                e = a + L - 1                        # le pas de reprise clôt le trou
                if not np.isnan(carry[e]) and carry[e] > 0:
                    est = v[a:e + 1].sum()
                    if est > 0:
                        v[a:e + 1] *= carry[e] / est
            out[col] = v
    out = out.bfill().ffill()                       # bords de série
    out["Pmax"] = np.maximum(out["Pmax"], out["Ea"] / 0.25)
    out["Smax"] = np.maximum(out["Smax"], out["Pmax"])
    return out, flag


def build_dataset(raw: dict, weather=None):
    """Retourne panel propre (MultiIndex colonnes compteur/variable), drapeaux, journal."""
    clean, flags, logs = {}, {}, {}
    t0 = min(df.index.min() for df in raw.values()).floor("D")
    t1 = max(df.index.max() for df in raw.values()).floor("D") + pd.Timedelta("23h45min")
    grid = pd.date_range(t0, t1, freq="15min")
    for m, df in raw.items():
        c, log = clean_meter(df, grid)
        imp, fl = impute(c)
        clean[m], flags[m], logs[m] = imp, fl, log
    panel = pd.concat(clean, axis=1).dropna(how="all")
    flags = pd.concat(flags, axis=1).reindex(panel.index)
    if weather is not None:
        weather = weather.reindex(panel.index).interpolate(limit_direction="both")
    return panel, flags, pd.DataFrame(logs).T, weather


# ------------------------------------------------------------------ paramètres de comportement
def behaviour_params(s: pd.DataFrame) -> dict:
    """s : DataFrame (Ea, Er, Pmax, Smax) d'un compteur."""
    P = s["Ea"] / 0.25
    occ = occupancy(s.index)
    res = {}
    res["energie_jour"] = s["Ea"].resample("D").sum()
    res["energie_semaine"] = s["Ea"].resample("W").sum()
    res["energie_mois"] = s["Ea"].resample("MS").sum()
    res["energie_an"] = s["Ea"].groupby(s.index.year).sum()
    d = pd.DataFrame({"P": P, "Pmax": s["Pmax"], "Smax": s["Smax"]})
    g = d.groupby(d.index.normalize())
    daily = pd.DataFrame({
        "creux_kW": g["P"].min(), "heure_creux": g["P"].idxmin().dt.strftime("%H:%M"),
        "pointe_kW": g["Pmax"].max(), "heure_pointe": g["Pmax"].idxmax().dt.strftime("%H:%M"),
        "Smax_kVA": g["Smax"].max(), "moyenne_kW": g["P"].mean(), "ecart_type_kW": g["P"].std()})
    # durée du pic : temps passé au-dessus de 90 % de la pointe du jour
    thr = d["Pmax"].groupby(d.index.normalize()).transform("max") * 0.9
    daily["duree_pic_h"] = (d["Pmax"] >= thr).groupby(d.index.normalize()).sum() * 0.25
    daily["facteur_charge"] = daily["moyenne_kW"] / daily["pointe_kW"]
    # activation/désactivation : franchissement de (creux + 30 % de l'amplitude)
    lvl = g["P"].transform(lambda x: x.min() + 0.3 * (x.max() - x.min()))
    on = P > lvl
    first = on.groupby(on.index.normalize()).apply(lambda x: x.idxmax() if x.any() else pd.NaT)
    last = on.groupby(on.index.normalize()).apply(lambda x: x[::-1].idxmax() if x.any() else pd.NaT)
    daily["activation"] = pd.to_datetime(first).dt.strftime("%H:%M")
    daily["desactivation"] = pd.to_datetime(last).dt.strftime("%H:%M")
    daily["regime"] = occ["regime"].groupby(occ.index.normalize()).first()
    daily["jour_type"] = np.where(daily.index.dayofweek >= 5, "week-end", "semaine")
    res["journalier"] = daily
    seasons = {12: "hiver", 1: "hiver", 2: "hiver", 3: "printemps", 4: "printemps", 5: "printemps",
               6: "été", 7: "été", 8: "été", 9: "automne", 10: "automne", 11: "automne"}
    res["moy_jourtype"] = daily.groupby("jour_type")["moyenne_kW"].mean()
    res["moy_regime"] = daily.groupby("regime")["moyenne_kW"].mean()
    res["moy_saison"] = daily.groupby(daily.index.month.map(seasons))["moyenne_kW"].mean()
    res["profil_horaire"] = P.groupby([np.where(occ["regime"].isin(["cours", "examens"]), "études", "vacances"),
                                       P.index.hour + P.index.minute / 60]).mean().unstack(0)
    return res


# ------------------------------------------------------------------ structuration
def add_calendar(panel):
    return calendar_features(panel.index)


def make_windows(panel, meters, start, end, stride=32, horizon=C.STEPS_DAY, lookback=C.STEPS_WEEK,
                 scales=None, origins_midnight=False):
    """Fenêtres glissantes 672 x 11 -> sorties 96 x 4 (+ calendrier connu du jour cible).

    Normalisation par compteur (division par la moyenne d'apprentissage) pour
    entraîner UN modèle global multi-compteurs.
    """
    cal = add_calendar(panel)
    t0, t1 = panel.index.get_indexer([pd.Timestamp(start), pd.Timestamp(end)], method="nearest")
    X, F, Y, meta = [], [], [], []
    calv = cal[C.CAL_FEATS].to_numpy(np.float32)
    for m in meters:
        v = panel[m][C.TARGETS].to_numpy(np.float32) / scales[m]
        origins = range(max(t0, lookback), t1 - horizon + 2, stride)
        if origins_midnight:
            origins = [o for o in range(max(t0, lookback), t1 - horizon + 2) if o % C.STEPS_DAY == 0]
        for o in origins:
            X.append(np.concatenate([v[o - lookback:o], calv[o - lookback:o]], axis=1))
            F.append(calv[o:o + horizon])
            Y.append(v[o:o + horizon])
            meta.append((m, o))
    return (np.stack(X), np.stack(F), np.stack(Y), meta)
