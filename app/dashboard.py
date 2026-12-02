"""SUP'COM WattLab – Tableau de bord SCADA interactif (Phase 5).

    streamlit run app/dashboard.py
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sinert import config as C, tariff, evaluate as E          # noqa: E402
from sinert.calendar_tn import steg_poste, occupancy            # noqa: E402

A = C.ART_DIR
NAVY, TEAL, RED, AMBER, GREY = "#0B2A4A", "#14A3A3", "#D7263D", "#F4A259", "#8A99A8"
st.set_page_config(page_title="SUP'COM WattLab", page_icon="⚡", layout="wide")
st.markdown(f"""<style>
.block-container{{padding-top:1.2rem}}
.kpi{{background:linear-gradient(135deg,{NAVY},#123d66);color:#fff;border-radius:14px;padding:14px 18px}}
.kpi b{{font-size:1.6rem;display:block}} .kpi span{{opacity:.75;font-size:.8rem}}
.alert-r{{border-left:6px solid {RED};background:#fdecee;padding:10px 14px;border-radius:8px;margin:4px 0}}
.alert-a{{border-left:6px solid {AMBER};background:#fff4e8;padding:10px 14px;border-radius:8px;margin:4px 0}}
.alert-g{{border-left:6px solid {TEAL};background:#e8f7f7;padding:10px 14px;border-radius:8px;margin:4px 0}}
</style>""", unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><span>{label}</span><b>{value}</b><span>{sub}</span></div>', unsafe_allow_html=True)


@st.cache_data
def load():
    panel = pd.read_parquet(A / "panel.parquet")
    flags = pd.read_parquet(A / "flags.parquet")
    meta = json.loads((A / "meta.json").read_text()) if (A / "meta.json").exists() else {}
    tr = np.load(A / "truth.npz")
    bench = pd.read_csv(A / "benchmark.csv", index_col=0) if (A / "benchmark.csv").exists() else None
    return panel, flags, meta, dict(tr), bench


@st.cache_data
def preds(name):
    return np.load(A / "preds" / f"{name}.npz")["test"] * np.load(A / "truth.npz")["scales"][:, None, None, :]


panel, flags, meta, truth, bench = load()
panel_index: pd.DatetimeIndex = pd.DatetimeIndex(panel.index)
period_start, period_end = panel_index.min(), panel_index.max()
meters = list(C.METERS)
test_days = panel_index[truth["test_origins"]]
models = [m for m in meta if (A / "preds" / f"{m}.npz").exists()]

# ------------------------------------------------------------------ en-tête
c1, c2 = st.columns([3, 1])
c1.markdown(f"## ⚡ SUP'COM **WattLab** <span style='color:{GREY};font-size:1rem'>· jumeau énergétique SInERT · "
            f"compteurs EM24 → VMU-C → IA</span>", unsafe_allow_html=True)
src = "données simulées (jumeau numérique)" if (A / "_ground_truth_clean.parquet").exists() else "export SInERT réel"
c2.caption(f"Source : {src}\n\nPériode : {period_start:%d/%m/%Y} → {period_end:%d/%m/%Y}")

tabs = st.tabs(["🏛️ Historique", "⚔️ Arène IA", "💰 Facturation STEG", "🚨 Alertes", "🌞 Simulateur « Et si ? »"])

# ================================================================== 1. HISTORIQUE
with tabs[0]:
    a, b = st.columns([1, 3])
    m = a.selectbox("Compteur", meters, format_func=lambda k: C.METERS[k])
    rng_ = a.date_input("Période", (pd.Timestamp("2025-10-01").date(), pd.Timestamp("2025-12-31").date()),
                        min_value=period_start.date(), max_value=period_end.date())
    selected_dates = [day for day in rng_ if day is not None] if isinstance(rng_, tuple) else [rng_]
    if len(selected_dates) != 2:
        st.info("Sélectionnez les deux dates de la période.")
        st.stop()
    start_date, end_date = selected_dates
    s = panel[m].loc[str(start_date):str(end_date)]
    P = s["Ea"] / 0.25
    daily = pd.read_parquet(A / f"journalier_{m}.parquet").loc[str(start_date):str(end_date)]
    k = st.columns(6)
    kpi(k[0], "Énergie période", f"{s['Ea'].sum()/1000:,.1f} MWh")
    kpi(k[1], "Pointe Pmax", f"{s['Pmax'].max():,.0f} kW", f"le {s['Pmax'].idxmax():%d/%m %H:%M}")
    kpi(k[2], "Smax", f"{s['Smax'].max():,.0f} kVA")
    kpi(k[3], "Creux (base load)", f"{P.min():,.0f} kW", f"heure médiane {daily['heure_creux'].mode().iat[0]}")
    kpi(k[4], "Facteur de charge", f"{daily['facteur_charge'].mean():.2f}")
    kpi(k[5], "cos φ", f"{s['Ea'].sum()/np.hypot(s['Ea'].sum(), s['Er'].sum()):.3f}")
    g1, g2 = st.columns([2, 1])
    fig = go.Figure()
    fig.add_scatter(x=s.index, y=s["Pmax"], name="Pmax (kW dmd MAX)", line=dict(color=RED, width=0.8))
    fig.add_scatter(x=s.index, y=P, name="P moyenne (kW)", line=dict(color=NAVY, width=1))
    imp = flags[m]["Ea"].loc[s.index] > 0
    fig.add_scatter(x=s.index[imp], y=P[imp], mode="markers", name="valeurs imputées", marker=dict(color=AMBER, size=3))
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0), title="Courbe de charge 15 min", legend=dict(orientation="h"))
    g1.plotly_chart(fig, use_container_width=True)
    hm = P.groupby([P.index.date, P.index.hour + P.index.minute / 60]).mean().unstack()
    g2.plotly_chart(px.imshow(hm.T, aspect="auto", origin="lower", color_continuous_scale="Turbo",
                              labels=dict(x="jour", y="heure", color="kW"), title="Carte thermique jour × heure")
                    .update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0)), use_container_width=True)
    g3, g4, g5 = st.columns(3)
    occ = occupancy(P.index)["regime"]
    prof = P.groupby([np.where(occ.isin(["cours", "examens"]), "Semaine d'études", "Vacances / fermé")
                      + np.where(P.index.dayofweek >= 5, " · week-end", " · semaine"),
                      P.index.hour + P.index.minute / 60]).mean().unstack(0)
    g3.plotly_chart(px.line(prof, title="Profils journaliers types", labels=dict(value="kW", index="heure"))
                    .update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0), legend_title=""), use_container_width=True)
    g4.plotly_chart(px.box(daily.reset_index(), x="regime", y="pointe_kW", color="jour_type",
                           title="Pointe journalière par régime", color_discrete_sequence=[NAVY, TEAL])
                    .update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0)), use_container_width=True)
    act = pd.DataFrame({"activation": pd.to_datetime(daily["activation"], format="%H:%M").dt.hour
                        + pd.to_datetime(daily["activation"], format="%H:%M").dt.minute / 60,
                        "désactivation": pd.to_datetime(daily["desactivation"], format="%H:%M").dt.hour
                        + pd.to_datetime(daily["desactivation"], format="%H:%M").dt.minute / 60})
    g5.plotly_chart(px.histogram(act.melt(), x="value", color="variable", nbins=48, barmode="overlay",
                                 title="Heures d'activation / désactivation", color_discrete_sequence=[TEAL, RED])
                    .update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0), xaxis_title="heure"), use_container_width=True)
    with st.expander("Tableau des paramètres journaliers"):
        st.dataframe(daily.round(2), use_container_width=True)

# ================================================================== 2. ARENE
with tabs[1]:
    if bench is None:
        st.info("Benchmark en cours de calcul… relancez quand run_pipeline.py est terminé.")
    else:
        st.markdown("#### Classement multi-critères (TOPSIS) – ajustez les poids selon l'objectif métier")
        wcols = st.columns(8)
        crit = {}
        for c_, (key, (w0, sgn)) in zip(wcols, E.DEFAULT_CRITERIA.items()):
            crit[key] = (c_.slider(key, 0.0, 1.0, float(w0), 0.05), sgn)
        b2 = bench.copy()
        b2["score_TOPSIS"] = E.topsis(b2, crit)
        b2 = b2.sort_values("score_TOPSIS", ascending=False)
        b2.insert(0, "🏅", ["🥇", "🥈", "🥉"] + [""] * (len(b2) - 3))
        show = ["🏅", "famille", "score_TOPSIS", "MAPE_%", "PDE_P_%", "PDE_S_%", "ΔFacture_DT", "ΔFacture_%",
                "RMSE_Ea", "MAE_Ea", "MAE_P", "R2_moy", "n_params", "train_s"]
        st.dataframe(b2[show].style.format(precision=3).background_gradient(subset=["score_TOPSIS"], cmap="Greens")
                     .background_gradient(subset=["MAPE_%", "PDE_P_%"], cmap="Reds"), use_container_width=True, height=420)
        p1, p2 = st.columns(2)
        fp = px.scatter(b2.reset_index(), x="train_s", y="MAPE_%", color="famille", size=np.clip(b2["score_TOPSIS"], 0.05, 1) * 30,
                        hover_name="modèle", log_x=True, title="Frugalité vs précision (taille = score TOPSIS)")
        p1.plotly_chart(fp.update_layout(height=380, margin=dict(l=0, r=0, t=30, b=0)), use_container_width=True)
        top = b2.index[:5]
        radar_cols = ["MAPE_%", "PDE_%", "|ΔFacture_%|", "RMSE_Ea", "train_s"]
        R = b2.loc[:, radar_cols]
        R = 1 - (R - R.min()) / (R.max() - R.min() + 1e-9)
        fr = go.Figure()
        for n in top:
            fr.add_scatterpolar(r=list(R.loc[n]) + [R.loc[n].iat[0]], theta=radar_cols + [radar_cols[0]], name=n, fill="toself", opacity=0.45)
        fr.update_layout(title="Radar du Top 5 (1 = meilleur)", height=380, margin=dict(l=30, r=30, t=40, b=0))
        p2.plotly_chart(fr, use_container_width=True)

        st.markdown("#### Superposition réel vs prédit")
        s1, s2, s3 = st.columns([1, 2, 1])
        mm = s1.selectbox("Compteur ", meters, format_func=lambda k: C.METERS[k], key="am")
        sel = s2.multiselect("Modèles", models, default=list(b2.index[:3]))
        var = s3.selectbox("Grandeur", C.TARGETS, index=2)
        d0 = st.select_slider("Fenêtre (7 jours à partir de)", options=list(test_days.date[:-6]), value=test_days.date[30])
        di = list(test_days.date).index(d0)
        mi, vi = meters.index(mm), C.TARGETS.index(var)
        idx = pd.date_range(test_days[di], periods=7 * 96, freq="15min")
        fg = go.Figure()
        fg.add_scatter(x=idx, y=truth["test"][mi, di:di + 7, :, vi].ravel(), name="Réel", line=dict(color="black", width=2))
        for n in sel:
            fg.add_scatter(x=idx, y=preds(n)[mi, di:di + 7, :, vi].ravel(), name=n, line=dict(width=1.2))
        fg.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
        st.plotly_chart(fg, use_container_width=True)
        if "Ensemble Champion" in meta:
            st.caption("Ensemble Champion = " + " + ".join(f"{k} ({v:.0%})" for k, v in meta["Ensemble Champion"].get("composition", {}).items()))

# ================================================================== 3. FINANCIER
with tabs[2]:
    if bench is None:
        st.info("Benchmark en cours…")
    else:
        bills = pd.read_csv(A / "factures_par_modele.csv", index_col=[0, 1])
        real = bills.loc["Réel"]
        f1, f2 = st.columns([1, 2])
        pf_mode = f1.radio("Règle cos φ", ["cahier", "steg"], format_func=lambda x: {"cahier": "Cahier des charges (PF<0.9 pénalisé)", "steg": "STEG officielle (bande 0.8-0.9)"}[x])
        mod = f1.selectbox("Modèle prédictif", list(bench.index))
        pr = bills.loc[mod]
        k = st.columns(4)
        kpi(k[0], "Facture réelle (test, TTC)", f"{real['DT_TTC'].sum():,.0f} DT", f"{len(real)} mois")
        kpi(k[1], f"Facture prédite – {mod}", f"{pr['DT_TTC'].sum():,.0f} DT")
        dd = pr["DT_TTC"].sum() - real["DT_TTC"].sum()
        kpi(k[2], "ΔFacture", f"{dd:+,.0f} DT", f"{100*dd/real['DT_TTC'].sum():+.2f} %")
        kpi(k[3], "cos φ moyen", f"{real['cos_phi'].mean():.3f}")
        parts = ["DT_jour", "DT_pointe", "DT_pointe_matin_ete", "DT_soir", "DT_nuit", "DT_ajust_cosphi", "DT_redevance", "DT_depassement", "DT_taxes_kwh", "DT_TVA"]
        dec = pd.concat({"Réel": real[parts], mod: pr[parts]}).reset_index().melt(id_vars=["level_0", "mois"])
        dec.columns = ["série", "mois", "poste", "DT"]
        f2.plotly_chart(px.bar(dec, x="mois", y="DT", color="poste", facet_col="série", title="Décomposition mensuelle de la facture",
                               color_discrete_sequence=px.colors.qualitative.Safe).update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0)),
                        use_container_width=True)
        gaps = bench[["ΔFacture_DT", "ΔFacture_%"]].sort_values("ΔFacture_%")
        st.plotly_chart(px.bar(gaps.reset_index(), x="modèle", y="ΔFacture_%", color="ΔFacture_%", color_continuous_scale="RdBu_r",
                               range_color=[-gaps["ΔFacture_%"].abs().max(), gaps["ΔFacture_%"].abs().max()],
                               title="Écart de facturation inter-modèles (prédit − réel, %)").update_layout(height=330), use_container_width=True)
        st.markdown("#### Optimiseur de puissance souscrite (dernière année mesurée)")
        sj = json.loads((A / "souscription.json").read_text()) if (A / "souscription.json").exists() else None
        if sj:
            o1, o2, o3 = st.columns(3)
            o1.write(pd.DataFrame({"actuelle (kW)": sj["actuelle"], "optimale (kW)": sj["optimale"]}))
            kpi(o2, "Redevance + dépassements actuels", f"{sj['cout_actuel_HT']:,.0f} DT HT/an")
            kpi(o3, "Après optimisation", f"{sj['cout_optimal_HT']:,.0f} DT HT/an", f"économie {sj['cout_actuel_HT']-sj['cout_optimal_HT']:,.0f} DT/an")

# ================================================================== 4. ALERTES
with tabs[3]:
    if bench is None:
        st.info("Benchmark en cours…")
    else:
        champ = bench.index[0]
        res = np.load(A / "conformal_residus.npy")
        iT = meters.index("TGBT")
        P_hat = preds(champ)[iT]
        a1, a2 = st.columns([1, 2])
        day = a1.select_slider("Jour prévu (J+1)", options=list(test_days.date), value=test_days.date[60])
        di = list(test_days.date).index(day)
        idx = pd.date_range(test_days[di], periods=96, freq="15min")
        post = steg_poste(idx)
        ps = {**C.P_SOUSCRITE}
        for p in ps:
            ps[p] = a1.number_input(f"P souscrite {p} (kW)", 50, 1000, int(ps[p]), 10)
        s_tr = a1.number_input("Transformateur (kVA)", 100, 2000, C.S_TRANSFO_KVA, 10)
        q = np.quantile(res, [0.05, 0.95])
        lo, hi = P_hat[di, :, 2] * (1 + q[0]), P_hat[di, :, 2] * (1 + q[1])
        f = go.Figure()
        f.add_scatter(x=idx, y=hi, line=dict(width=0), showlegend=False)
        f.add_scatter(x=idx, y=lo, fill="tonexty", fillcolor="rgba(20,163,163,.2)", line=dict(width=0), name="intervalle conforme 90 %")
        f.add_scatter(x=idx, y=P_hat[di, :, 2], name=f"Pmax prévu ({champ})", line=dict(color=TEAL, width=2))
        f.add_scatter(x=idx, y=truth["test"][iT, di, :, 2], name="Pmax réel (a posteriori)", line=dict(color="black", dash="dot"))
        f.add_scatter(x=idx, y=[ps.get(p, np.nan) if p != "nuit" else np.nan for p in post], name="P souscrite du poste", line=dict(color=RED, dash="dash"))
        f.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
        a2.plotly_chart(f, use_container_width=True)
        st.markdown("#### Indicateurs d'alerte")
        for p in [p for p in ps if p in set(post)]:
            mask = post == p
            pk = P_hat[di, mask, 2].max()
            prob = float(E.exceed_probability(pk, ps[p], res)[0])
            cls = "alert-r" if prob > 0.3 else "alert-a" if prob > 0.05 else "alert-g"
            st.markdown(f'<div class="{cls}"><b>Poste {p}</b> – pointe prévue {pk:,.0f} kW / souscrite {ps[p]} kW → '
                        f'probabilité de dépassement <b>{prob:.0%}</b></div>', unsafe_allow_html=True)
        Shat = preds(champ)[iT, di, :, 3].max()
        cls = "alert-r" if Shat > 0.9 * s_tr else "alert-a" if Shat > 0.75 * s_tr else "alert-g"
        st.markdown(f'<div class="{cls}"><b>Transformateur</b> – Smax prévu {Shat:,.0f} kVA = {100*Shat/s_tr:.0f} % de la puissance nominale</div>', unsafe_allow_html=True)
        pfm = panel["TGBT"].resample("MS").sum()
        pfm = pfm["Ea"] / np.hypot(pfm["Ea"], pfm["Er"])
        bad = pfm[pfm < 0.9]
        cls = "alert-r" if (bad < 0.85).any() else "alert-a" if len(bad) else "alert-g"
        st.markdown(f'<div class="{cls}"><b>Facteur de puissance</b> – {len(bad)} mois sous 0.90 '
                    f'({", ".join(f"{i:%m/%Y}: {v:.3f}" for i, v in bad.items()) or "aucun"})</div>', unsafe_allow_html=True)
        pfm_m = {m_: (lambda x: x["Ea"] / np.hypot(x["Ea"], x["Er"]))(panel[m_].resample("W").sum()) for m_ in meters}
        st.plotly_chart(px.line(pd.DataFrame(pfm_m), title="cos φ hebdomadaire par départ (seuil 0.90)").add_hline(y=0.9, line_color=RED, line_dash="dash")
                        .update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0)), use_container_width=True)

# ================================================================== 5. SIMULATEUR
with tabs[4]:
    st.markdown("#### Que gagnerait SUP'COM si… ? (année Août 2025 → Juillet 2026, compteur TGBT)")
    base = pd.DataFrame(panel["TGBT"].loc["2025-08-01":"2026-07-31"][["Ea", "Er", "Pmax"]]).copy()
    c1, c2, c3, c4 = st.columns(4)
    kwc = c1.slider("☀️ Photovoltaïque en toiture (kWc)", 0, 400, 150, 10)
    shift = c2.slider("❄️ Pré-climatisation : % de la clim déplacée hors pointe", 0, 60, 25, 5)
    pf_t = c3.slider("🔋 cos φ cible (batterie de condensateurs)", 0.85, 0.99, 0.95, 0.01)
    led = c4.slider("💡 Rénovation LED + extinction nocturne (% éclairage économisé)", 0, 80, 50, 5)
    idx = pd.DatetimeIndex(base.index)
    doy = idx.day_of_year.to_numpy(); h = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    decl = 23.44 * np.sin(np.radians(360 / 365 * (doy - 81)))
    elev = np.maximum(np.sin(np.radians(36.85)) * np.sin(np.radians(decl)) +
                      np.cos(np.radians(36.85)) * np.cos(np.radians(decl)) * np.cos(np.radians(15 * (h - 12.8))), 0)
    rng = np.random.default_rng(7)
    n_days = len(idx[::96])
    cloud = np.repeat(np.clip(1 - rng.beta(1.2, 4 + 4 * np.isin(idx.month[::96], [6, 7, 8]), n_days), 0.2, 1), 96)[:len(idx)]
    pv_shape = elev ** 1.15 * cloud
    pv = pv_shape / (pv_shape.sum() * 0.25) * C.PV_YIELD_KWH_KWC * kwc            # kW
    P0 = base["Ea"].to_numpy() / 0.25
    post = steg_poste(idx)
    peak_mask = np.isin(post, ["pointe", "pointe_matin_ete", "soir"])
    hvac = np.clip(P0 - np.percentile(P0, 20), 0, None) * 0.35
    moved = hvac * peak_mask * shift / 100
    # report de la charge déplacée sur les 2 h précédant le poste (pré-refroidissement), rendement 90 %
    back = np.roll(moved, -8) * 1.1
    night_light = ((h >= 18.5) | (h < 6.25)) * 8.0 * led / 100
    P1 = np.clip(P0 - moved + back - night_light - pv, 0, None)
    new = base.copy()
    new["Ea"] = P1 * 0.25
    new["Pmax"] = np.clip(base["Pmax"].to_numpy() - moved + back - night_light - pv * 0.7, 0, None)
    tan_t = np.tan(np.arccos(pf_t))
    new["Er"] = np.minimum(base["Er"].to_numpy(), new["Ea"].to_numpy() * tan_t)
    b0, b1 = tariff.monthly_bill(base), tariff.monthly_bill(new)
    gain = b0["DT_TTC"].sum() - b1["DT_TTC"].sum()
    qc = max(0, (P0.mean()) * (np.tan(np.arccos(b0["cos_phi"].mean())) - tan_t))
    k = st.columns(5)
    kpi(k[0], "Facture annuelle actuelle", f"{b0['DT_TTC'].sum():,.0f} DT")
    kpi(k[1], "Facture simulée", f"{b1['DT_TTC'].sum():,.0f} DT")
    kpi(k[2], "Économie annuelle", f"{gain:,.0f} DT", f"{100*gain/b0['DT_TTC'].sum():.1f} %")
    kpi(k[3], "CO₂ évité", f"{(base['Ea'].sum()-new['Ea'].sum())*C.CO2_KG_KWH/1000:,.0f} t/an", f"facteur {C.CO2_KG_KWH} kg/kWh (hyp.)")
    kpi(k[4], "Batterie de condensateurs", f"≈ {qc:,.0f} kVAr", "Qc = P·(tanφ₁ − tanφ₂)")
    cc1, cc2 = st.columns([2, 1])
    w = slice(96 * 160, 96 * 167)
    fs = go.Figure()
    fs.add_scatter(x=idx[w], y=P0[w], name="actuel", line=dict(color=GREY))
    fs.add_scatter(x=idx[w], y=P1[w], name="simulé", line=dict(color=TEAL))
    fs.add_scatter(x=idx[w], y=pv[w], name="production PV", line=dict(color=AMBER, dash="dot"))
    fs.update_layout(title="Semaine type (janvier)", height=340, margin=dict(l=0, r=0, t=30, b=0), legend=dict(orientation="h"))
    cc1.plotly_chart(fs, use_container_width=True)
    capex = cc2.number_input("Coût PV clé en main (DT/kWc, hypothèse)", 1000, 6000, 2800, 100)
    pv_gain = gain if kwc else 0
    cc2.metric("Retour sur investissement PV (approx.)", f"{kwc*capex/max(pv_gain,1):.1f} ans" if kwc else "—")
    cc2.caption("Modèle PV simplifié (géométrie solaire Tunis 36.85°N + nébulosité aléatoire, productible "
                f"{C.PV_YIELD_KWH_KWC} kWh/kWc/an). Pour un dimensionnement réel : PVGIS / relevés SInERT.")

