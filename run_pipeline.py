"""Pipeline complet Projet 2 SUP'COM : Phases 1 -> 4. Les résultats vont dans artifacts/.

    python run_pipeline.py            # tout (reprend là où il s'est arrêté)
    python run_pipeline.py --fast     # DL allégé (démo rapide sur CPU)
"""
import json, sys, time
import numpy as np
import pandas as pd

from sinert import config as C, ingest, simulate, tariff, evaluate as E, models as Mo

FAST = "--fast" in sys.argv
A = C.ART_DIR
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

# ------------------------------------------------------------ Phase 1
if not C.DATA_DIR.exists() or not any(C.DATA_DIR.iterdir()):
    log("Aucun export SInERT trouvé -> génération du jumeau numérique VMU-C")
    simulate.write_vmuc_exports()
raw = ingest.load_raw()
ingest.inventory(raw).to_csv(A / "inventaire.csv", index=False)
panel, flags, journal, weather = ingest.build_dataset(raw, ingest.load_weather())
panel.to_parquet(A / "panel.parquet"); flags.to_parquet(A / "flags.parquet")
journal.to_csv(A / "journal_nettoyage.csv")
if weather is not None:
    weather.to_frame("T_air").to_parquet(A / "weather.parquet")
for m in C.METERS:
    b = ingest.behaviour_params(panel[m])
    b["journalier"].to_parquet(A / f"journalier_{m}.parquet")
log("Phase 1 OK", panel.shape)

# ------------------------------------------------------------ Phase 2
ctx = Mo.Ctx(panel, weather)
Yv, Yt = ctx.truth(ctx.val_origins), ctx.truth(ctx.test_origins)
np.savez_compressed(A / "truth.npz", val=ctx.denorm(Yv), test=ctx.denorm(Yt),
                    val_origins=ctx.val_origins, test_origins=ctx.test_origins,
                    scales=np.stack([ctx.scales[m] for m in ctx.meters]))
PRED = A / "preds"; PRED.mkdir(exist_ok=True)


def save(name, pv, pt, train_s, n_params, infer_s):
    np.savez_compressed(PRED / f"{name}.npz", val=pv, test=pt)
    meta = json.loads((A / "meta.json").read_text()) if (A / "meta.json").exists() else {}
    meta[name] = {"train_s": train_s, "n_params": int(n_params), "infer_s": infer_s, "famille": Mo.FAMILY[name]}
    (A / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    log(f"  ✔ {name:18s} train={train_s:7.1f}s params={n_params:,}")


def done(name):
    return (PRED / f"{name}.npz").exists()


for name, lag in (("Persistance J-1", Mo.H), ("Persistance S-1", Mo.L)):
    if not done(name):
        t = time.time(); pv, pt = Mo.naive(ctx, ctx.val_origins, lag), Mo.naive(ctx, ctx.test_origins, lag)
        save(name, pv, pt, 0.0, 0, time.time() - t)

if not done("SARIMAX"):
    t = time.time()
    (pv, pt), npar = Mo.sarimax_forecast(ctx, [ctx.val_origins, ctx.test_origins])
    save("SARIMAX", pv, pt, time.time() - t, npar, 0.0)

for kind in ("RandomForest", "XGBoost", "LightGBM", "SVR"):
    if not done(kind):
        t = time.time(); mdl = Mo.TabularModel(kind).fit(ctx); tr = time.time() - t
        t = time.time(); pv, pt = mdl.predict(ctx, ctx.val_origins), mdl.predict(ctx, ctx.test_origins)
        save(kind, pv, pt, tr, mdl.n_params(), time.time() - t)

for name in Mo.DL_MODELS:
    if not done(name):
        rnn = name in ("LSTM", "Bi-LSTM", "GRU")
        kw = dict(epochs=8 if rnn else 12, stride=96 if rnn else 48, patience=3) if FAST else \
             dict(epochs=18 if rnn else 25, stride=48 if rnn else 32)
        model, tr, npar = Mo.train_dl(name, ctx, log=log, **kw)
        t = time.time(); pv, pt = Mo.predict_dl(model, ctx, ctx.val_origins), Mo.predict_dl(model, ctx, ctx.test_origins)
        save(name, pv, pt, tr, npar, time.time() - t)

# Méta-modèle : moyenne pondérée des 3 meilleurs sur la VALIDATION (pas de fuite du test)
meta = json.loads((A / "meta.json").read_text())
base = [n for n in meta if n != "Ensemble Champion"]
val_mae = {n: float(np.mean(np.abs(np.load(PRED / f"{n}.npz")["val"] - Yv))) for n in base}
top3 = sorted(val_mae, key=val_mae.get)[:3]
w = np.array([1 / val_mae[n] for n in top3]); w /= w.sum()
pv = sum(wi * np.load(PRED / f"{n}.npz")["val"] for wi, n in zip(w, top3))
pt = sum(wi * np.load(PRED / f"{n}.npz")["test"] for wi, n in zip(w, top3))
save("Ensemble Champion", pv, pt, sum(meta[n]["train_s"] for n in top3), sum(meta[n]["n_params"] for n in top3),
     sum(meta[n]["infer_s"] for n in top3))
meta = json.loads((A / "meta.json").read_text())
meta["Ensemble Champion"]["composition"] = dict(zip(top3, map(float, w)))
(A / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
log("Phase 2 OK – ensemble =", top3)

# ------------------------------------------------------------ Phases 3 & 4
Yt_phys = ctx.denorm(Yt)
test_idx = pd.DatetimeIndex(np.concatenate([ctx.idx[o:o + Mo.H] for o in ctx.test_origins]))
iT = ctx.meters.index("TGBT")


def to_df(Y):          # (D,96,4) -> DataFrame 15 min
    return pd.DataFrame(Y.reshape(-1, 4), index=test_idx, columns=C.TARGETS)


real_df = to_df(Yt_phys[iT])
bill_real = tariff.monthly_bill(real_df)
bill_real.to_csv(A / "facture_reelle_test.csv")
rows, bills = [], {"Réel": bill_real}
for name in meta:
    Yh = ctx.denorm(np.load(PRED / f"{name}.npz")["test"])
    Yh = np.maximum(Yh, 0)
    r = E.point_metrics(Yt_phys, Yh)
    pred_df = to_df(Yh[iT])
    gap, dDT, dpct = tariff.bill_gap(real_df, pred_df)
    bills[name] = tariff.monthly_bill(pred_df)
    r.update({"modèle": name, "famille": meta[name]["famille"], "ΔFacture_DT": dDT, "ΔFacture_%": dpct,
              "|ΔFacture_%|": abs(dpct), "ΔFacture_mensuel_moy_%": float(gap["Δ_%"].abs().mean()),
              "n_params": meta[name]["n_params"], "log10_params": np.log10(meta[name]["n_params"] + 1),
              "train_s": meta[name]["train_s"], "infer_s": meta[name]["infer_s"]})
    rows.append(r)
res = pd.DataFrame(rows).set_index("modèle")
res["score_TOPSIS"] = E.topsis(res)
res["pareto_temps_précision"] = E.pareto_front(res)
res["rang"] = res["score_TOPSIS"].rank(ascending=False).astype(int)
res = res.sort_values("rang")
res.to_csv(A / "benchmark.csv")
pd.concat(bills, names=["modèle"]).to_csv(A / "factures_par_modele.csv")
log("\n" + res[["famille", "MAPE_%", "PDE_%", "ΔFacture_%", "RMSE_Ea", "R2_moy", "train_s", "score_TOPSIS"]].round(3).to_string())

# Conformal sur le champion TOPSIS
champ = res.index[0]
cf = E.conformal_peak(ctx.denorm(Yv), ctx.denorm(np.load(PRED / f"{champ}.npz")["val"]))
np.save(A / "conformal_residus.npy", cf["residus"])

# Étude des descripteurs (augmenter / réduire) avec LightGBM
abl = []
for label, fs, temp in (("minimal : calendrier + y(t-672)", "minimal", False), ("lags sans météo", "lags", False),
                        ("complet sans météo", "full", False), ("complet + température", "full", True)):
    t = time.time(); mdl = Mo.TabularModel("LightGBM", use_temp=temp, feature_set=fs, n_train=60_000).fit(ctx)
    Yh = ctx.denorm(mdl.predict(ctx, ctx.test_origins))
    r = E.point_metrics(Yt_phys, Yh); r.update({"jeu": label, "n_descripteurs": mdl.n_features, "train_s": time.time() - t})
    abl.append(r)
pd.DataFrame(abl).set_index("jeu").to_csv(A / "ablation_descripteurs.csv")

# Optimisation de la puissance souscrite (sur la dernière année complète mesurée)
hist = panel["TGBT"].loc["2025-08-01":"2026-07-31"]
best_ps, best_cost = tariff.optimise_souscription(hist)
cur = tariff.monthly_bill(hist)[["DT_redevance", "DT_depassement"]].sum().sum()
(A / "souscription.json").write_text(json.dumps({"actuelle": C.P_SOUSCRITE, "cout_actuel_HT": cur,
                                                 "optimale": best_ps, "cout_optimal_HT": best_cost}, indent=1))
log("Terminé. Champion :", champ)
