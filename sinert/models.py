"""Phase 2 : panoplie de modèles (6 familles) pour la prévision J+1 (96 pas x 4 sorties).

Protocole commun « day-ahead » : chaque jour à minuit, on prédit les 96 quarts
d'heure du lendemain pour Ea, Er, Pmax, Smax à partir de la semaine passée
(672 pas) et du calendrier connu à l'avance.

Toutes les séries sont normalisées par compteur (÷ moyenne d'apprentissage) :
on entraîne UN modèle global pour les 6 compteurs (transfert entre bâtiments).
"""
import time
import numpy as np
import pandas as pd

from . import config as C
from .calendar_tn import calendar_features

H, L = C.STEPS_DAY, C.STEPS_WEEK


# =============================================================== utilitaires
class Ctx:
    """Contexte partagé : panel normalisé, calendrier, découpages."""

    def __init__(self, panel, weather):
        self.meters = list(C.METERS)
        self.idx = panel.index
        tr = panel.loc[:C.TRAIN_END]
        self.scales = {m: tr[m][C.TARGETS].mean().to_numpy(np.float32) for m in self.meters}
        self.V = np.stack([panel[m][C.TARGETS].to_numpy(np.float32) / self.scales[m] for m in self.meters])  # (M,N,4)
        self.cal = calendar_features(panel.index)[C.CAL_FEATS].to_numpy(np.float32)                       # (N,7)
        t = weather.to_numpy(np.float32) if weather is not None else np.zeros(len(panel), np.float32)
        self.temp = ((t - 19) / 7).astype(np.float32)
        pos = lambda ts: int(self.idx.get_indexer([pd.Timestamp(ts)])[0])
        self.i_train_end = pos(C.TRAIN_END) + 1
        self.i_val_end = pos(C.VAL_END) + 1
        self.i_test_end = pos(C.TEST_END) + 1
        # origines (minuit) des jours de validation et de test
        self.val_origins = np.arange(self.i_train_end, self.i_val_end, H)
        self.test_origins = np.arange(self.i_val_end, self.i_test_end, H)

    def truth(self, origins):
        return np.stack([[self.V[m, o:o + H] for o in origins] for m in range(len(self.meters))])  # (M,D,96,4)

    def denorm(self, Y):
        s = np.stack([self.scales[m] for m in self.meters])[:, None, None, :]
        return Y * s


# =============================================================== 1. baselines
def naive(ctx, origins, lag):
    return np.stack([[ctx.V[m, o - lag:o - lag + H] for o in origins] for m in range(len(ctx.meters))])


# =============================================================== 2. statistique
def sarimax_forecast(ctx, origins_list, fit_weeks=6, use_temp=True):
    """SARIMAX(1,0,1) à erreurs ARMA ; saisonnalités journalière et hebdomadaire
    portées par les régresseurs y(t-96), y(t-672) + calendrier + température.
    Prévision multi-pas : x(t+h)·β + φ^h · u(t) (récursion de l'erreur ARMA)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings
    warnings.filterwarnings("ignore")
    M = len(ctx.meters)
    outs = [np.zeros((M, len(o), H, 4), np.float32) for o in origins_list]
    n_params = 0
    for m in range(M):
        for k in range(4):
            y = ctx.V[m, :, k]
            ex = np.column_stack([np.r_[np.full(H, np.nan), y[:-H]], np.r_[np.full(L, np.nan), y[:-L]],
                                  ctx.cal] + ([ctx.temp] if use_temp else []))
            a = ctx.i_train_end - fit_weeks * L
            res = SARIMAX(y[a:ctx.i_train_end], exog=ex[a:ctx.i_train_end], order=(1, 0, 1),
                          trend="c").fit(disp=False, maxiter=60)
            p = res.params
            beta = p[1:1 + ex.shape[1]]; c0 = p[0]; phi = p[1 + ex.shape[1]]
            n_params += len(p)
            for oi, origins in enumerate(origins_list):
                for di, o in enumerate(origins):
                    u = y[o - 1] - (c0 + ex[o - 1] @ beta)
                    hh = np.arange(1, H + 1)
                    outs[oi][m, di, :, k] = c0 + ex[o:o + H] @ beta + (phi ** hh) * u
    return outs, n_params


# =============================================================== 3. machine learning
def tabular(ctx, t_index, use_temp=True, feature_set="full"):
    """Variables tabulaires pour la cible au pas t (toutes connues à minuit la veille)."""
    M = len(ctx.meters)
    rows = []
    for m in range(M):
        V = ctx.V[m]
        t = t_index
        day0 = (t // H) * H                                   # minuit du jour cible
        f = [ctx.cal[t]]
        if feature_set in ("full", "lags"):
            f += [V[t - H], V[t - 2 * H], V[t - L], V[t - 2 * L]]
        elif feature_set == "minimal":
            f += [V[t - L][:, [0, 2]]]
        if feature_set == "full":
            # statistiques de la veille (vectorisé par cumul)
            cs = np.cumsum(np.r_[np.zeros((1, 4)), V], 0)
            f.append((cs[day0] - cs[day0 - H]) / H)
            mx = pd.DataFrame(V[:, 2]).rolling(H).max().to_numpy()[:, 0]
            f.append(mx[day0 - 1][:, None])
        oh = np.zeros((len(t), M), np.float32); oh[:, m] = 1
        f.append(oh)
        if use_temp:
            f.append(ctx.temp[t][:, None])
        rows.append(np.concatenate(f, 1).astype(np.float32))
    return rows                                               # liste par compteur (len(t), F)


def _origin_steps(origins):
    return (np.asarray(origins)[:, None] + np.arange(H)[None]).ravel()


class TabularModel:
    def __init__(self, kind, use_temp=True, feature_set="full", n_train=120_000, seed=C.SEED):
        self.kind, self.use_temp, self.fs, self.n_train, self.seed = kind, use_temp, feature_set, n_train, seed

    def _make(self):
        if self.kind == "RandomForest":
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(n_estimators=120, max_depth=18, min_samples_leaf=4, max_features=0.5,
                                         n_jobs=-1, random_state=self.seed)
        if self.kind == "LightGBM":
            import lightgbm as lgb
            return lgb.LGBMRegressor(n_estimators=700, learning_rate=0.04, num_leaves=63, subsample=0.8,
                                     subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=self.seed)
        if self.kind == "XGBoost":
            import xgboost as xgb
            return xgb.XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.8,
                                    colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=self.seed)
        if self.kind == "SVR":
            from sklearn.svm import SVR
            return SVR(C=3.0, epsilon=0.02, gamma="scale")

    def fit(self, ctx):
        rng = np.random.default_rng(self.seed)
        t = np.arange(2 * L, ctx.i_train_end)
        X = np.concatenate(tabular(ctx, t, self.use_temp, self.fs))
        Y = np.concatenate([ctx.V[m, t] for m in range(len(ctx.meters))])
        n = 7000 if self.kind == "SVR" else self.n_train
        sel = rng.choice(len(X), min(n, len(X)), replace=False)
        X, Y = X[sel], Y[sel]
        if self.kind == "RandomForest":
            self.models = [self._make().fit(X, Y)]
        else:
            self.models = [self._make().fit(X, Y[:, k]) for k in range(4)]
        self.n_features = X.shape[1]
        return self

    def predict(self, ctx, origins):
        t = _origin_steps(origins)
        Xs = tabular(ctx, t, self.use_temp, self.fs)
        out = []
        for X in Xs:
            if self.kind == "RandomForest":
                y = self.models[0].predict(X)
            else:
                y = np.column_stack([mdl.predict(X) for mdl in self.models])
            out.append(y.reshape(len(origins), H, 4))
        return np.stack(out).astype(np.float32)

    def n_params(self):
        if self.kind == "RandomForest":
            return int(sum(e.tree_.node_count for e in self.models[0].estimators_))
        if self.kind == "LightGBM":
            return int(sum(m.booster_.trees_to_dataframe().shape[0] for m in self.models))
        if self.kind == "XGBoost":
            return int(sum(m.get_booster().trees_to_dataframe().shape[0] for m in self.models))
        if self.kind == "SVR":
            return int(sum(m.support_vectors_.size + m.dual_coef_.size for m in self.models))


# =============================================================== 4-6. deep learning
def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def build_dl(name, n_in=11, n_cal=7, hid=64):
    torch = _torch(); nn = torch.nn

    class Head(nn.Module):
        """Décodeur multi-sorties partagé : pour chaque pas k du jour cible,
        [code de la semaine passée, calendrier connu en k, y(k-96), y(k-672)] -> 4 sorties.
        Sortie = MLP + combinaison apprise des persistances (apprentissage résiduel)."""

        def __init__(self, z):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(z + n_cal + 8, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(),
                                     nn.Linear(64, 4))
            self.a = nn.Parameter(torch.full((4,), 0.5)); self.b = nn.Parameter(torch.full((4,), 0.4))

        def forward(self, z, x, f):
            yd, yw = x[:, -H:, :4], x[:, -L:-L + H, :4]
            zz = z[:, None, :].expand(-1, H, -1)
            return self.mlp(torch.cat([zz, f, yd, yw], -1)) + self.a * yd + self.b * yw

    class RNN(nn.Module):
        def __init__(self, cell, bi=False):
            super().__init__()
            h = hid // 2 + 16 if bi else hid
            self.pool = nn.AvgPool1d(2)                   # 672 -> 336 pas (30 min) : 2x plus rapide sur CPU
            self.rnn = getattr(nn, cell)(n_in, h, batch_first=True, bidirectional=bi)
            self.head = Head(h * (2 if bi else 1))

        def forward(self, x, f):
            s = self.pool(x.transpose(1, 2)).transpose(1, 2)
            o, _ = self.rnn(s)
            z = o[:, -1] if not self.rnn.bidirectional else torch.cat([o[:, -1, :o.shape[-1] // 2], o[:, 0, o.shape[-1] // 2:]], -1)
            return self.head(z, x, f)

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Conv1d(n_in, 32, 7, 2, 3), nn.ReLU(), nn.Conv1d(32, 64, 5, 2, 2), nn.ReLU(),
                                     nn.Conv1d(64, 64, 5, 2, 2), nn.ReLU(), nn.AdaptiveAvgPool1d(8), nn.Flatten(),
                                     nn.Linear(512, hid), nn.ReLU())
            self.head = Head(hid)

        def forward(self, x, f):
            return self.head(self.net(x.transpose(1, 2)), x, f)

    class ResBlock(nn.Module):
        def __init__(self, c_in, c_out, stride=1, dil=1, causal=False):
            super().__init__()
            k = 3; pad = dil * (k - 1)
            self.causal, self.pad = causal, pad
            self.c1 = nn.Conv1d(c_in, c_out, k, stride, 0 if causal else dil, dilation=dil)
            self.b1 = nn.BatchNorm1d(c_out)
            self.c2 = nn.Conv1d(c_out, c_out, k, 1, 0 if causal else dil, dilation=dil)
            self.b2 = nn.BatchNorm1d(c_out)
            self.skip = nn.Conv1d(c_in, c_out, 1, stride) if (c_in != c_out or stride != 1) else nn.Identity()

        def forward(self, x):
            F_ = torch.nn.functional
            if self.causal:
                h = F_.relu(self.b1(self.c1(F_.pad(x, (self.pad, 0)))))
                h = self.b2(self.c2(F_.pad(h, (self.pad, 0))))
            else:
                h = F_.relu(self.b1(self.c1(x)))
                h = self.b2(self.c2(h))
            return F_.relu(h + self.skip(x))

    class ResNet1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Conv1d(n_in, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.ReLU(),
                                     ResBlock(32, 32), ResBlock(32, 64, 2), ResBlock(64, 64, 2), ResBlock(64, 64, 2),
                                     nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(256, hid), nn.ReLU())
            self.head = Head(hid)

        def forward(self, x, f):
            return self.head(self.net(x.transpose(1, 2)), x, f)

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AvgPool1d(2)
            layers, c = [], n_in
            for d in (1, 2, 4, 8, 16, 32, 64, 128):        # champ réceptif 1021 pas > 336
                layers.append(ResBlock(c, 32, 1, d, causal=True)); c = 32
            self.net = nn.Sequential(*layers)
            self.head = Head(32)

        def forward(self, x, f):
            h = self.net(self.pool(x.transpose(1, 2)))
            return self.head(h[:, :, -1], x, f)

    class Transformer(nn.Module):
        def __init__(self, patch=16, d=64):
            super().__init__()
            self.patch = patch
            self.emb = nn.Linear(n_in * patch, d)
            self.pos = nn.Parameter(torch.randn(1, L // patch, d) * 0.02)
            layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.1, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)
            self.head = Head(2 * d)

        def forward(self, x, f):
            B = x.shape[0]
            p = x.reshape(B, L // self.patch, self.patch * x.shape[-1])
            h = self.enc(self.emb(p) + self.pos)
            return self.head(torch.cat([h.mean(1), h[:, -1]], -1), x, f)

    class CNNLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(n_in, 32, 5, 2, 2), nn.ReLU(), nn.Conv1d(32, 48, 5, 2, 2), nn.ReLU())
            self.lstm = nn.LSTM(48, hid, batch_first=True)
            self.head = Head(hid)

        def forward(self, x, f):
            h = self.conv(x.transpose(1, 2)).transpose(1, 2)
            o, _ = self.lstm(h)
            return self.head(o[:, -1], x, f)

    return {"LSTM": lambda: RNN("LSTM"), "Bi-LSTM": lambda: RNN("LSTM", bi=True), "GRU": lambda: RNN("GRU"),
            "CNN-1D": CNN, "ResNet-1D": ResNet1D, "TCN": TCN, "Transformer": Transformer,
            "CNN-LSTM": CNNLSTM}[name]()


def windows(ctx, origins):
    X = np.stack([np.concatenate([ctx.V[m, o - L:o], ctx.cal[o - L:o]], 1)
                  for m in range(len(ctx.meters)) for o in origins])
    F = np.stack([ctx.cal[o:o + H] for m in range(len(ctx.meters)) for o in origins])
    Y = np.stack([ctx.V[m, o:o + H] for m in range(len(ctx.meters)) for o in origins])
    return X, F, Y


def peak_aware_loss(torch, yh, y, lam=0.5):
    """MSE + pénalité sur l'erreur de pointe journalière (Pmax, Smax) -> améliore le PDE."""
    mse = ((yh - y) ** 2).mean()
    pk = ((yh[:, :, 2:].max(1).values - y[:, :, 2:].max(1).values) ** 2).mean()
    return mse + lam * pk


def train_dl(name, ctx, epochs=25, batch=128, lr=2e-3, patience=4, stride=32, seed=C.SEED, log=print):
    torch = _torch()
    torch.manual_seed(seed); np.random.seed(seed)
    tr_orig = np.arange(L + H, ctx.i_train_end - H, stride)
    Xtr, Ftr, Ytr = map(torch.from_numpy, windows(ctx, tr_orig))
    Xva, Fva, Yva = map(torch.from_numpy, windows(ctx, ctx.val_origins))
    model = build_dl(name)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(Xtr) // batch + 1))
    best, best_state, bad = 1e9, None, 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = peak_aware_loss(torch, model(Xtr[b], Ftr[b]), Ytr[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(peak_aware_loss(torch, model(Xva, Fva), Yva))
        log(f"  {name} epoch {ep + 1:02d} val={vl:.4f} ({time.time() - t0:.0f}s)")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, time.time() - t0, sum(p.numel() for p in model.parameters())


def predict_dl(model, ctx, origins):
    torch = _torch()
    X, F, _ = windows(ctx, origins)
    with torch.no_grad():
        Y = np.concatenate([model(torch.from_numpy(X[i:i + 256]), torch.from_numpy(F[i:i + 256])).numpy()
                            for i in range(0, len(X), 256)])
    return Y.reshape(len(ctx.meters), len(origins), H, 4)


DL_MODELS = ["LSTM", "Bi-LSTM", "GRU", "CNN-1D", "ResNet-1D", "TCN", "Transformer", "CNN-LSTM"]
FAMILY = {"Persistance J-1": "Référence", "Persistance S-1": "Référence", "SARIMAX": "Statistique",
          "RandomForest": "Machine Learning", "XGBoost": "Machine Learning", "LightGBM": "Machine Learning",
          "SVR": "Machine Learning", "LSTM": "DL récurrent", "Bi-LSTM": "DL récurrent", "GRU": "DL récurrent",
          "CNN-1D": "DL convolutif", "ResNet-1D": "DL convolutif", "TCN": "DL convolutif",
          "Transformer": "Transformer & hybride", "CNN-LSTM": "Transformer & hybride",
          "Ensemble Champion": "Méta-modèle"}
