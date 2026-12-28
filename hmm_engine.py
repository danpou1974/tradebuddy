"""
hmm_engine.py
=============
Motor HMM de detección de regímenes de mercado.
7 regímenes: Bajista Fuerte, Bajista, Distribución, Lateral,
             Acumulación, Alcista, Alcista Fuerte.
Soporta múltiples timeframes con votación ponderada.
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
from typing import Optional
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

TIMEFRAME_WEIGHTS = {"5m": 1, "15m": 2, "1h": 3, "4h": 4, "1d": 5}

# 7 regímenes ordenados de más bajista a más alcista
ALL_REGIMES_ORDERED = [
    "Bajista Fuerte",
    "Bajista",
    "Distribución",
    "Lateral",
    "Acumulación",
    "Alcista",
    "Alcista Fuerte",
]

# Mapa de regímenes por número de estados
N_STATE_REGIMES = {
    3: ["Bajista", "Lateral", "Alcista"],
    4: ["Bajista Fuerte", "Bajista", "Alcista", "Alcista Fuerte"],
    5: ["Bajista Fuerte", "Bajista", "Lateral", "Alcista", "Alcista Fuerte"],
    6: ["Bajista Fuerte", "Bajista", "Distribución", "Acumulación", "Alcista", "Alcista Fuerte"],
    7: ["Bajista Fuerte", "Bajista", "Distribución", "Lateral", "Acumulación", "Alcista", "Alcista Fuerte"],
}

REGIME_COLORS = {
    "Bajista Fuerte":  "#B71C1C",
    "Bajista":         "#D50000",
    "Distribución":    "#FF6D00",
    "Lateral":         "#FFD600",
    "Acumulación":     "#64DD17",
    "Alcista":         "#00C853",
    "Alcista Fuerte":  "#00E676",
    "Desconocido":     "#9E9E9E",
}


def _rsi(close: pd.Series, period=14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    return 100 - (100 / (1 + gain / (loss + 1e-10)))


def _macd_hist(close: pd.Series, fast=12, slow=26, sig=9) -> pd.Series:
    macd   = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    signal = macd.ewm(span=sig, adjust=False).mean()
    return macd - signal


def _cambio_de_volumen(vol: pd.Series) -> pd.Series:
    """Logaritmo del cambio de volumen, acotado.

    Una vela con volumen 0 daba infinito (x/0) o -23 (el 1e-10), y el infinito
    reventaba el entrenamiento: NEAR semanal devolvia un 500. Con +-5 (unas 150
    veces) sigue siendo un extremo, pero no se lleva un estado entero para si.
    """
    previo = vol.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cambio = np.log(vol / previo).clip(-5, 5)
    # 0 despues de 0: no cambio nada. La primera vela no tiene anterior: NaN.
    return cambio.mask((vol == 0) & (previo == 0), 0.0)


def build_features(df: pd.DataFrame, vol_window=20) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["log_return"] = np.log(df["close"] / df["close"].shift(1))
    f["volatility"]  = f["log_return"].rolling(vol_window).std()
    f["rsi"]         = _rsi(df["close"])
    f["macd_hist"]   = _macd_hist(df["close"])
    f["vol_change"]  = _cambio_de_volumen(df["volume"])
    return f.dropna()


def _train_hmm(X, n_states, n_iter=300, tol=1e-5):
    km = KMeans(n_clusters=n_states, random_state=42, n_init=10)
    km.fit(X)
    # "scaling" hace la misma cuenta que "log" (mismo ajuste, mismas vueltas) en
    # la cuarta parte del tiempo. En Render, unas 15 veces mas lento que una PC,
    # es la diferencia entre 3 y 12 segundos por activo.
    try:
        model = _ajustar(X, km.cluster_centers_, n_iter, tol, "scaling")
    except (RuntimeError, ValueError):
        # Con un dato muy extremo "scaling" se queda sin decimales. "log" no.
        model = _ajustar(X, km.cluster_centers_, n_iter, tol, "log")
    # Para clasificar se usa siempre "log": es una sola pasada, y el dia de un
    # derrumbe es justo cuando "scaling" fallaria y mas se mira la app.
    model.implementation = "log"
    _sanitize_hmm(model, n_states)
    return model


def _ajustar(X, centros, n_iter, tol, implementation):
    model = GaussianHMM(
        n_components=len(centros), covariance_type="diag",
        n_iter=n_iter, tol=tol, random_state=42,
        init_params="stc", params="stmc", implementation=implementation,
    )
    # means_, no means_init: ese nombre es de sklearn y hmmlearn lo ignoraba. Al
    # no encontrar means_ corria su propio KMeans, identico a este: el resultado
    # es el mismo, pero se pagaba dos veces.
    model.means_ = centros
    model.fit(X)
    if not np.isfinite(model.means_).all():
        raise ValueError("el ajuste no dio numeros validos")
    return model


def _sanitize_hmm(model, n_states):
    """Un estado que nunca se visita deja su fila de transmat en 0, y hmmlearn
    falla en predict()/score() con 'transmat_ rows must sum to 1'. Reemplazamos
    esa fila por auto-transicion (el estado es inalcanzable igual) y normalizamos
    filas + startprob por si degeneran."""
    tm = np.array(model.transmat_, dtype=float)
    for i in range(n_states):
        s = tm[i].sum()
        if s <= 1e-12:
            tm[i] = 0.0
            tm[i, i] = 1.0
        elif abs(s - 1.0) > 1e-9:
            tm[i] /= s
    model.transmat_ = tm
    sp = np.array(model.startprob_, dtype=float)
    ssum = sp.sum()
    model.startprob_ = (sp / ssum) if ssum > 1e-12 else np.full(n_states, 1.0 / n_states)


def evaluate_states(X, min_s=3, max_s=7):
    rows = []
    for n in range(min_s, max_s + 1):
        try:
            m  = _train_hmm(X, n)
            ll = m.score(X)
            T, d = X.shape
            # Parámetros libres: medias (n*d) + covarianzas DIAGONALES (n*d, no
            # n*d*d: _train_hmm usa covariance_type="diag") + transmat + startprob.
            k = n*d + n*d + n*(n-1) + (n-1)
            # score() de hmmlearn devuelve la log-verosimilitud TOTAL, ya sumada
            # sobre las T muestras. Multiplicarla otra vez por T inflaba ese
            # término ~200 veces y dejaba la penalización por complejidad
            # insignificante, así que el mínimo caía SIEMPRE en el máximo de
            # estados y la selección automática no seleccionaba nada.
            rows.append({"n_states": n, "log_lik": round(ll, 4),
                         "aic": round(-2*ll + 2*k, 2),
                         "bic": round(-2*ll + k*np.log(T), 2)})
        except Exception as e:
            print(f"  [WARN] n={n}: {e}")
    return pd.DataFrame(rows)


def assign_labels(model, feature_names, scaler=None):
    """
    Asigna nombres de régimen a cada estado del HMM con umbrales ABSOLUTOS.

    El etiquetado anterior era relativo (ranking): el estado "menos bajista" del
    período se llamaba siempre "Alcista Fuerte" aunque TODOS los estados tuvieran
    retorno negativo — en un dataset bajista, un simple rebote quedaba etiquetado
    como alcista. Ahora el retorno medio de cada estado se des-estandariza y se
    compara contra la dispersión global del retorno del activo (auto-escalado por
    temporalidad): un estado con retorno medio negativo nunca se llama "Alcista".
    """
    ri = feature_names.index("log_return")
    means_z = model.means_[:, ri]                       # medias por estado (espacio z-score)

    if scaler is not None:
        mu, sd = float(scaler.mean_[ri]), float(scaler.scale_[ri])
        rets = mu + means_z * sd                        # retorno medio real por barra
        t    = rets / (sd + 1e-12)                      # en unidades de sigma global
    else:
        t = means_z                                     # fallback: z-score (sin sesgo global)

    labels = {}
    for i in range(model.n_components):
        x = float(t[i])
        if   x >  0.90: name = "Alcista Fuerte"
        elif x >  0.45: name = "Alcista"
        elif x >  0.15: name = "Acumulación"
        elif x > -0.15: name = "Lateral"
        elif x > -0.45: name = "Distribución"
        elif x > -0.90: name = "Bajista"
        else:           name = "Bajista Fuerte"
        labels[int(i)] = name

    print(f"    Regimenes: {labels}")
    return labels


class RegimeHMM:
    def __init__(self, n_states=7, n_iter=300, tol=1e-5):
        self.n_states = n_states
        self.n_iter   = n_iter
        self.tol      = tol
        self.model: Optional[GaussianHMM] = None
        self.scaler   = StandardScaler()
        self.labels: dict = {}
        self.feature_names: list = []
        self.aic_bic_table = None

    def fit(self, df, auto_select=False, min_s=3, max_s=7):
        feat = build_features(df)
        if len(feat) < 50:
            raise ValueError("Datos insuficientes (mínimo 50 filas).")
        self.feature_names = list(feat.columns)
        X = self.scaler.fit_transform(feat.values)
        if auto_select:
            self.aic_bic_table = evaluate_states(X, min_s, max_s)
            self.n_states = int(self.aic_bic_table.loc[self.aic_bic_table["bic"].idxmin(), "n_states"])
            print(f"    Auto: {self.n_states} estados")
        self.model  = _train_hmm(X, self.n_states, self.n_iter, self.tol)
        self.labels = assign_labels(self.model, self.feature_names, self.scaler)
        return self

    def predict(self, df):
        feat = build_features(df)
        X    = self.scaler.transform(feat.values)
        states     = self.model.predict(X)
        posteriors = self.model.predict_proba(X)
        out = feat.copy()
        out["state"]      = states
        out["regime"]     = [self.labels.get(s, "Desconocido") for s in states]
        out["confidence"] = posteriors.max(axis=1)
        for i in range(self.model.n_components):
            out[f"prob_{i}"] = posteriors[:, i]
        out["close"] = df["close"].reindex(out.index)
        return out

    def current_regime(self, df):
        pred  = self.predict(df)
        last  = pred.iloc[-1]
        state = int(last["state"])
        regime = self.labels.get(state, "Desconocido")
        # Velas seguidas con el mismo REGIMEN, no con el mismo estado: varios
        # estados comparten nombre, y contando estados la app decia "1 vela
        # estable" de un regimen que llevaba diez.
        arr   = pred["regime"].values
        stab  = 1
        for r in reversed(arr[:-1]):
            if r == regime: stab += 1
            else: break
        # Suma las probabilidades de los estados que comparten etiqueta (con
        # umbrales absolutos varios estados pueden llamarse igual). El dict por
        # comprension anterior pisaba las claves repetidas -> posteriors y
        # confianza incoherentes. La confianza pasa a ser la prob total del
        # regimen ganador (no la de un solo sub-estado).
        post: dict = {}
        for i in range(self.model.n_components):
            lbl = self.labels.get(i, f"S{i}")
            post[lbl] = post.get(lbl, 0.0) + float(last[f"prob_{i}"])
        return {
            "regime":     regime,
            "state":      state,
            "confidence": float(post.get(regime, last["confidence"])),
            "stability":  stab,
            "posteriors": post,
        }

    def transition_df(self):
        idx = [self.labels.get(i, f"S{i}") for i in range(self.n_states)]
        return pd.DataFrame(self.model.transmat_, index=idx, columns=idx)

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler,
                     "labels": self.labels, "feature_names": self.feature_names,
                     "n_states": self.n_states}, path)

    def load(self, path):
        d = joblib.load(path)
        self.model = d["model"]; self.scaler = d["scaler"]
        self.labels = d["labels"]; self.feature_names = d["feature_names"]
        self.n_states = d["n_states"]
        return self


class MultiTimeframeHMM:
    def __init__(self, timeframes=None, n_states=7, auto_select=False):
        self.timeframes  = timeframes or list(TIMEFRAME_WEIGHTS.keys())
        self.n_states    = n_states
        self.auto_select = auto_select
        self.models: dict = {}

    def fit(self, data):
        for tf in self.timeframes:
            df = data.get(tf)
            if df is None or len(df) < 100:
                print(f"  [SKIP] {tf}: datos insuficientes"); continue
            print(f"\n  [TRAIN] {tf} — {len(df)} velas")
            m = RegimeHMM(n_states=self.n_states)
            m.fit(df, auto_select=self.auto_select)
            self.models[tf] = m
        return self

    def composite_regime(self, data):
        # Construir dict de votos dinámicamente para soportar cualquier nº de regímenes
        vote = {r: 0.0 for r in ALL_REGIMES_ORDERED}
        vote["Desconocido"] = 0.0
        total_w   = 0.0
        breakdown = {}

        for tf, model in self.models.items():
            df = data.get(tf)
            if df is None or len(df) < 50:
                continue
            info = model.current_regime(df)
            w    = TIMEFRAME_WEIGHTS.get(tf, 1)
            for regime, prob in info["posteriors"].items():
                if regime not in vote:
                    vote[regime] = 0.0
                vote[regime] += prob * w * info["confidence"]
            total_w += w
            breakdown[tf] = info

        if total_w > 0:
            for k in vote:
                vote[k] /= total_w

        # Filtrar solo regímenes con votos > 0 para composite
        active_vote = {k: v for k, v in vote.items() if v > 0}
        if active_vote:
            composite = max(active_vote, key=active_vote.get)
        else:
            composite = "Desconocido"

        return {
            "composite_regime":     composite,
            "composite_scores":     vote,
            "composite_confidence": vote.get(composite, 0),
            "breakdown":            breakdown,
        }

    def save_all(self, directory="models"):
        os.makedirs(directory, exist_ok=True)
        for tf, m in self.models.items():
            m.save(os.path.join(directory, f"hmm_{tf}.pkl"))
        print(f"  [SAVE] Modelos en '{directory}/'")

    def load_all(self, directory="models"):
        for tf in self.timeframes:
            path = os.path.join(directory, f"hmm_{tf}.pkl")
            if os.path.exists(path):
                m = RegimeHMM(); m.load(path)
                self.models[tf] = m
                print(f"  [LOAD] {tf}")
