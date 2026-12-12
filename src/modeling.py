"""
modeling.py  (Model kurulumu ve değerlendirme protokolü)
========================================================
Problem : Kümeleme - perakende SEPET (işlem) segmentasyonu
Model   : Gaussian Mixture Model (GMM), parametreler config.GMM_PARAMS

Değerlendirme protokolü (iki deney için ORTAK, Duyuru 6.3):
  * Aynı gözlemler   : sepet tutarı bilinen 11.971 işlem
  * Aynı bölme       : %80 eğitim / %20 test (random_state=42, kategoriye göre tabakalı)
  * Ön işleme ve GMM yalnızca EĞİTİM verisinde öğrenilir, TEST verisine predict() ile uygulanır
  * Aynı ölçütler    : aşağıda

Ölçütler
--------
(a) Kendi uzayında (modelin gördüğü özellik uzayı):
    Silhouette, Davies-Bouldin, Calinski-Harabasz, WCSS, ortalama log-olabilirlik, BIC
    !! Bu ölçütler deneyler arasında DOĞRUDAN karşılaştırılamaz, çünkü iki deneyin
       özellik uzayları (boyut, ölçek) farklıdır.
(b) ORTAK REFERANS UZAYINDA (karşılaştırılabilir):
    Referans uzay = sepet davranışını tanımlayan 3 ölçü: birim fiyat, adet, sepet tutarı
    (eğitim verisiyle z-ölçeklenmiş). Her iki deneyin TEST kümeleri bu aynı uzayda
    Silhouette / DB / CH / WCSS ile değerlendirilir.
(c) Segment anlamlılığı:
    η² (eta-kare)   : sepet tutarı varyansının segmentlerce açıklanan oranı
    Bağlam NMI      : segmentlerin müşteri, ödeme, lokasyon, indirim, çeyrek ve
                      'fiyat eksik mi' bilgisiyle normalize karşılıklı bilgisi.
                      Yüksek değer = segmentler sepet davranışını değil alakasız/bozuk bir
                      özelliği yakalıyor demektir.
(d) Stabilite: farklı bootstrap eğitim örneklemleriyle kurulan modellerin test
    etiketleri arasındaki ortalama Adjusted Rand Index (ARI).
"""
import itertools
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from . import config as C
from .data_loader import load_typed
from .preprocessing import (AmountPriceRepairer, Binner, CatalogImputer, DecimalScaler,
                            DiscountImputer, FeatureGenerator, GroupMedianImputer,
                            MADScaler, MinimalEncoder, ModelBasedImputer,
                            SimpleColumnImputer)

warnings.filterwarnings("ignore", category=FutureWarning)


# --------------------------------------------------------------------------
# Veri ve bölme
# --------------------------------------------------------------------------
def load_model_data():
    """Sepet tutarı (total_spent) ve adedi bilinen işlemler.
    Deney I için de zorunlu minimum düzenleme: tutarı bilinmeyen 604 sepet
    segmentlenemez ve referans uzayda değerlendirilemez."""
    df = load_typed()
    df = df[df.quantity.notna() & df[C.AMOUNT].notna()].reset_index(drop=True)
    return df


def get_split(df=None):
    df = load_model_data() if df is None else df
    train, test = train_test_split(df, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE,
                                   stratify=df["category"])
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({C.ID_COL: pd.concat([train[C.ID_COL], test[C.ID_COL]]),
                  "split": ["train"] * len(train) + ["test"] * len(test)}) \
        .to_csv(C.DATA_PROCESSED / "train_test_split_ids.csv", index=False)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def inner_split(train):
    """Ek deneylerde seçim yapmak için eğitim verisinden doğrulama ayrılır;
    TEST verisi hiçbir seçimde kullanılmaz."""
    fit, valid = train_test_split(train, test_size=C.VALID_SIZE, random_state=C.RANDOM_STATE,
                                  stratify=train["category"])
    return fit.reset_index(drop=True), valid.reset_index(drop=True)


class ReferenceSpace:
    """Karşılaştırma için ortak uzay: [birim fiyat, adet, sepet tutarı] z-skor.
    Birim fiyat eksikse tutar/adet ile hesaplanır (yalnızca değerlendirme içindir,
    modelin girdisi değildir). Ölçek eğitim verisinden öğrenilir."""

    cols = ["unit_price", "quantity", "amount"]

    @staticmethod
    def _raw(df):
        return np.c_[df[C.AMOUNT] / df["quantity"], df["quantity"], df[C.AMOUNT]].astype(float)

    def fit(self, train):
        self.scaler_ = StandardScaler().fit(self._raw(train))
        return self

    def transform(self, df):
        return self.scaler_.transform(self._raw(df))


# --------------------------------------------------------------------------
# Pipeline kurucuları
# --------------------------------------------------------------------------
def make_gmm(**override):
    return GaussianMixture(**{**C.GMM_PARAMS, **override})


def build_exp1(**gmm_override):
    """DENEY I: yalnızca zorunlu minimum dönüşüm + GMM."""
    return Pipeline([("minimal_encoding", MinimalEncoder()),
                     ("gmm", make_gmm(**gmm_override))])


SCALERS = {
    "none": lambda: "passthrough",
    "minmax": MinMaxScaler,
    "zscore": StandardScaler,
    "decimal": DecimalScaler,
    "mad": MADScaler,
}

IMPUTERS = {
    "repair": lambda: AmountPriceRepairer(),                 # deterministik: price = total / qty
    "mean": lambda: SimpleColumnImputer(("price",), "mean"),
    "median": lambda: SimpleColumnImputer(("price",), "median"),
    "mode": lambda: SimpleColumnImputer(("price",), "mode"),
    "constant": lambda: SimpleColumnImputer(("price",), "constant", fill_value=0.0),
    "group_median": lambda: GroupMedianImputer("price", "category"),
    "knn": lambda: ModelBasedImputer("knn"),
    "iterative": lambda: ModelBasedImputer("iterative"),
}

# Deney II'nin varsayılan yapılandırması (ek deneylerde seçilmiştir, bkz. experiments.py)
EXP2_CONFIG = {
    "imputer": "repair",
    "numeric": ["price", "quantity", C.AMOUNT],
    "categorical": [],
    "scaler": "zscore",
    "pca": None,            # None | float (açıklanan varyans) | int (bileşen sayısı)
    "binning": None,        # None | dict(Binner parametreleri)
}


def build_exp2(config=None, **gmm_override):
    """DENEY II: temizleme → bütünleştirme → özellik üretme → seçim → ölçekleme
    → (isteğe bağlı) PCA → GMM. Her adım eğitim verisinde fit edilir."""
    cfg = {**EXP2_CONFIG, **(config or {})}
    steps = [
        ("impute_price", IMPUTERS[cfg["imputer"]]()),
        ("catalog", CatalogImputer()),
        ("discount", DiscountImputer("unknown")),
        ("features", FeatureGenerator()),
    ]
    if cfg["binning"]:
        steps.append(("binning", Binner(**cfg["binning"])))
    transformers = []
    if cfg["numeric"]:
        transformers.append(("num", SCALERS[cfg["scaler"]](), list(cfg["numeric"])))
    if cfg["categorical"]:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                             list(cfg["categorical"])))
    steps.append(("select_encode_scale", ColumnTransformer(transformers, remainder="drop")))
    if cfg["pca"]:
        steps.append(("pca", PCA(n_components=cfg["pca"], random_state=C.RANDOM_STATE)))
    steps.append(("gmm", make_gmm(**gmm_override)))
    return Pipeline(steps)


# --------------------------------------------------------------------------
# Değerlendirme
# --------------------------------------------------------------------------
def _safe(fn, X, labels):
    if len(np.unique(labels)) < 2:
        return np.nan
    return fn(X, labels)


def _sil(X, labels):
    n = min(C.SIL_SAMPLE, len(X))
    return _safe(lambda a, b: silhouette_score(a, b, sample_size=n, random_state=C.RANDOM_STATE),
                 X, labels)


def wcss(X, labels):
    """Within-Cluster Sum of Squares = Σ_k Σ_{x∈k} ||x - μ_k||²"""
    return float(sum(((X[labels == k] - X[labels == k].mean(axis=0)) ** 2).sum()
                     for k in np.unique(labels)))


def eta_squared(values, labels):
    """η² = SS_arası / SS_toplam : segmentlerin açıkladığı varyans oranı"""
    v = np.asarray(values, float)
    grand = v.mean()
    ss_between = sum(len(v[labels == k]) * (v[labels == k].mean() - grand) ** 2
                     for k in np.unique(labels))
    return float(ss_between / ((v - grand) ** 2).sum())


def context_nmi(df, labels):
    ctx = {
        "customer_id": df["customer_id"].astype(str),
        "payment_method": df["payment_method"].astype(str),
        "location": df["location"].astype(str),
        "discount": df["discount"].astype(str),
        "quarter": df["date"].dt.to_period("Q").astype(str),
        "price_missing": df["price"].isna().astype(str),
    }
    return {f"NMI[{k}]": normalized_mutual_info_score(v, labels) for k, v in ctx.items()}


def evaluate(pipe, train, test, ref, name=""):
    t0 = time.perf_counter()
    pipe.fit(train)
    t_fit = time.perf_counter() - t0
    pre = pipe[:-1]
    gmm = pipe[-1]
    X_tr = np.asarray(pre.transform(train), float)
    t0 = time.perf_counter()
    X_te = np.asarray(pre.transform(test), float)
    labels = gmm.predict(X_te)
    t_pred = time.perf_counter() - t0
    R_te = ref.transform(test)
    sizes = np.bincount(labels, minlength=gmm.n_components)
    res = {
        "deney": name,
        "özellik sayısı": X_te.shape[1],
        "Silhouette (kendi uzayı)": _sil(X_te, labels),
        "Davies-Bouldin (kendi uzayı)": _safe(davies_bouldin_score, X_te, labels),
        "Calinski-Harabasz (kendi uzayı)": _safe(calinski_harabasz_score, X_te, labels),
        "WCSS (kendi uzayı)": wcss(X_te, labels),
        "Ort. log-olabilirlik (test)": gmm.score(X_te),
        "BIC (eğitim)": gmm.bic(X_tr),
        "Silhouette (referans)": _sil(R_te, labels),
        "Davies-Bouldin (referans)": _safe(davies_bouldin_score, R_te, labels),
        "Calinski-Harabasz (referans)": _safe(calinski_harabasz_score, R_te, labels),
        "WCSS (referans)": wcss(R_te, labels),
        "η² sepet tutarı": eta_squared(test[C.AMOUNT], labels),
        "dolu segment sayısı": int((sizes > 0).sum()),
        "en küçük segment payı": float(sizes.min() / sizes.sum()),
        "EM iterasyonu": int(gmm.n_iter_),
        "yakınsadı mı": bool(gmm.converged_),
        "eğitim süresi (sn)": t_fit,
        "tahmin süresi (sn)": t_pred,
    }
    nmi = context_nmi(test, labels)
    res.update(nmi)
    res["maks. bağlam NMI"] = max(nmi.values())
    return res, labels, X_te


def stability(builder, train, test, n_boot=5):
    """Bootstrap stabilitesi: B farklı yeniden örneklenmiş eğitim setiyle kurulan
    modellerin test etiketleri arasındaki ortalama ikili ARI."""
    rng = np.random.default_rng(C.RANDOM_STATE)
    all_labels = []
    for b in range(n_boot):
        idx = rng.choice(len(train), len(train), replace=True)
        p = builder(random_state=C.RANDOM_STATE + b)
        p.fit(train.iloc[idx].reset_index(drop=True))
        all_labels.append(p.predict(test))
    aris = [adjusted_rand_score(a, b) for a, b in itertools.combinations(all_labels, 2)]
    return float(np.mean(aris)), float(np.std(aris))


# --------------------------------------------------------------------------
# Segment profili (iş yorumu)
# --------------------------------------------------------------------------
def name_segment(price, qty, p_med, q_med):
    p = "Pahalı ürün" if price >= p_med else "Ucuz ürün"
    q = "çok adet" if qty >= q_med else "az adet"
    return f"{p} – {q}"


def segment_profile(df, labels):
    d = df.assign(segment=labels, unit_price=df[C.AMOUNT] / df["quantity"])
    g = d.groupby("segment")
    prof = pd.DataFrame({
        "sepet sayısı": g.size(),
        "pay %": g.size() / len(d) * 100,
        "ort. birim fiyat": g["unit_price"].mean(),
        "ort. adet": g["quantity"].mean(),
        "ort. sepet tutarı": g[C.AMOUNT].mean(),
        "medyan sepet tutarı": g[C.AMOUNT].median(),
        "ciro payı %": g[C.AMOUNT].sum() / d[C.AMOUNT].sum() * 100,
        "online %": g["location"].apply(lambda s: (s == "Online").mean() * 100),
        "en sık kategori": g["category"].agg(lambda s: s.mode().iloc[0]),
    })
    p_med, q_med = d["unit_price"].median(), d["quantity"].median()
    prof["segment adı"] = [name_segment(r["ort. birim fiyat"], r["ort. adet"], p_med, q_med)
                           for _, r in prof.iterrows()]
    prof = prof.sort_values("ort. sepet tutarı")
    # aynı ada sahip segmentler varsa tutar sırasına göre numaralandır
    dup = prof["segment adı"].duplicated(keep=False)
    prof.loc[dup, "segment adı"] = prof.loc[dup, "segment adı"] + " #" + \
        (prof[dup].groupby("segment adı").cumcount() + 1).astype(str)
    return prof
