"""
preprocessing.py  (Ön işleme kütüphanesi)
=========================================
Deneylerde kullanılan TÜM ön işleme adımları scikit-learn uyumlu
"transformer" sınıfları olarak yazılmıştır. Böylece:

  * fit()      -> yalnızca EĞİTİM verisinden öğrenir (medyan, katalog, ölçek ...)
  * transform()-> öğrenileni eğitim ve TEST verisine uygular

ve Pipeline içinde kullanıldıklarında veri sızıntısı (data leakage) yapısal
olarak engellenir (Duyuru Madde 6.3).

Sınıflar
--------
MinimalEncoder        : Deney I - modelin çalışması için zorunlu minimum dönüşüm
CatalogImputer        : (category, price) <-> item ilişkisi ile deterministik doldurma
GroupMedianImputer    : gruba göre medyan ile doldurma (ör. kategoriye göre fiyat)
SimpleColumnImputer   : ortalama / medyan / mod / sabit ile doldurma
ModelBasedImputer     : KNN veya Iterative (regresyon) tabanlı tahminle doldurma
FeatureGenerator      : tarih parçaları, item_no, log dönüşümleri, departman
DecimalScaler         : x' = x / 10^j
MADScaler             : x' = (x - ortalama) / ortalama mutlak sapma
Binner                : eşit genişlik / eşit frekans / k-means ayrıklaştırma (+ bin ortalaması)
ColumnDropper         : gereksiz / fazlalık özellik çıkarımı

AmountPriceRepairer   : price = total_spent / quantity (deterministik onarım)
ColumnSelector        : seçilen özellik alt kümesini tutar
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer

from . import config as C


# ==========================================================================
# DENEY I - minimum dönüşüm
# ==========================================================================
class MinimalEncoder(BaseEstimator, TransformerMixin):
    """GMM yalnızca sayısal ve eksiksiz girdi kabul eder. Bu yüzden Deney I'de
    yalnızca şu ZORUNLU işlemler yapılır:
      * metin kolonlar  -> tam sayı kodu (label encoding, eğitimde görülmeyen = -1)
      * tarih           -> 2022-01-01'den itibaren gün sayısı
      * discount        -> 1/0
      * eksik değerler  -> -1 sabiti
    Ölçekleme, özellik seçimi, akıllı doldurma YAPILMAZ."""

    def __init__(self, drop=(C.ID_COL,)):
        self.drop = drop

    def fit(self, X, y=None):
        X = X.drop(columns=list(self.drop), errors="ignore")
        self.codes_ = {c: {v: i for i, v in enumerate(sorted(X[c].dropna().unique()))}
                       for c in X.columns if X[c].dtype == object}
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = X.drop(columns=list(self.drop), errors="ignore").copy()
        for c, mapping in self.codes_.items():
            X[c] = X[c].map(mapping).astype(float)
        X[C.DATE_COL] = (pd.to_datetime(X[C.DATE_COL]) - pd.Timestamp("2022-01-01")).dt.days
        X["discount"] = X["discount"].astype("float")
        return X[self.columns_].astype(float).fillna(-1.0)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_)


# ==========================================================================
# EKSİK DEĞER DOLDURMA
# ==========================================================================
class AmountPriceRepairer(BaseEstimator, TransformerMixin):
    """price eksik ama total_spent ve quantity mevcutsa: price = total_spent / quantity.

    Bu bir TAHMİN değil, kesin bir onarımdır (total = price × quantity ilişkisi tüm
    kayıtlarda doğrulanmıştır). Veriden hiçbir şey öğrenmez (stateless); her satır
    yalnızca kendi değerleriyle onarılır. Kümeleme gözetimsiz olduğu için total_spent
    hedef değil sıradan bir özelliktir → veri sızıntısı oluşmaz."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        m = X.price.isna() & X.quantity.notna() & X[C.AMOUNT].notna() & (X.quantity > 0)
        X.loc[m, "price"] = X.loc[m, C.AMOUNT] / X.loc[m, "quantity"]
        return X


class CatalogImputer(BaseEstimator, TransformerMixin):
    """Ürün kataloğu eğitim verisinden öğrenilir:
       item -> price  ve  (category, price) -> item   (her ikisi de birebir)
    Eksik item, kategori + fiyattan; eksik price, item'dan doldurulur."""

    def fit(self, X, y=None):
        d = X.dropna(subset=["item", "price"])
        self.item_to_price_ = d.groupby("item")["price"].first().to_dict()
        self.key_to_item_ = d.groupby(["category", "price"])["item"].first().to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        m = X.price.isna() & X.item.notna()
        X.loc[m, "price"] = X.loc[m, "item"].map(self.item_to_price_)
        m = X.item.isna() & X.price.notna()
        X.loc[m, "item"] = [self.key_to_item_.get(k) for k in zip(X.loc[m, "category"], X.loc[m, "price"])]
        return X


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """col eksikse, eğitimde öğrenilen 'by' grubunun medyanı ile doldurur."""

    def __init__(self, col="price", by="category"):
        self.col, self.by = col, by

    def fit(self, X, y=None):
        self.medians_ = X.groupby(self.by)[self.col].median().to_dict()
        self.global_ = X[self.col].median()
        return self

    def transform(self, X):
        X = X.copy()
        m = X[self.col].isna()
        X.loc[m, self.col] = X.loc[m, self.by].map(self.medians_).fillna(self.global_)
        return X


class SimpleColumnImputer(BaseEstimator, TransformerMixin):
    """strategy: 'mean' | 'median' | 'mode' | 'constant'"""

    def __init__(self, cols=("price",), strategy="median", fill_value=0.0):
        self.cols, self.strategy, self.fill_value = cols, strategy, fill_value

    def fit(self, X, y=None):
        self.values_ = {}
        for c in self.cols:
            if self.strategy == "mean":
                self.values_[c] = X[c].mean()
            elif self.strategy == "median":
                self.values_[c] = X[c].median()
            elif self.strategy == "mode":
                self.values_[c] = X[c].mode().iloc[0]
            else:
                self.values_[c] = self.fill_value
        return self

    def transform(self, X):
        X = X.copy()
        for c, v in self.values_.items():
            X[c] = X[c].fillna(v)
        return X


class ModelBasedImputer(BaseEstimator, TransformerMixin):
    """Tahmin tabanlı doldurma. 'knn' -> KNNImputer, 'iterative' -> IterativeImputer
    (her eksik özelliği diğerlerinden regresyonla tahmin eder, döngüsel)."""

    def __init__(self, method="knn", target_cols=("price",)):
        self.method, self.target_cols = method, target_cols

    def _matrix(self, X):
        M = pd.get_dummies(X[["category", "location", "payment_method"]], dtype=float)
        M["quantity"] = X["quantity"].values
        M["date_ordinal"] = (pd.to_datetime(X[C.DATE_COL]) - pd.Timestamp("2022-01-01")).dt.days.values
        for c in self.target_cols:
            M[c] = X[c].values
        return M

    def fit(self, X, y=None):
        M = self._matrix(X)
        self.columns_ = M.columns
        self.mu_, self.sd_ = M.mean(), M.std().replace(0, 1)
        self.imp_ = (KNNImputer(n_neighbors=10) if self.method == "knn"
                     else IterativeImputer(random_state=C.RANDOM_STATE, max_iter=10))
        self.imp_.fit((M - self.mu_) / self.sd_)
        return self

    def transform(self, X):
        X = X.copy()
        M = self._matrix(X).reindex(columns=self.columns_, fill_value=0.0)
        filled = pd.DataFrame(self.imp_.transform((M - self.mu_) / self.sd_),
                              columns=self.columns_, index=X.index) * self.sd_ + self.mu_
        for c in self.target_cols:
            X[c] = X[c].fillna(filled[c])
        return X


class DiscountImputer(BaseEstimator, TransformerMixin):
    """discount eksikliği %33. 'unknown' -> ayrı kategori, 'mode' -> en sık değer."""

    def __init__(self, strategy="unknown"):
        self.strategy = strategy

    def fit(self, X, y=None):
        self.mode_ = X["discount"].dropna().astype(str).mode().iloc[0]
        return self

    def transform(self, X):
        X = X.copy()
        s = X["discount"].astype("object").map({True: "True", False: "False"})
        X["discount"] = s.fillna("Unknown" if self.strategy == "unknown" else self.mode_)
        return X


# ==========================================================================
# ÖZELLİK ÜRETME / ÇIKARMA
# ==========================================================================
class FeatureGenerator(BaseEstimator, TransformerMixin):
    """Durumsuz (stateless) özellik üretimi:
      * tarih  -> year, month, quarter, dayofweek, is_weekend (concept hierarchy: gün→ay→çeyrek→yıl)
      * item   -> item_no (kod içindeki fiyat kademesi; Feature Extraction)
      * category -> department (concept hierarchy: kategori→departman)
      * log_price, log_quantity, log_total (çarpımsal ilişkiyi toplamsala çevirir:
        log(total) = log(price) + log(quantity); sağa çarpık dağılımları
        GMM'in Gauss varsayımına yaklaştırır)"""

    def __init__(self, date_parts=True, logs=True, item_no=True, department=True):
        self.date_parts, self.logs, self.item_no, self.department = date_parts, logs, item_no, department

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        dt = pd.to_datetime(X[C.DATE_COL])
        if self.date_parts:
            X["year"] = dt.dt.year
            X["month"] = dt.dt.month
            X["quarter"] = dt.dt.quarter
            X["dayofweek"] = dt.dt.dayofweek
            X["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
        if self.item_no:
            X["item_no"] = X["item"].str.extract(r"Item_(\d+)_")[0].astype(float)
            X["item_no"] = X["item_no"].fillna((X["price"] - 5) / 1.5 + 1)
        if self.department:
            X["department"] = X["category"].map(C.CATEGORY_TO_DEPARTMENT)
        if self.logs:
            X["log_price"] = np.log(X["price"])
            X["log_quantity"] = np.log(X["quantity"])
            X["log_total"] = np.log(X[C.AMOUNT])
        X["date_ordinal"] = (dt - pd.Timestamp("2022-01-01")).dt.days
        return X


class ColumnSelector(BaseEstimator, TransformerMixin):
    def __init__(self, cols=()):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.cols)]


class ColumnDropper(BaseEstimator, TransformerMixin):
    def __init__(self, cols=()):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.cols if c in X.columns])


# ==========================================================================
# NORMALİZASYON (elle yazılmış iki ölçekleyici; MinMax ve Z-Score sklearn'den)
# ==========================================================================
class DecimalScaler(BaseEstimator, TransformerMixin):
    """Decimal scaling: x' = x / 10^j,  j = max|x| < 1 olacak en küçük tam sayı."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        mx = np.abs(X).max(axis=0)
        self.j_ = np.where(mx > 0, np.floor(np.log10(np.where(mx > 0, mx, 1))) + 1, 0)
        return self

    def transform(self, X):
        return np.asarray(X, float) / (10.0 ** self.j_)

    def get_feature_names_out(self, input_features=None):
        return input_features


class MADScaler(BaseEstimator, TransformerMixin):
    """Ortalama mutlak sapma tabanlı standardizasyon:
    z = (x - x̄) / s_f,   s_f = (1/n) Σ |x_i - x̄|
    Standart sapmaya göre aykırı değerlere daha dayanıklıdır (kareleme yok)."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        mad = np.abs(X - self.mean_).mean(axis=0)
        self.mad_ = np.where(mad == 0, 1, mad)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.mad_

    def get_feature_names_out(self, input_features=None):
        return input_features


# ==========================================================================
# AYRIKLAŞTIRMA (DISCRETIZATION) ve BIN İLE DÜZLEŞTİRME
# ==========================================================================
class Binner(BaseEstimator, TransformerMixin):
    """Sayısal kolonları bin'lere ayırır ve her değeri bin temsilcisi ile değiştirir.

    strategy : 'uniform' (eşit genişlik) | 'quantile' (eşit frekans) | 'kmeans' (kümeleme tabanlı)
    smoothing: 'mean' (bin ortalaması) | 'median' (bin medyanı) | 'boundary' (en yakın sınır)
    Bin sınırları ve temsilcileri yalnızca eğitim verisinden öğrenilir."""

    def __init__(self, cols=("price", "quantity"), n_bins=5, strategy="uniform", smoothing="mean"):
        self.cols, self.n_bins, self.strategy, self.smoothing = cols, n_bins, strategy, smoothing

    def fit(self, X, y=None):
        from sklearn.preprocessing import KBinsDiscretizer
        self.edges_, self.reps_ = {}, {}
        for c in self.cols:
            x = X[c].dropna().values.reshape(-1, 1)
            kb = KBinsDiscretizer(n_bins=self.n_bins, encode="ordinal", strategy=self.strategy,
                                  subsample=None).fit(x)
            edges = kb.bin_edges_[0]
            b = np.clip(np.searchsorted(edges, x.ravel(), side="right") - 1, 0, len(edges) - 2)
            s = pd.Series(x.ravel()).groupby(b)
            self.edges_[c] = edges
            self.reps_[c] = (s.mean() if self.smoothing == "mean" else s.median()).to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            edges = self.edges_[c]
            x = X[c].values.astype(float)
            b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
            if self.smoothing == "boundary":
                lo, hi = edges[b], edges[b + 1]
                X[c] = np.where(np.abs(x - lo) <= np.abs(hi - x), lo, hi)
            else:
                X[c] = [self.reps_[c].get(bi, np.nan) for bi in b]
        return X


def smooth_by_bins(x, n_bins=10, strategy="quantile"):
    """Ders kitabındaki klasik örnek: veriyi sırala, bin'lere böl ve
    bin ortalaması / medyanı / sınırları ile düzleştir. Bilgi kaybı = SSE."""
    x = np.sort(np.asarray(x, float))
    if strategy == "quantile":
        bins = np.array_split(np.arange(len(x)), n_bins)
        labels = np.concatenate([[i] * len(b) for i, b in enumerate(bins)])
    else:
        edges = np.linspace(x.min(), x.max(), n_bins + 1)
        labels = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_bins - 1)
    s = pd.Series(x)
    g = s.groupby(labels)
    by_mean = g.transform("mean").values
    by_median = g.transform("median").values
    lo, hi = g.transform("min").values, g.transform("max").values
    by_boundary = np.where(np.abs(x - lo) <= np.abs(hi - x), lo, hi)
    return pd.DataFrame({"orijinal": x, "bin": labels, "bin_ortalaması": by_mean,
                         "bin_medyanı": by_median, "bin_sınırı": by_boundary})
