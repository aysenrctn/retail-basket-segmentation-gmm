"""
transformation.py  (Modül 7 - Duyuru 5.6 Normalizasyon/Dönüştürme + 5.7 Ayrıklaştırma)
=====================================================================================
Normalizasyon : Min-Max, Z-Score, Decimal Scaling, MAD tabanlı standardizasyon
                (formüller elle hesaplanır ve sklearn / preprocessing sınıflarıyla doğrulanır)
Encoding      : One-hot, ordinal (sıralı), frekans kodlama
Özellik üretme: tarih parçaları, item_no çıkarımı, log dönüşümleri, müşteri özetleri (aggregation)
Ayrıklaştırma : Equal-width, Equal-frequency, Histogram tabanlı (Freedman-Diaconis),
                Kümeleme tabanlı (k-means), Karar ağacı tabanlı, ChiMerge,
                Kavram hiyerarşisi (concept hierarchy)
Düzleştirme   : bin ortalaması / medyanı / sınırları (cleaning.py'de örneklenmiştir)

Tüm dönüşümler TEMİZ veri seti üzerinde gösterilir.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from . import config as C
from .cleaning import build_clean_dataset
from .preprocessing import DecimalScaler, MADScaler
from .utils import Report, banner, save_table, savefig, set_style

SECTION = "07_transformation"
NUM = ["price", "quantity", C.AMOUNT]


# --------------------------------------------------------------------------
# Normalizasyon (formüller)
# --------------------------------------------------------------------------
def minmax(x, new_min=0.0, new_max=1.0):
    """v' = (v - min) / (max - min) * (new_max - new_min) + new_min"""
    return (x - x.min()) / (x.max() - x.min()) * (new_max - new_min) + new_min


def zscore(x):
    """v' = (v - μ) / σ"""
    return (x - x.mean()) / x.std(ddof=0)


def decimal_scaling(x):
    """v' = v / 10^j ; j, max|v'| < 1 olacak en küçük tam sayı"""
    j = int(np.floor(np.log10(np.abs(x).max()))) + 1
    return x / 10 ** j, j


def mad_standardize(x):
    """v' = (v - μ) / s ; s = (1/n) Σ|v - μ|  (ortalama mutlak sapma)"""
    return (x - x.mean()) / np.abs(x - x.mean()).mean()


# --------------------------------------------------------------------------
# Ayrıklaştırma yöntemleri
# --------------------------------------------------------------------------
def equal_width_edges(x, k):
    return np.linspace(x.min(), x.max(), k + 1)


def equal_freq_edges(x, k):
    return np.unique(np.quantile(x, np.linspace(0, 1, k + 1)))


def freedman_diaconis_edges(x):
    """Histogram tabanlı: bin genişliği h = 2·IQR·n^(-1/3)"""
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    h = 2 * iqr * len(x) ** (-1 / 3)
    return np.arange(x.min(), x.max() + h, h)


def kmeans_edges(x, k):
    km = KMeans(k, n_init=10, random_state=C.RANDOM_STATE).fit(x.reshape(-1, 1))
    c = np.sort(km.cluster_centers_.ravel())
    return np.r_[x.min(), (c[:-1] + c[1:]) / 2, x.max()]


def tree_edges(x, y, k):
    """Karar ağacı tabanlı (gözetimli) ayrıklaştırma: x'i y'yi en iyi açıklayan
    k aralığa bölen eşik değerleri (varyans azaltımı ölçütü)."""
    t = DecisionTreeRegressor(max_leaf_nodes=k, random_state=C.RANDOM_STATE).fit(x.reshape(-1, 1), y)
    thr = np.sort(t.tree_.threshold[t.tree_.feature == 0])
    return np.r_[x.min(), thr, x.max()]


def chimerge(x, labels, max_intervals=6, alpha=0.05):
    """ChiMerge (Kerber, 1992): her farklı değer bir aralıkla başlar; komşu iki aralığın
    sınıf dağılımları için χ² hesaplanır; en küçük χ²'li çift, χ² eşik değerin altında
    kaldığı ve aralık sayısı max_intervals'tan fazla olduğu sürece birleştirilir."""
    classes = np.unique(labels)
    df = pd.crosstab(x, labels).reindex(columns=classes, fill_value=0)
    bounds = list(df.index)
    counts = [df.loc[b].values.astype(float) for b in bounds]
    thr = stats.chi2.ppf(1 - alpha, len(classes) - 1)

    def chi2(a, b):
        obs = np.vstack([a, b])
        exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
        exp[exp == 0] = 0.1
        return ((obs - exp) ** 2 / exp).sum()

    history = []
    while len(counts) > 1:
        chis = [chi2(counts[i], counts[i + 1]) for i in range(len(counts) - 1)]
        i = int(np.argmin(chis))
        if chis[i] > thr and len(counts) <= max_intervals:
            break
        counts[i] = counts[i] + counts[i + 1]
        del counts[i + 1]
        del bounds[i + 1]
        history.append((len(counts), chis[i]))
    return np.array(bounds), history, thr


def bin_quality(x, edges, y=None):
    """Bilgi kaybı: SSE (her değer kendi bin ortalamasına) ve bin doluluk dengesi (entropi)."""
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    s = pd.Series(x).groupby(b)
    sse = float(((x - s.transform("mean").values) ** 2).sum())
    p = np.bincount(b) / len(b)
    p = p[p > 0]
    out = {"bin sayısı": len(edges) - 1, "SSE (bilgi kaybı)": sse,
           "doluluk entropisi (bit)": float(-(p * np.log2(p)).sum()),
           "en boş bin %": float(p.min() * 100), "en dolu bin %": float(p.max() * 100)}
    if y is not None:
        ss_tot = ((y - y.mean()) ** 2).sum()
        ss_res = ((y - pd.Series(y).groupby(b).transform("mean").values) ** 2).sum()
        out["tutar varyansı açıklanan (R²)"] = float(1 - ss_res / ss_tot)
    return out


# --------------------------------------------------------------------------
def run():
    banner("MODÜL 7 - NORMALİZASYON, DÖNÜŞTÜRME VE AYRIKLAŞTIRMA")
    set_style()
    rep = Report("07_transformation", "Modül 7 - Normalizasyon, Veri Dönüştürme ve Ayrıklaştırma")
    df, _, _, _ = build_clean_dataset()
    X = df[NUM].astype(float)

    # 1) Normalizasyon
    rep.h("1. Normalizasyon yöntemleri")
    out = {"Orijinal": X}
    out["Min-Max [0,1]"] = X.apply(minmax)
    out["Z-Score"] = X.apply(zscore)
    dec = {c: decimal_scaling(X[c]) for c in NUM}
    out["Decimal scaling"] = pd.DataFrame({c: dec[c][0] for c in NUM})
    out["MAD standardizasyonu"] = X.apply(mad_standardize)
    assert np.allclose(out["Min-Max [0,1]"], MinMaxScaler().fit_transform(X))
    assert np.allclose(out["Z-Score"], StandardScaler().fit_transform(X))
    assert np.allclose(out["Decimal scaling"], DecimalScaler().fit_transform(X))
    assert np.allclose(out["MAD standardizasyonu"], MADScaler().fit_transform(X))
    rows = []
    for name, M in out.items():
        for c in NUM:
            rows.append({"yöntem": name, "özellik": c, "min": M[c].min(), "max": M[c].max(),
                         "ortalama": M[c].mean(), "std": M[c].std(ddof=0),
                         "çarpıklık": stats.skew(M[c])})
    norm_tab = pd.DataFrame(rows).set_index(["yöntem", "özellik"])
    save_table(norm_tab, "normalization_summary", SECTION)
    rep.p("Elle yazılan formüllerin sonuçları sklearn (MinMaxScaler, StandardScaler) ve projedeki "
          "DecimalScaler / MADScaler sınıflarıyla birebir doğrulanmıştır. Decimal scaling'de j değerleri: " +
          ", ".join(f"{c}: j={dec[c][1]} (÷10^{dec[c][1]})" for c in NUM))
    rep.table(norm_tab, floatfmt=".3f")
    rep.p("**Yorum:** Normalizasyon doğrusal bir dönüşümdür; dağılımın **şeklini** (çarpıklık sütunu) değiştirmez, "
          "yalnızca konumunu ve ölçeğini değiştirir. Min-Max aralığı sabitler, Z-Score ortalamayı 0 ve std'yi 1 yapar. "
          "MAD, standart sapma yerine ortalama mutlak sapmaya böldüğü için uç değerlere daha az duyarlıdır ve "
          "değerleri Z-Score'dan biraz daha geniş bir aralığa yayar. Decimal scaling her özelliği farklı bir 10'un kuvvetine "
          "böler; özellikler arası ölçek farkı tam olarak giderilmez.")
    fig, axes = plt.subplots(len(out), 3, figsize=(14, 2.3 * len(out)))
    for i, (name, M) in enumerate(out.items()):
        for j, c in enumerate(NUM):
            ax = axes[i, j]
            ax.hist(M[c], bins=30, color=C.theme(2)[1] if i == 0 else C.theme(2)[0],
                    edgecolor="white", linewidth=0.5)
            ax.set_title(f"{name} - {c}  [{M[c].min():.2f}, {M[c].max():.2f}]", fontsize=9)
            ax.tick_params(labelsize=7)
    fig.suptitle("Normalizasyon öncesi ve sonrası dağılımlar (şekil korunur, eksen değişir)",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    rep.fig(savefig(fig, "normalization_distributions", SECTION),
            "Normalizasyon öncesi/sonrası dağılımlar.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].boxplot([X[c] for c in NUM], tick_labels=NUM, patch_artist=True,
                    boxprops=dict(facecolor=C.theme(4)[1], alpha=0.6))
    axes[0].set_title("Önce: farklı ölçekler")
    axes[1].boxplot([out["Z-Score"][c] for c in NUM], tick_labels=NUM, patch_artist=True,
                    boxprops=dict(facecolor=C.theme(4)[0], alpha=0.6))
    axes[1].set_title("Sonra: Z-Score ile ortak ölçek")
    rep.fig(savefig(fig, "boxplot_before_after_zscore", SECTION),
            "Boxplot önce/sonra: Z-Score sonrası tüm özellikler aynı ölçekte karşılaştırılabilir.")

    # Log dönüşümü: çarpıklık
    lt = np.log(X[C.AMOUNT])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(X[C.AMOUNT], bins=40, color=C.theme(0)[1], edgecolor="white")
    axes[0].set_title(f"total_spent (çarpıklık={stats.skew(X[C.AMOUNT]):.2f})")
    axes[1].hist(lt, bins=40, color=C.theme(0)[0], edgecolor="white")
    axes[1].set_title(f"log(total_spent) (çarpıklık={stats.skew(lt):.2f})")
    stats.probplot(lt, dist="norm", plot=axes[2])
    axes[2].get_lines()[0].set(markersize=2, color=C.theme(0)[0])
    axes[2].get_lines()[1].set(color=C.theme(0)[1])
    axes[2].set_title("log(total_spent) Q-Q")
    rep.h("2. Doğrusal olmayan dönüşüm: logaritma")
    rep.p(f"total_spent sağa çarpıktır ({stats.skew(X[C.AMOUNT]):.2f}). Log dönüşümü çarpıklığı "
          f"{stats.skew(lt):.2f}'e getirir ve çarpımsal ilişkiyi toplamsal yapar: "
          "log(total) = log(price) + log(quantity). Bu dönüşüm GMM için Gauss varsayımına yaklaşma amacıyla "
          "test edilmiştir (bkz. Modül 9.7).")
    rep.fig(savefig(fig, "log_transform", SECTION), "Log dönüşümü öncesi/sonrası.")

    # 2) Encoding
    rep.h("3. Kategorik verilerin sayısala dönüştürülmesi (Encoding)")
    s = df[["category", "payment_method", "quantity_level"]].head(6).copy()
    onehot = pd.get_dummies(s["payment_method"], prefix="pay", dtype=int)
    ordinal = s["quantity_level"].map({"Düşük": 0, "Orta": 1, "Yüksek": 2}).rename("quantity_level_ord")
    freq = s["category"].map(df["category"].value_counts(normalize=True)).rename("category_freq")
    enc = pd.concat([s, onehot, ordinal, freq], axis=1)
    save_table(enc, "encoding_examples", SECTION, index=False)
    rep.p("One-hot (nominal, sıra yok), ordinal (sıralı: Düşük<Orta<Yüksek), frekans kodlama "
          "(kategori → veri içindeki oranı):")
    rep.table(enc, index=False, floatfmt=".4f")
    dims = pd.Series({c: df[c].nunique() for c in ["customer_id", "category", "item", "payment_method",
                                                    "location", "discount", "department"]},
                     name="one-hot boyutu")
    save_table(dims.to_frame(), "onehot_dimensions", SECTION)
    rep.p(f"Tüm nominal özellikler one-hot kodlanırsa **{dims.sum()}** boyut oluşur (item tek başına 200). "
          "Bu, yüksek boyut problemidir. item'ın bilgisi item_no ile 1 sayısal kolona sıkıştırılmıştır "
          "(özellik çıkarımı, feature extraction).")
    rep.table(dims.to_frame())

    # 3) Özellik üretme ve özetleme (aggregation)
    rep.h("4. Özellik üretme ve veri özetleme (aggregation)")
    gen = df[["date", "year", "quarter", "month", "dayofweek", "is_weekend", "item", "item_no",
              "category", "department", "price", "log_total_spent"]].head(5)
    save_table(gen, "generated_features_example", SECTION, index=False)
    rep.table(gen, index=False, floatfmt=".3f")
    agg = df.groupby("customer_id", observed=True).agg(
        işlem=("transaction_id", "count"), ciro=(C.AMOUNT, "sum"), ort_sepet=(C.AMOUNT, "mean"),
        ort_adet=("quantity", "mean"), online_oranı=("location", lambda s: (s == "Online").mean()))
    save_table(agg, "customer_aggregation", SECTION)
    rep.p(f"İşlem düzeyinden müşteri düzeyine özetleme: {len(df):,} satır → {len(agg)} satır "
          "(müşteri segmentasyonunun girdisi, Modül 9.12).")
    rep.table(agg.head(8), floatfmt=".2f")

    # 4) Ayrıklaştırma yöntemleri (birim fiyat ve sepet tutarı üzerinde)
    rep.h("5. Ayrıklaştırma (Discretization) yöntemlerinin karşılaştırılması")
    x = X[C.AMOUNT].values
    level = pd.qcut(X["quantity"], 3, labels=["Düşük", "Orta", "Yüksek"]).astype(str).values
    k = 5
    cm_edges, cm_hist, cm_thr = chimerge(X["price"].values, pd.qcut(X[C.AMOUNT], 4, labels=False).values,
                                         max_intervals=k)
    methods = {
        "Equal-width": equal_width_edges(x, k),
        "Equal-frequency": equal_freq_edges(x, k),
        "Histogram (Freedman-Diaconis)": freedman_diaconis_edges(x),
        "Kümeleme tabanlı (k-means)": kmeans_edges(x, k),
        "Karar ağacı tabanlı (hedef: adet)": tree_edges(x, X["quantity"].values, k),
    }
    qual = pd.DataFrame({m: bin_quality(x, e) for m, e in methods.items()}).T
    save_table(qual, "discretization_quality_total", SECTION)
    rep.p(f"total_spent için {k} aralıklı ayrıklaştırma (Freedman-Diaconis bin sayısını kendisi belirler):")
    rep.table(qual, floatfmt=".3f")
    rep.p("Equal-width aralıkları eşit genişlikte tutar ama sağa çarpık veride üst bin'ler neredeyse boş kalır. "
          "Equal-frequency her bin'e eşit sayıda kayıt koyar (en yüksek entropi). K-means, SSE'yi (bilgi kaybını) "
          "doğrudan en aza indirmeye çalıştığı için en düşük SSE'yi verir. Karar ağacı ise aralıkları başka bir "
          "değişkeni (adet) en iyi ayıracak şekilde, gözetimli olarak seçer.")
    edges_tab = pd.DataFrame({m: pd.Series(np.round(e, 1)) for m, e in methods.items()})
    save_table(edges_tab, "discretization_edges_total", SECTION, index=False)

    fig, axes = plt.subplots(len(methods), 1, figsize=(13, 2.1 * len(methods)), sharex=True)
    for ax, (m, e) in zip(axes, methods.items()):
        ax.hist(x, bins=80, color="#cfcfcf")
        for v in e:
            ax.axvline(v, color=C.theme(1)[0], lw=1.5)
        ax.set_title(f"{m}: {len(e) - 1} aralık", fontsize=10, loc="left")
        ax.set_yticks([])
    axes[-1].set_xlabel("Sepet tutarı (total_spent)")
    fig.suptitle("Ayrıklaştırma yöntemlerinin aralık sınırları (mavi çizgiler)", fontweight="bold")
    fig.tight_layout()
    rep.fig(savefig(fig, "discretization_methods", SECTION), "Ayrıklaştırma yöntemlerinin karşılaştırması.")

    # ChiMerge
    rep.h("ChiMerge ayrıklaştırma (birim fiyat, sınıf = tutar çeyreği)", 3)
    rep.p(f"Başlangıçta fiyatın 25 farklı değeri 25 aralıktır. Komşu aralıklar, tutar çeyreği dağılımları "
          f"benzer olduğu sürece (χ² < {cm_thr:.2f}, α=0.05, sd=3) birleştirilir. En fazla {k} aralık "
          f"hedeflenir. Sonuç sınırları (aralık alt sınırları): **{', '.join(f'{b:g}' for b in cm_edges)}**")
    cm_tab = pd.DataFrame(cm_hist, columns=["kalan aralık", "birleştirilen çiftin χ²"])
    save_table(cm_tab, "chimerge_history", SECTION, index=False)
    rep.table(cm_tab.tail(8), index=False, floatfmt=".2f")
    cm_pay, pay_hist, pay_thr = chimerge(X["price"].values, df["payment_method"].astype(str).values,
                                         max_intervals=k)
    merged_tot = np.mean([c for _, c in cm_hist[-3:]])
    merged_pay = np.mean([c for _, c in pay_hist[-3:]])
    rep.p(f"**Kontrol deneyi (sınıf = ödeme yöntemi, fiyattan bağımsız):** Kalan aralık sayısı {len(cm_pay)}'tür. "
          f"Ancak son birleştirmelerdeki χ² değerleri çok farklıdır: tutar çeyreğinde ortalama **{merged_tot:.1f}** "
          f"(eşik {cm_thr:.2f}), ödeme yönteminde ortalama **{merged_pay:.1f}** (eşik {pay_thr:.2f}). "
          "Tutar çeyreğiyle oluşan sınırlar, sınıf dağılımının gerçekten değiştiği noktalardır. Ödeme yöntemiyle "
          "kalan sınırlar ise rastlantısaldır: 24 komşu çift test edildiğinde bazılarının χ² değeri tesadüfen "
          "eşiği aşar (çoklu karşılaştırma problemi). ChiMerge sonuçları bu nedenle χ² büyüklüğüyle birlikte "
          "yorumlanmalıdır.")

    # Kavram hiyerarşisi
    rep.h("6. Kavram hiyerarşisi (Concept Hierarchy)")
    h1 = pd.DataFrame({
        "seviye": ["item (ürün)", "category (kategori)", "department (departman)", "tümü"],
        "farklı değer": [df.item.nunique(), df.category.nunique(), df.department.nunique(), 1],
    })
    h2 = pd.DataFrame({
        "seviye": ["gün", "ay", "çeyrek", "yıl"],
        "farklı değer": [df.date.nunique(), df.date.dt.to_period("M").nunique(),
                         df.date.dt.to_period("Q").nunique(), df.year.nunique()],
    })
    h3 = pd.DataFrame({"seviye": ["birim fiyat", "fiyat kademesi (5)", "fiyat ikili (ucuz/pahalı)"],
                       "farklı değer": [df.price.nunique(), df.price_tier.nunique(), 2]})
    for t, name in [(h1, "Ürün hiyerarşisi"), (h2, "Zaman hiyerarşisi"), (h3, "Fiyat hiyerarşisi")]:
        rep.p(f"**{name}**")
        rep.table(t, index=False)
    save_table(pd.concat([h1.assign(hiyerarşi="ürün"), h2.assign(hiyerarşi="zaman"),
                          h3.assign(hiyerarşi="fiyat")]), "concept_hierarchies", SECTION, index=False)
    rep.p("Hiyerarşide yukarı çıkmak (roll-up) ayrıntıyı azaltır ve özetlemeyi kolaylaştırır. Bu hiyerarşiler "
          "veri küpünde roll-up/drill-down işlemlerinde kullanılmıştır (Modül 8).")
    rep.save()


if __name__ == "__main__":
    run()
