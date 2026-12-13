"""
visualization.py  (Modül 2 - Duyuru 5.2 temel yöntemler)
========================================================
Histogram, Boxplot, Quantile Plot, Q-Q Plot, Scatter Plot, Scatter Plot Matrix,
Bar Chart, Heatmap ve eksik değer grafikleri.

Ayrıca diğer modüllerin kullandığı "önce / sonra" karşılaştırma çizim
fonksiyonları da buradadır (compare_hist, compare_box).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .data_loader import load_typed
from .statistics_analysis import cramers_v_matrix, numeric_frame
from .utils import Report, banner, savefig, set_style

SECTION = "02_visualization"
LABELS = {"price": "Birim fiyat", "quantity": "Adet", "total_spent": "Toplam harcama"}


# --------------------------------------------------------------------------
# Eksik değer grafikleri
# --------------------------------------------------------------------------
def plot_missing_bar(df, section=SECTION, name="missing_bar", title="Eksik değer sayısı"):
    miss = df.isna().sum().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(miss.index, miss.values, color=C.theme(0)[1], height=0.6)
    for b, v in zip(bars, miss.values):
        if v:
            ax.text(v + miss.max() * 0.01, b.get_y() + b.get_height() / 2,
                    f"{v:,} (%{v / len(df) * 100:.1f})", va="center", fontsize=9)
    ax.set_title(title)
    ax.set_xlabel("Eksik kayıt sayısı")
    ax.set_xlim(0, miss.max() * 1.25 if miss.max() else 1)
    ax.grid(axis="y", visible=False)
    return savefig(fig, name, section)


def plot_missing_matrix(df, section=SECTION, name="missing_matrix"):
    """Her satır bir kayıt, her sütun bir özellik; eksik hücre koyu.
    Satırlar eksiklik desenine göre sıralanır, yapısal desenler görünür hale gelir."""
    m = df.isna()
    order = m.astype(int).astype(str).agg("".join, axis=1).sort_values().index
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.imshow(m.loc[order].values, aspect="auto", cmap="Greys", interpolation="nearest")
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels(m.columns, rotation=45, ha="right")
    ax.set_ylabel("Kayıtlar (eksiklik desenine göre sıralı)")
    ax.set_title("Eksik değer matrisi (siyah = eksik)")
    ax.grid(False)
    return savefig(fig, name, section)


def plot_missing_patterns(df, section=SECTION, name="missing_patterns"):
    cols = ["item", "price", "quantity", "total_spent", "discount"]
    pat = df[cols].isna().value_counts().reset_index(name="adet")
    pat["desen"] = pat[cols].apply(
        lambda r: " + ".join(c for c in cols if r[c]) or "(eksik yok)", axis=1)
    pat = pat.sort_values("adet")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(pat["desen"], pat["adet"], color=C.theme(1)[0], height=0.6)
    for i, v in enumerate(pat["adet"]):
        ax.text(v + 50, i, f"{v:,}", va="center", fontsize=9)
    ax.set_title("Eksik değer desenleri (birlikte eksik olan kolonlar)")
    ax.set_xlabel("Kayıt sayısı")
    ax.grid(axis="y", visible=False)
    return savefig(fig, name, section)


# --------------------------------------------------------------------------
# Dağılım grafikleri
# --------------------------------------------------------------------------
def plot_histograms(df, section=SECTION, name="histograms"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, C.NUMERIC_COLS):
        x = df[col].dropna()
        bins = 10 if col == "quantity" else 25 if col == "price" else 40
        ax.hist(x, bins=bins, color=C.theme(2)[0], edgecolor="white", linewidth=1)
        ax.axvline(x.mean(), color=C.theme(2)[1], lw=2, label=f"ortalama={x.mean():.1f}")
        ax.axvline(x.median(), color="#191919", lw=2, ls="--", label=f"medyan={x.median():.1f}")
        ax.set_title(f"{LABELS[col]} (çarpıklık={stats.skew(x):.2f})")
        ax.set_ylabel("Frekans")
        ax.legend(fontsize=8)
    fig.suptitle("Histogramlar - sayısal özelliklerin dağılımı", fontweight="bold", y=1.03)
    return savefig(fig, name, section)


def plot_boxplots(df, section=SECTION, name="boxplots"):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, C.NUMERIC_COLS):
        x = df[col].dropna()
        ax.boxplot(x, vert=True, widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor=C.theme(3)[0], alpha=0.6),
                   medianprops=dict(color="#191919", lw=2),
                   flierprops=dict(marker="o", markersize=4, markerfacecolor=C.theme(3)[1],
                                   markeredgecolor="white"))
        q1, q3 = x.quantile([.25, .75])
        n_out = ((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).sum()
        ax.set_title(f"{LABELS[col]}  (IQR aykırı: {n_out})")
        ax.set_xticks([])
    fig.suptitle("Boxplot - beş sayı özeti ve IQR aykırı değerleri", fontweight="bold", y=1.03)
    return savefig(fig, name, section)


def plot_box_by_category(df, section=SECTION, name="box_total_by_category"):
    d = df.dropna(subset=[C.AMOUNT])
    cats = d.groupby("category")[C.AMOUNT].median().sort_values().index
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.boxplot([d.loc[d.category == c, C.AMOUNT] for c in cats], patch_artist=True,
               boxprops=dict(facecolor=C.theme(4)[0], alpha=0.5),
               medianprops=dict(color="#191919", lw=2), widths=0.55)
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels([c.replace(" and ", " &\n").replace(" household", "\nhousehold")
                        for c in cats], fontsize=8)
    ax.set_ylabel("Toplam harcama")
    ax.set_title("Kategoriye göre toplam harcama")
    return savefig(fig, name, section)


def plot_quantile(df, section=SECTION, name="quantile_plot"):
    """Quantile plot: sıralı veri x_(i) ile f_i = (i-0.5)/n eşleştirilir."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, C.NUMERIC_COLS):
        x = np.sort(df[col].dropna().values)
        f = (np.arange(1, len(x) + 1) - 0.5) / len(x)
        ax.plot(f, x, color=C.theme(5)[0], lw=2)
        for q in (0.25, 0.5, 0.75):
            ax.axvline(q, color=C.PALETTE["neutral"], ls=":", lw=1)
        ax.set_xlabel("f-değeri (kümülatif oran)")
        ax.set_ylabel(LABELS[col])
        ax.set_title(f"Quantile plot - {LABELS[col]}")
    return savefig(fig, name, section)


def plot_qq(df, section=SECTION, name="qq_plots"):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, C.NUMERIC_COLS):
        x = df[col].dropna().values
        (osm, osr), (slope, intercept, r) = stats.probplot(x, dist="norm")
        ax.scatter(osm, osr, s=6, color=C.theme(6)[0], alpha=0.5)
        ax.plot(osm, slope * osm + intercept, color=C.theme(6)[1], lw=2)
        ax.set_title(f"Q-Q (normal) - {LABELS[col]}  R²={r**2:.3f}")
        ax.set_xlabel("Teorik normal kantiller")
        ax.set_ylabel("Gözlenen değerler")
    return savefig(fig, name, section)


def plot_qq_two_samples(df, section=SECTION, name="qq_online_vs_instore"):
    """İki örneklem Q-Q: Online ve mağaza içi harcama dağılımı aynı mı?"""
    d = df.dropna(subset=[C.AMOUNT])
    a = np.sort(d.loc[d.location == "Online", C.AMOUNT])
    b = np.sort(d.loc[d.location == "In-store", C.AMOUNT])
    q = np.linspace(0.01, 0.99, 99)
    qa, qb = np.quantile(a, q), np.quantile(b, q)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(qb, qa, s=14, color=C.theme(7)[0])
    lim = [0, max(qa.max(), qb.max())]
    ax.plot(lim, lim, color=C.theme(7)[1], lw=1.5, ls="--", label="y = x")
    ax.set_xlabel("In-store kantilleri")
    ax.set_ylabel("Online kantilleri")
    ax.set_title("İki örneklem Q-Q: Online vs In-store")
    ax.legend()
    return savefig(fig, name, section)


# --------------------------------------------------------------------------
# İlişki grafikleri
# --------------------------------------------------------------------------
def plot_scatter(df, section=SECTION, name="scatter_price_total"):
    d = df.dropna(subset=["price", "quantity", C.AMOUNT])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sc = axes[0].scatter(d.price, d[C.AMOUNT], c=d.quantity, cmap=C.seq(2), s=10,
                         vmin=0, vmax=10)
    fig.colorbar(sc, ax=axes[0], label="Adet")
    axes[0].set_xlabel("Birim fiyat")
    axes[0].set_ylabel("Toplam harcama")
    axes[0].set_title("Fiyat - Toplam (renk = adet)")
    sc = axes[1].scatter(d.quantity + np.random.default_rng(0).uniform(-.2, .2, len(d)),
                         d[C.AMOUNT], c=d.price, cmap=C.seq(1), s=10)
    fig.colorbar(sc, ax=axes[1], label="Birim fiyat")
    axes[1].set_xlabel("Adet (küçük jitter eklenmiş)")
    axes[1].set_title("Adet - Toplam (renk = fiyat)")
    fig.suptitle("Scatter plot: sepet tutarı deterministik olarak fiyat × adet ile oluşur",
                 fontweight="bold", y=1.02)
    return savefig(fig, name, section)


def plot_scatter_matrix(df, section=SECTION, name="scatter_matrix", n=1500):
    num = numeric_frame(df)[["price", "quantity", "total_spent", "date_ordinal"]].dropna()
    num = num.sample(min(n, len(num)), random_state=C.RANDOM_STATE)
    axes = pd.plotting.scatter_matrix(num, figsize=(10, 10), s=6, alpha=0.4,
                                      color=C.theme(8)[0],
                                      hist_kwds=dict(color=C.theme(8)[0], bins=20,
                                                     edgecolor="white"))
    fig = axes[0, 0].get_figure()
    fig.suptitle(f"Scatter plot matrix ({n} kayıtlık örneklem)", fontweight="bold", y=0.92)
    return savefig(fig, name, section)


def plot_heatmap(mat, title, name, section=SECTION, vmin=-1, vmax=1, cmap=None, fmt=".2f"):
    cmap = cmap or C.DIV_CMAP
    fig, ax = plt.subplots(figsize=(1 + 0.9 * len(mat), 0.8 + 0.75 * len(mat)))
    im = ax.imshow(mat.values, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            # Yazı rengi hücrenin gerçek zemin rengine göre seçilir: koyu zeminde beyaz,
            # açık zeminde siyah. (Orta noktaya uzaklık kuralı yalnızca -1..+1 iki tonlu
            # ölçekte doğruydu; 0..1 tek tonlu ölçekte açık hücrelere beyaz yazı basıyordu.)
            lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                   for c in im.cmap(im.norm(v))[:3]]                  # sRGB -> doğrusal
            lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]  # göreli parlaklık
            dark = lum < 0.179                                          # beyazın kontrastı daha yüksek
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8,
                    color="white" if dark else "#191919")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return savefig(fig, name, section)


def plot_bar_charts(df, section=SECTION, name="bar_charts"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    specs = [("category", "Kategori"), ("payment_method", "Ödeme yöntemi"),
             ("location", "Lokasyon"), ("discount", "İndirim (NaN dahil)")]
    for ax, (col, title) in zip(axes.ravel(), specs):
        vc = df[col].astype("object").fillna("EKSİK").astype(str).value_counts()
        colors = [C.theme(9)[1] if k == "EKSİK" else C.theme(9)[0] for k in vc.index]
        ax.barh(vc.index[::-1], vc.values[::-1], color=colors[::-1], height=0.6)
        for i, v in enumerate(vc.values[::-1]):
            ax.text(v, i, f" {v:,}", va="center", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, vc.max() * 1.18)
    fig.suptitle("Bar chart - kategorik özelliklerin frekansları (sınıflar dengeli)",
                 fontweight="bold")
    fig.tight_layout()
    return savefig(fig, name, section)


def plot_monthly_revenue(df, section=SECTION, name="monthly_revenue"):
    d = df.dropna(subset=[C.AMOUNT]).set_index("date").sort_index()
    m = d[C.AMOUNT].resample("MS").sum()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(m.index, m.values, color=C.theme(10)[0], lw=2, marker="o", markersize=4)
    ax.scatter(m.index[-1:], m.values[-1:], color=C.theme(10)[1], s=60, zorder=3)
    ax.annotate("Ocak 2025: sadece 18 gün\n(eksik dönem)", (m.index[-1], m.values[-1]),
                xytext=(-130, 10), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color="#666"), fontsize=9)
    ax.set_title("Aylık toplam ciro")
    ax.set_ylabel("Ciro")
    return savefig(fig, name, section)


# --------------------------------------------------------------------------
# Ön işleme öncesi / sonrası karşılaştırma yardımcıları (Duyuru Madde 9)
# --------------------------------------------------------------------------
def compare_hist(before, after, title, name, section, bins=30, xlabel=""):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    for ax, data, lab, col in [(axes[0], before, "Önce", C.theme(11)[1]),
                               (axes[1], after, "Sonra", C.theme(11)[0])]:
        data = pd.Series(data).dropna()
        ax.hist(data, bins=bins, color=col, edgecolor="white", linewidth=0.8)
        ax.set_title(f"{lab}: n={len(data):,}, ort={data.mean():.2f}, std={data.std():.2f}, "
                     f"çarp.={stats.skew(data):.2f}", fontsize=10)
        ax.set_xlabel(xlabel)
    fig.suptitle(title, fontweight="bold", y=1.02)
    return savefig(fig, name, section)


def compare_box(before_df, after_df, cols, title, name, section):
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4))
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, cols):
        b = before_df[col].dropna()
        a = after_df[col].dropna()
        bp = ax.boxplot([b, a], patch_artist=True, widths=0.5,
                        medianprops=dict(color="#191919", lw=2))
        for patch, c in zip(bp["boxes"], [C.theme(12)[1], C.theme(12)[0]]):
            patch.set_facecolor(c)
            patch.set_alpha(0.6)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Önce", "Sonra"])
        ax.set_title(col)
    fig.suptitle(title, fontweight="bold", y=1.03)
    return savefig(fig, name, section)


# --------------------------------------------------------------------------
def run():
    banner("MODÜL 2 - TEMEL VERİ GÖRSELLEŞTİRME")
    set_style()
    df = load_typed()
    rep = Report("02_visualization", "Modül 2 - Temel Veri Görselleştirme")

    figs = [
        (plot_missing_bar(df), "Eksik değer sayıları: discount (%33), item (%9.6), price/quantity/total (~%5)."),
        (plot_missing_matrix(df), "Eksik değer matrisi: item eksikliği her zaman price VEYA quantity+total eksikliğiyle birlikte görülür (yapısal desen)."),
        (plot_missing_patterns(df), "Eksik değer desenleri: 4 desen vardır; item+price birlikte eksikse price, total/quantity'den geri kazanılabilir."),
        (plot_histograms(df), "Histogram: fiyat ve adet düzgün (uniform) dağılır, toplam harcama sağa çarpıktır."),
        (plot_boxplots(df), "Boxplot: fiyat ve adette aykırı değer yok; toplamda IQR üst sınırı üstünde az sayıda (yüksek fiyat × yüksek adet) değer var. Bunlar hata değil, gerçek değerlerdir."),
        (plot_box_by_category(df), "Kategoriye göre harcama: medyanlar birbirine yakın, kategori etkisi zayıf."),
        (plot_quantile(df), "Quantile plot: fiyatta basamaklı yapı (25 farklı fiyat), adette 10 basamak; toplamda üst kantillerde hızlı artış (sağa çarpıklık)."),
        (plot_qq(df), "Q-Q plot: S biçimli sapma → dağılımlar normal değil (uniform kuyruklar)."),
        (plot_qq_two_samples(df), "İki örneklem Q-Q: noktalar y=x doğrusunda; Online ve In-store harcama dağılımı aynıdır."),
        (plot_scatter(df), "Scatter: her fiyat için adet arttıkça toplam doğrusal artar (ışın deseni); tutar = fiyat × adet."),
        (plot_scatter_matrix(df), "Scatter plot matrix: tarih hiçbir değişkenle ilişkili değil; fiyat ve adet birbirinden bağımsız."),
        (plot_bar_charts(df), "Bar chart: kategoriler, ödeme yöntemleri ve lokasyonlar dengeli dağılmış; discount'ta büyük bir EKSİK grubu var."),
        (plot_monthly_revenue(df), "Aylık ciro: belirgin trend/mevsimsellik yok; son ay eksik dönem olduğu için düşük görünür."),
    ]
    num = numeric_frame(df)
    figs.append((plot_heatmap(num.corr("pearson"), "Pearson korelasyon matrisi", "heatmap_pearson"),
                 "Pearson korelasyon: sepet tutarı yalnızca price (0.63) ve quantity (0.71) ile ilişkili; item_no ↔ price = 1.00 (fazlalık)."))
    figs.append((plot_heatmap(num.corr("spearman"), "Spearman korelasyon matrisi", "heatmap_spearman"),
                 "Spearman korelasyon: sıra tabanlı ilişkiler Pearson ile aynı tabloyu verir."))
    d_cat = df.copy()
    d_cat["discount"] = d_cat["discount"].astype("object")
    d_cat["total_level"] = pd.qcut(df[C.AMOUNT], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    cv = cramers_v_matrix(d_cat, ["customer_id", "category", "payment_method", "location",
                                  "discount", "total_level"])
    figs.append((plot_heatmap(cv, "Cramér's V matrisi (kategorik ilişki)", "heatmap_cramers_v",
                              vmin=0, vmax=1, cmap=C.seq(5)),
                 "Cramér's V: köşegen dışı tüm değerler < 0.06; kategorik özellikler arasında ilişki yok."))

    for path, cap in figs:
        rep.fig(path, cap)
    rep.save()


if __name__ == "__main__":
    run()
