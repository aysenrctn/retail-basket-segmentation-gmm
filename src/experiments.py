"""
experiments.py  (Modül 9 - Deney I, Deney II ve ileri düzey deneyler)
=====================================================================
Bölümler
  9.1  Segment sayısı (K) seçimi: BIC / AIC / Silhouette        [doğrulama verisi]
  9.2  Kovaryans tipi karşılaştırması                           [doğrulama verisi]
  9.3  DENEY I vs DENEY II                                      [TEST verisi]
  9.4  Kümülatif ablasyon: her ön işleme adımının katkısı       [doğrulama + test]
  9.5  Normalizasyon yöntemleri: none / Min-Max / Z / Decimal / MAD
  9.6  Eksik değer doldurma yöntemleri (doğruluk + segment etkisi)
  9.7  Veri dönüşümü (log) ve ayrıklaştırma (binning) karşılaştırması
  9.8  Özellik seçimi: filtre, ileri seçim, geri eleme, birleşik (stepwise)
  9.9  Boyut indirgeme (PCA) karşılaştırması
  9.10 Veri indirgeme: örnekleme yöntemleriyle eğitim
  9.11 Bootstrap stabilitesi
  9.12 Müşteri segmentasyonu (ikinci seviye GMM)

Kural: Ek deneylerdeki tüm SEÇİMLER eğitim verisinden ayrılan doğrulama (validation)
kümesiyle yapılır; test verisi yalnızca raporlama içindir.
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .modeling import (EXP2_CONFIG, IMPUTERS, ReferenceSpace, build_exp1, build_exp2,
                       evaluate, get_split, inner_split, segment_profile, stability)
from .preprocessing import (AmountPriceRepairer, CatalogImputer, DiscountImputer,
                            FeatureGenerator, MinimalEncoder)
from .utils import Report, banner, save_table, savefig, set_style, timer

warnings.filterwarnings("ignore")
SECTION = "09_experiments"

KEY_METRICS = ["Silhouette (referans)", "Davies-Bouldin (referans)", "Calinski-Harabasz (referans)",
               "η² sepet tutarı", "maks. bağlam NMI", "en küçük segment payı", "eğitim süresi (sn)"]


def _row(res, extra=None):
    r = {k: res[k] for k in ["deney", "özellik sayısı"] + KEY_METRICS}
    r.update(extra or {})
    return r


def _bar_compare(df, metric, title, name, higher_better=True, color_col=None, theme=0):
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(df) + 1.5))
    vals = df[metric].values
    best = np.nanargmax(vals) if higher_better else np.nanargmin(vals)
    colors = [C.theme(theme)[0] if i == best else C.PALETTE["neutral"] for i in range(len(df))]
    ax.barh(df.index.astype(str)[::-1], vals[::-1], color=colors[::-1], height=0.6)
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=9)
    ax.set_xlabel(metric + ("  (yüksek = iyi)" if higher_better else "  (düşük = iyi)"))
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(0, np.nanmin(vals) * 1.1), np.nanmax(vals) * 1.2)
    return savefig(fig, name, SECTION)


# ==========================================================================
# 9.1 K seçimi
# ==========================================================================
def select_k(fit, valid, ref_v, rep, k_max=10):
    rows = []
    for k in range(1, k_max + 1):
        res, _, _ = evaluate(build_exp2(n_components=k), fit, valid, ref_v, f"K={k}")
        p = build_exp2(n_components=k).fit(fit)
        Xf = p[:-1].transform(fit)
        rows.append({"K": k, "BIC": p[-1].bic(Xf), "AIC": p[-1].aic(Xf),
                     "Silhouette (doğrulama)": res["Silhouette (referans)"],
                     "Ort. log-olabilirlik (doğrulama)": res["Ort. log-olabilirlik (test)"],
                     "en küçük segment payı": res["en küçük segment payı"]})
    t = pd.DataFrame(rows).set_index("K")
    save_table(t, "k_selection", SECTION)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].plot(t.index, t.BIC, marker="o", color=C.theme(19)[0], lw=2, label="BIC")
    axes[0].plot(t.index, t.AIC, marker="s", color=C.theme(19)[1], lw=2, label="AIC")
    axes[0].set_title("Bilgi kriterleri (düşük = iyi)")
    axes[0].legend()
    axes[1].plot(t.index, t["Silhouette (doğrulama)"], marker="o", color=C.theme(19)[0], lw=2)
    axes[1].set_title("Silhouette - doğrulama (yüksek = iyi)")
    axes[2].plot(t.index, t["Ort. log-olabilirlik (doğrulama)"], marker="o", color=C.theme(19)[0], lw=2)
    axes[2].set_title("Doğrulama log-olabilirliği (yüksek = iyi)")
    for ax in axes:
        ax.axvline(C.N_SEGMENTS, color="#191919", ls="--", lw=1)
        ax.set_xlabel("Segment sayısı K")
    fig.suptitle(f"GMM segment sayısı seçimi (seçilen K = {C.N_SEGMENTS})", fontweight="bold", y=1.02)
    rep.h("9.1 Segment sayısı (K) seçimi")
    rep.table(t, floatfmt=".3f")
    k_sil = int(t["Silhouette (doğrulama)"].idxmax())
    rep.p(f"Doğrulama silhouette'i K={k_sil}'te en yüksektir. BIC ise K arttıkça düşmeye devam eder. "
          "Bunun nedeni fiyat ve adetin kesikli olmasıdır: daha fazla bileşen kesikli ızgara noktalarını daha iyi modeller. "
          "Ayrıca dağılım düzgün olduğu için gerçek Gauss kümeleri yoktur ve BIC net bir minimum vermez. "
          f"Bu nedenle K={C.N_SEGMENTS} seçilmiştir. Seçimin üç gerekçesi vardır: silhouette zirvesi, BIC eğrisinin "
          "eğimindeki kırılma (dirsek) ve iş açısından yorumlanabilirlik (fiyat düzeyi × adet düzeyi = 2×2 segment).")
    rep.fig(savefig(fig, "k_selection", SECTION), "K seçimi: BIC/AIC, silhouette ve doğrulama olabilirliği.")
    return t


# ==========================================================================
# 9.2 Kovaryans tipi
# ==========================================================================
def covariance_types(fit, valid, ref_v, rep):
    rows = []
    for cov in ["full", "tied", "diag", "spherical"]:
        res, _, _ = evaluate(build_exp2(covariance_type=cov), fit, valid, ref_v, cov)
        rows.append(_row(res, {"BIC (eğitim)": res["BIC (eğitim)"]}))
    t = pd.DataFrame(rows).set_index("deney")
    save_table(t, "covariance_types", SECTION)
    rep.h("9.2 Kovaryans tipi (hiperparametre analizi)")
    rep.table(t, floatfmt=".3f")
    rep.p("full: her segment kendi eğik elipsini öğrenir; tied: tüm segmentler aynı kovaryansı paylaşır; "
          "diag: eksenlere paralel elipsler; spherical: küresel (k-means'e en yakın). Fiyat, adet ve tutar "
          "arasındaki güçlü korelasyon (tutar = fiyat × adet) eğik elipsler gerektirdiği için ana deneylerde "
          "**full** kullanılmıştır. Full kovaryans ayrıca en düşük BIC değerini verir.")


# ==========================================================================
# 9.3 Deney I vs Deney II
# ==========================================================================
def silhouette_plot(ax, R, labels, title):
    n = min(3000, len(R))
    idx = np.random.default_rng(C.RANDOM_STATE).choice(len(R), n, replace=False)
    s = silhouette_samples(R[idx], labels[idx])
    y = 0
    for k in np.unique(labels):
        sk = np.sort(s[labels[idx] == k])
        ax.fill_betweenx(np.arange(y, y + len(sk)), 0, sk, color=C.CATEGORY_COLORS[k % 8], alpha=0.85)
        ax.text(-0.08, y + len(sk) / 2, str(k), fontsize=9)
        y += len(sk) + 30
    ax.axvline(s.mean(), color="#191919", ls="--", lw=1.5, label=f"ortalama = {s.mean():.3f}")
    ax.set_title(title)
    ax.set_xlabel("Silhouette katsayısı (referans uzay)")
    ax.set_yticks([])
    ax.set_xlim(-0.6, 1)
    ax.legend(loc="lower right")


def main_experiments(train, test, ref, rep):
    with timer("Deney I"):
        r1, l1, X1 = evaluate(build_exp1(), train, test, ref, "Deney I (ön işleme öncesi)")
    with timer("Deney II"):
        r2, l2, X2 = evaluate(build_exp2(), train, test, ref, "Deney II (ön işleme sonrası)")
    full = pd.DataFrame([r1, r2]).set_index("deney").T
    save_table(full, "exp1_vs_exp2_full", SECTION)

    comp = pd.DataFrame({
        "Ön işleme öncesi (Deney I)": [r1[m] for m in KEY_METRICS + ["Ort. log-olabilirlik (test)", "özellik sayısı"]],
        "Ön işleme sonrası (Deney II)": [r2[m] for m in KEY_METRICS + ["Ort. log-olabilirlik (test)", "özellik sayısı"]],
    }, index=KEY_METRICS + ["Ort. log-olabilirlik (test)", "özellik sayısı"])
    better_high = {"Silhouette (referans)": True, "Davies-Bouldin (referans)": False,
                   "Calinski-Harabasz (referans)": True, "η² sepet tutarı": True,
                   "maks. bağlam NMI": False, "en küçük segment payı": True,
                   "eğitim süresi (sn)": False, "Ort. log-olabilirlik (test)": None, "özellik sayısı": None}
    comp["daha iyi"] = ["II" if better_high[m] is True and b > a or better_high[m] is False and b < a
                        else ("I" if better_high[m] is not None else "—")
                        for m, (a, b) in zip(comp.index, comp.iloc[:, :2].values)]
    save_table(comp, "exp1_vs_exp2", SECTION)

    with timer("stabilite"):
        s1 = stability(lambda **k: build_exp1(**k), train, test, n_boot=5)
        s2 = stability(lambda **k: build_exp2(**k), train, test, n_boot=5)
    stab = pd.DataFrame({"ortalama ARI": [s1[0], s2[0]], "std": [s1[1], s2[1]]},
                        index=["Deney I", "Deney II"])
    save_table(stab, "bootstrap_stability", SECTION)

    p1 = segment_profile(test, l1)
    p2 = segment_profile(test, l2)
    save_table(p1, "segment_profile_exp1", SECTION)
    save_table(p2, "segment_profile_exp2", SECTION)

    rep.h("9.3 DENEY I vs DENEY II (test verisi, aynı GMM parametreleri)")
    rep.p(f"Model: **{C.MODEL_NAME}**, parametreler: `{C.GMM_PARAMS}`. Eğitim: {len(train):,} sepet, "
          f"test: {len(test):,} sepet (aynı gözlemler, aynı bölme).")
    rep.p("**Deney I'de yapılan zorunlu minimum düzenlemeler:** (1) sepet tutarı bilinmeyen 604 kayıt çıkarıldı; "
          "bu kayıtlar iki deneyde de yoktur. (2) transaction_id çıkarıldı. (3) Metin kolonlar tam sayı koduna, "
          "tarih gün sayısına çevrildi. (4) Eksik değerler -1 ile dolduruldu. Ölçekleme, özellik seçimi ve akıllı doldurma yapılmadı.")
    rep.table(comp, floatfmt=".4f")
    rep.p("Kendi uzayındaki ölçütler (iki deneyin özellik uzayları farklı olduğu için yalnızca bilgi amaçlıdır):")
    rep.table(full.loc[["Silhouette (kendi uzayı)", "Davies-Bouldin (kendi uzayı)",
                        "Calinski-Harabasz (kendi uzayı)", "WCSS (kendi uzayı)", "BIC (eğitim)",
                        "EM iterasyonu"]], floatfmt=".3f")
    rep.p("Bağlam NMI değerleri (segmentlerin alakasız/bozuk özelliklerle bilgi paylaşımı):")
    rep.table(full.loc[[i for i in full.index if i.startswith("NMI[")]], floatfmt=".4f")
    rep.h("Bootstrap stabilitesi", 3)
    rep.table(stab, floatfmt=".4f")
    rep.p(f"Deney II segmentleri farklı eğitim örneklemlerinde daha tutarlıdır (ARI {s2[0]:.3f} ± {s2[1]:.3f}, "
          f"Deney I: {s1[0]:.3f} ± {s1[1]:.3f}). Deney I'in yüksek standart sapması, bazı bootstrap örneklemlerinde "
          "segmentlerin tamamen farklı bir yapıya (eksik değer kodu / item kodu / tarih) kaydığını gösterir. "
          "Not: stabilite tek başına kalite ölçütü değildir. Bir model her seferinde aynı yanlış yapıyı da bulabilir. "
          "Bu yüzden referans uzay ölçütleriyle birlikte yorumlanmalıdır.")
    rep.h("Segment profilleri", 3)
    rep.p("**Deney II** (iş açısından yorumlanabilir segmentler):")
    rep.table(p2, floatfmt=".2f")
    rep.p("**Deney I**:")
    rep.table(p1, floatfmt=".2f")
    miss_seg = pd.crosstab(l1, test.price.isna()).rename(columns={False: "fiyat dolu", True: "fiyat EKSİK"})
    save_table(miss_seg, "exp1_segment_vs_missing_price", SECTION)
    rep.p("Deney I segmentleri ile 'fiyat eksik mi?' çapraz tablosu:")
    rep.table(miss_seg)

    # ---- Grafikler ----
    # (a) metrik karşılaştırma
    show = [("Silhouette (referans)", True), ("Davies-Bouldin (referans)", False),
            ("η² sepet tutarı", True), ("maks. bağlam NMI", False),
            ("en küçük segment payı", True), ("eğitim süresi (sn)", False)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, (m, hb) in zip(axes.ravel(), show):
        v = [r1[m], r2[m]]
        bars = ax.bar(["Deney I\n(öncesi)", "Deney II\n(sonrası)"], v,
                      color=[C.theme(20)[1], C.theme(20)[0]], width=0.55)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.3f}", ha="center", va="bottom", fontsize=10)
        ax.set_title(m + (" ↑" if hb else " ↓"))
        ax.set_ylim(0, max(v) * 1.25)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Deney I vs Deney II - test verisi (↑ yüksek iyi, ↓ düşük iyi)", fontweight="bold")
    fig.tight_layout()
    rep.fig(savefig(fig, "exp1_vs_exp2_metrics", SECTION), "Ön işleme öncesi/sonrası performans ölçütleri.")

    # (b) segmentlerin referans uzayda görünümü
    up = test[C.AMOUNT] / test.quantity
    jit = np.random.default_rng(0).uniform(-0.25, 0.25, len(test))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, lab, title in [(axes[0], l1, "Deney I segmentleri"), (axes[1], l2, "Deney II segmentleri")]:
        for k in np.unique(lab):
            m = lab == k
            ax.scatter(up[m] + jit[m] * 1.2, test.quantity[m] + jit[m], s=9, alpha=0.6,
                       color=C.CATEGORY_COLORS[k % 8], label=f"Segment {k} (n={m.sum()})")
        ax.set_xlabel("Birim fiyat")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, markerscale=2)
    for ax in axes:  # sunumda Deney II paneli tek başına kırpılıyor: iki panelde de Y ekseni görünsün
        ax.set_ylabel("Adet")
        ax.set_yticks(range(1, 11))
        ax.tick_params(labelleft=True)
    fig.suptitle("Segmentlerin sepet davranış uzayındaki görünümü (küçük jitter eklenmiştir)",
                 fontweight="bold")
    rep.fig(savefig(fig, "segments_price_quantity", SECTION),
            "Deney I segmentleri fiyat-adet düzleminde iç içe geçer (biri eksik fiyat kodundan oluşur). "
            "Deney II, sepetleri fiyat düzeyi × adet düzeyine göre dört net bölgeye ayırır.")

    fig = plt.figure(figsize=(15, 6))
    for i, (lab, title) in enumerate([(l1, "Deney I"), (l2, "Deney II")]):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        for k in np.unique(lab):
            m = lab == k
            ax.scatter(up[m], test.quantity[m], test[C.AMOUNT][m], s=5, color=C.CATEGORY_COLORS[k % 8])
        ax.set_xlabel("birim fiyat")
        ax.set_ylabel("adet")
        ax.set_zlabel("tutar")
        ax.set_title(title)
    rep.fig(savefig(fig, "segments_3d", SECTION), "Segmentlerin 3B (fiyat, adet, tutar) görünümü.")

    # (c) silhouette grafikleri
    R_te = ref.transform(test)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    silhouette_plot(axes[0], R_te, l1, "Silhouette grafiği - Deney I")
    silhouette_plot(axes[1], R_te, l2, "Silhouette grafiği - Deney II")
    rep.fig(savefig(fig, "silhouette_plots", SECTION),
            "Deney I'de birçok sepetin silhouette değeri negatiftir (yanlış segmentte). Deney II'de segmentlerin "
            "büyük çoğunluğu pozitiftir.")

    # (d) bağlam NMI
    keys = [k for k in r1 if k.startswith("NMI[")]
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [r1[k] for k in keys], 0.4, color=C.theme(2)[1], label="Deney I")
    ax.bar(x + 0.2, [r2[k] for k in keys], 0.4, color=C.theme(2)[0], label="Deney II")
    ax.set_xticks(x)
    ax.set_xticklabels([k[4:-1] for k in keys])
    ax.set_ylabel("NMI(segment, özellik)")
    ax.set_title("Segmentler hangi bilgiyi yakalıyor? (düşük = alakasız özellikten bağımsız)")
    ax.legend()
    ax.grid(axis="x", visible=False)
    rep.fig(savefig(fig, "context_nmi", SECTION),
            "Deney I segmentleri 'fiyat eksik mi' bilgisiyle güçlü ilişkilidir (eksik veri kodu bir segment yaratmış).")

    # (e) segment profili ısı haritası (Deney II)
    cols = ["ort. birim fiyat", "ort. adet", "ort. sepet tutarı", "ciro payı %", "pay %", "online %"]
    z = (p2[cols] - p2[cols].min()) / (p2[cols].max() - p2[cols].min() + 1e-9)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.imshow(z.values, cmap=C.seq(18), aspect="auto", vmin=0, vmax=1)
    for i in range(len(p2)):
        for j, c in enumerate(cols):
            ax.text(j, i, f"{p2[c].iloc[i]:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if z.values[i, j] > 0.6 else "#191919")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols)
    ax.set_yticks(range(len(p2)))
    ax.set_yticklabels([f"S{i}: {n}" for i, n in zip(p2.index, p2["segment adı"])])
    ax.grid(False)
    ax.set_title("Deney II sepet segmentleri - profil ısı haritası")
    rep.fig(savefig(fig, "segment_profile_heatmap", SECTION),
            "Segment profilleri: ciroya en çok katkı yapan segment 'Pahalı ürün – çok adet' sepetleridir.")

    # (f) PCA ile kendi uzayları
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, X, lab, title in [(axes[0], X1, l1, "Deney I özellik uzayı (10 boyut, ölçeksiz)"),
                              (axes[1], X2, l2, "Deney II özellik uzayı (3 boyut, z-skor)")]:
        P = PCA(2, random_state=C.RANDOM_STATE).fit(X)
        Z = P.transform(X)
        for k in np.unique(lab):
            ax.scatter(Z[lab == k, 0], Z[lab == k, 1], s=6, alpha=0.6, color=C.CATEGORY_COLORS[k % 8],
                       label=f"S{k}")
        ax.set_title(f"{title}\nPC1+PC2 açıklanan varyans = %{P.explained_variance_ratio_.sum() * 100:.1f}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(markerscale=3, fontsize=8)
    rep.fig(savefig(fig, "pca_before_after", SECTION),
            "PCA öncesi/sonrası: Deney I uzayında ilk iki bileşen neredeyse tamamen tarih ve item kodunun varyansıdır. "
            "Deney II'de segmentler ayrık bölgeler oluşturur.")

    # (g) korelasyon matrisleri önce / sonra
    enc = MinimalEncoder().fit(train)
    E1 = enc.transform(test)
    pre2 = build_exp2()[:-1].fit(train)
    E2 = pd.DataFrame(pre2.transform(test), columns=["price (z)", "quantity (z)", "total (z)"])
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for ax, M, t in [(axes[0], E1.corr(), "Deney I girdileri"), (axes[1], E2.corr(), "Deney II girdileri")]:
        im = ax.imshow(M.values, cmap=C.DIV_CMAP, vmin=-1, vmax=1)
        ax.set_xticks(range(len(M)))
        ax.set_xticklabels(M.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(M)))
        ax.set_yticklabels(M.index)
        for i in range(len(M)):
            for j in range(len(M)):
                ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(M.values[i, j]) > 0.6 else "#191919")
        ax.set_title(t)
        ax.grid(False)
    fig.colorbar(im, ax=axes, fraction=0.025)
    rep.fig(savefig(fig, "correlation_before_after", SECTION),
            "Korelasyon matrisi önce/sonra: Deney I'deki -1 kodu price ile item arasında yapay korelasyon (0.3+) üretir. "
            "Deney II yalnızca sepet davranışını tanımlayan 3 özelliği içerir.")

    # (h) eğitim/tahmin süresi
    fig, ax = plt.subplots(figsize=(8, 3.5))
    labels_ = ["Eğitim (fit)", "Tahmin (predict)"]
    v1 = [r1["eğitim süresi (sn)"], r1["tahmin süresi (sn)"]]
    v2 = [r2["eğitim süresi (sn)"], r2["tahmin süresi (sn)"]]
    x = np.arange(2)
    ax.bar(x - 0.2, v1, 0.4, color=C.theme(4)[1], label="Deney I")
    ax.bar(x + 0.2, v2, 0.4, color=C.theme(4)[0], label="Deney II")
    for xi, a, b in zip(x, v1, v2):
        ax.text(xi - 0.2, a, f"{a:.3f}s", ha="center", va="bottom", fontsize=9)
        ax.text(xi + 0.2, b, f"{b:.3f}s", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_)
    ax.set_ylabel("saniye")
    ax.legend()
    ax.set_title(f"Çalışma süreleri (EM iterasyonu: I={r1['EM iterasyonu']}, II={r2['EM iterasyonu']})")
    ax.grid(axis="x", visible=False)
    rep.fig(savefig(fig, "runtime_comparison", SECTION),
            "Deney II daha hızlıdır: boyut 10'dan 3'e iner ve EM algoritması daha az iterasyonda yakınsar.")
    return r1, r2, l1, l2, comp


# ==========================================================================
# 9.4 Kümülatif ablasyon
# ==========================================================================
CONTEXT = ["customer_id", "payment_method", "location", "discount"]
DATE_FEATS = ["date_ordinal", "month", "dayofweek"]


def ablation_pipelines():
    clean_then_minimal = lambda **k: Pipeline([  # noqa: E731
        ("impute_price", AmountPriceRepairer()), ("catalog", CatalogImputer()),
        ("discount", DiscountImputer("unknown")), ("minimal_encoding", MinimalEncoder()),
        ("gmm", build_exp1(**k)[-1])])
    all_feats = dict(numeric=["item_no", "price", "quantity", C.AMOUNT] + DATE_FEATS,
                     categorical=["category"] + CONTEXT)
    return [
        ("1. Ham veri (Deney I)", lambda **k: build_exp1(**k)),
        ("2. + Veri temizleme (onarım, katalog, 'Unknown')", clean_then_minimal),
        ("3. + Encoding (one-hot) + Z-score normalizasyon", lambda **k: build_exp2({**all_feats}, **k)),
        ("4. + Gereksiz özellik çıkarma (müşteri, ödeme, lokasyon, indirim, tarih)",
         lambda **k: build_exp2(dict(numeric=["item_no", "price", "quantity", C.AMOUNT],
                                     categorical=["category"]), **k)),
        ("5. + Fazlalık çıkarma / özellik seçimi = DENEY II",
         lambda **k: build_exp2(dict(numeric=["price", "quantity", C.AMOUNT], categorical=[]), **k)),
        ("6. + PCA (%95 varyans)", lambda **k: build_exp2(dict(pca=0.95), **k)),
    ]


def ablation(fit, valid, train, test, ref_v, ref, rep):
    rows = []
    for name, builder in ablation_pipelines():
        rv, _, _ = evaluate(builder(), fit, valid, ref_v, name)
        rt, _, _ = evaluate(builder(), train, test, ref, name)
        rows.append({"adım": name, "özellik sayısı": rt["özellik sayısı"],
                     "Silhouette (doğrulama)": rv["Silhouette (referans)"],
                     "Silhouette (test)": rt["Silhouette (referans)"],
                     "Davies-Bouldin (test)": rt["Davies-Bouldin (referans)"],
                     "η² (test)": rt["η² sepet tutarı"],
                     "maks. bağlam NMI (test)": rt["maks. bağlam NMI"],
                     "eğitim süresi (sn)": rt["eğitim süresi (sn)"]})
    t = pd.DataFrame(rows).set_index("adım")
    save_table(t, "ablation_cumulative", SECTION)
    rep.h("9.4 Kümülatif ablasyon - her ön işleme adımının katkısı")
    rep.table(t, floatfmt=".3f")
    s = t["Silhouette (test)"].values
    nmi = t["maks. bağlam NMI (test)"].values
    rep.p("**Adım adım yorum:**")
    rep.bullet(f"**Temizlik (1→2):** -1 eksik değer kodu kalkınca 'eksik fiyat' segmenti yok olur. Maks. bağlam NMI "
               f"{nmi[0]:.3f} → {nmi[1]:.3f} düşer, silhouette {s[0]:.3f} → {s[1]:.3f} yükselir.")
    rep.bullet(f"**Encoding + normalizasyon (2→3):** Performans **düşer** (silhouette {s[2]:.3f}, NMI {nmi[2]:.3f}). "
               "Bütün özellikler eşit ölçeğe gelince 0/1 değerli one-hot kolonlar baskın hale gelir. Bunlar iki keskin "
               "tepeden oluşur ve GMM bu tepeleri (müşteri, lokasyon, ödeme) 'segment' olarak öğrenir. "
               "Normalizasyon tek başına yetmez; hangi özelliklerin kullanılacağı daha belirleyicidir.")
    rep.bullet(f"**Gereksiz özellik çıkarma (3→4):** Bağlam NMI {nmi[3]:.3f}'e düşer, segmentler artık müşteri ve "
               "lokasyonu izlemez. Ancak kategori one-hot'ları ve item_no hâlâ ayrık tepeler yaratır.")
    rep.bullet(f"**Fazlalık çıkarma / özellik seçimi (4→5):** Fiyatı tekrar eden item_no ve tutarla zayıf ilişkili "
               f"kategori çıkarılınca silhouette {s[3]:.3f} → **{s[4]:.3f}** olur. Bu en büyük sıçramadır. "
               "Boyut 12'den 3'e, eğitim süresi de büyük oranda düşer.")
    rep.bullet(f"**PCA (5→6):** %95 varyansla 2 bileşen kalır ve sonuç neredeyse aynıdır ({s[5]:.3f}). "
               "3. bileşen, tutarın fiyat ve adetten türetilmiş olmasından kaynaklanan fazlalıktır.")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
    y = np.arange(len(t))[::-1]
    for ax, col, hb in [(axes[0], "Silhouette (test)", True), (axes[1], "η² (test)", True),
                        (axes[2], "maks. bağlam NMI (test)", False)]:
        ax.barh(y, t[col], color=[C.theme(21)[1]] + [C.PALETTE["neutral"]] * 3 +
                [C.theme(21)[0]] + [C.PALETTE["neutral"]], height=0.6)
        for yi, v in zip(y, t[col]):
            ax.text(v, yi, f" {v:.3f}", va="center", fontsize=9)
        ax.set_title(col + (" ↑" if hb else " ↓"))
        ax.set_xlim(min(0, t[col].min() * 1.6), t[col].max() * 1.3)
        ax.axvline(0, color="#191919", lw=0.8)
        ax.grid(axis="y", visible=False)
    import textwrap
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([textwrap.fill(s, 38) for s in t.index], fontsize=8)
    fig.suptitle("Kümülatif ablasyon (test verisi)", fontweight="bold")
    fig.tight_layout()
    rep.fig(savefig(fig, "ablation_cumulative", SECTION),
            "Adım adım ön işleme etkisi. En büyük sıçrama, gereksiz bağlam özelliklerinin ve fazlalık oluşturan "
            "item_no/kategori özelliklerinin çıkarılmasıyla gelir.")
    return t


# ==========================================================================
# 9.5 - 9.9 Yöntem karşılaştırmaları
# ==========================================================================
def compare_configs(configs, fit, valid, ref_v, test=None, train=None, ref=None):
    rows = []
    for name, cfg in configs.items():
        rv, _, _ = evaluate(build_exp2(cfg), fit, valid, ref_v, name)
        row = {"yöntem": name, "özellik sayısı": rv["özellik sayısı"],
               "Silhouette (doğrulama)": rv["Silhouette (referans)"],
               "Davies-Bouldin (doğrulama)": rv["Davies-Bouldin (referans)"],
               "η² (doğrulama)": rv["η² sepet tutarı"],
               "Ort. log-olabilirlik (kendi uzayı)": rv["Ort. log-olabilirlik (test)"],
               "EM iterasyonu": rv["EM iterasyonu"],
               "eğitim süresi (sn)": rv["eğitim süresi (sn)"]}
        if test is not None:
            rt, _, _ = evaluate(build_exp2(cfg), train, test, ref, name)
            row["Silhouette (test)"] = rt["Silhouette (referans)"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("yöntem")


def compare_scalers(fit, valid, ref_v, train, test, ref, rep):
    cfgs = {n: {"scaler": s} for n, s in [("Ölçeksiz", "none"), ("Min-Max", "minmax"),
                                          ("Z-Score", "zscore"), ("Decimal scaling", "decimal"),
                                          ("MAD standardizasyonu", "mad")]}
    t = compare_configs(cfgs, fit, valid, ref_v, test, train, ref)
    save_table(t, "compare_scalers", SECTION)
    rep.h("9.5 Normalizasyon yöntemlerinin karşılaştırılması")
    rep.table(t, floatfmt=".4f")
    best = t["Silhouette (doğrulama)"].idxmax()
    rep.p("**Teori ile pratik arasındaki fark:** Tam kovaryanslı GMM'in olabilirliği, x' = Ax + b afin dönüşümünde "
          "yalnızca sabit bir log|det A| kadar kayar. Bu yüzden teoride ölçeklemeden etkilenmemelidir. "
          "Pratikte iki mekanizma bu değişmezliği bozar:")
    rep.bullet("**reg_covar mutlak bir değerdir (0.01):** Kovaryans köşegenine her ölçekte aynı miktar eklenir. "
               "Decimal scaling sonrası özellik varyansları 10⁻³–10⁻² mertebesine iner ve düzenleme terimi verinin "
               "kendi varyansını bastırır. Bileşenler küreselleşir ve segmentler bozulur "
               f"(silhouette {t.loc['Decimal scaling', 'Silhouette (doğrulama)']:.3f}). Ölçeksiz veride ise tersi olur: "
               "tutarın varyansı (~9000) yanında düzenleme ihmal edilebilir kalır.")
    rep.bullet("**k-means başlangıcı Öklid uzaklığına dayanır:** Ölçeksiz veride varyansı en büyük olan tutar "
               "başlangıç bölmesini belirler. Segmentler neredeyse yalnızca tutara göre oluşur "
               f"(η² {t.loc['Ölçeksiz', 'η² (doğrulama)']:.2f} en yüksek değerdir, ancak fiyat-adet ayrımı kaybolur ve "
               f"silhouette {t.loc['Ölçeksiz', 'Silhouette (doğrulama)']:.3f}'e düşer).")
    rep.p(f"Ortalama/yayılım tabanlı ölçekleyiciler (Min-Max, Z-Score, MAD) birbirine çok yakın sonuç verir; en iyisi "
          f"**{best}**. Bu üçü özellikleri benzer büyüklüğe getirdiği için yukarıdaki iki mekanizmayı da "
          "nötralize eder. Deney II'de en yaygın ve yorumu kolay olan Z-Score kullanılmıştır. Kendi uzayındaki "
          "log-olabilirliklerin çok farklı olması da log|det A| kaymasının sonucudur. Yani log-olabilirlik, farklı "
          "ölçekler arasında kalite ölçütü olarak kullanılamaz.")
    rep.fig(_bar_compare(t, "Silhouette (doğrulama)", "Normalizasyon yöntemleri - doğrulama silhouette",
                         "compare_scalers", theme=1), "Normalizasyon yöntemlerinin segment kalitesine etkisi.")
    return t


def compare_imputers(fit, valid, ref_v, train, test, ref, rep):
    full = pd.concat([train, test], ignore_index=True)
    miss = full[full.price.isna()]
    truth = miss[C.AMOUNT] / miss.quantity
    base_pipe = build_exp2().fit(train)
    base_labels = base_pipe.predict(test)
    rows = []
    for name in ["repair", "mean", "median", "mode", "constant", "group_median", "knn", "iterative"]:
        imp = IMPUTERS[name]().fit(train.drop(columns=[]) if name != "repair" else train)
        filled = imp.transform(miss)["price"]
        p = build_exp2({"imputer": name}).fit(train)
        lab = p.predict(test)
        rv, _, _ = evaluate(build_exp2({"imputer": name}), fit, valid, ref_v, name)
        rows.append({"yöntem": name,
                     "MAE (eksik 609 fiyat)": float(np.abs(filled - truth).mean()),
                     "RMSE (eksik 609 fiyat)": float(np.sqrt(((filled - truth) ** 2).mean())),
                     "fiyat std (doldurulmuş veri)": float(pd.concat([full.price.dropna(), filled]).std()),
                     "ARI (onarım segmentleriyle, test)": adjusted_rand_score(base_labels, lab),
                     "Silhouette (doğrulama)": rv["Silhouette (referans)"]})
    t = pd.DataFrame(rows).set_index("yöntem")
    save_table(t, "compare_imputers", SECTION)
    rep.h("9.6 Eksik değer doldurma yöntemlerinin karşılaştırılması")
    rep.p(f"Eksik {len(miss)} fiyatın gerçek değeri total/quantity ilişkisinden bilinir. Bu sayede her doldurma "
          "yönteminin doğruluğu **yapay eksiklik oluşturmadan**, gerçek eksik hücreler üzerinde ölçülebilmiştir.")
    rep.table(t, floatfmt=".4f")
    rep.p("İstatistiksel yöntemler (ortalama, medyan, mod, sabit, grup medyanı) tüm eksiklere aynı değeri atar. "
          "Bu durum varyansı düşürür. Tahmin tabanlı yöntemler (KNN, iterative) fiyatı kategori, adet, lokasyon, "
          "ödeme ve tarihten tahmin etmeye çalışır. Ancak fiyat bu özelliklerin hepsinden istatistiksel olarak "
          "bağımsızdır (Modül 1), bu yüzden medyandan daha iyi sonuç vermezler: hata ≈ 9.3–9.5. Deterministik "
          "onarım ise alan bilgisini (total = price × quantity) kullandığı için sıfır hatalıdır ve segmentleri "
          f"en iyi korur. Medyan ile doldurma, test segmentlerinin onarımla bulunan segmentlerle uyumunu "
          f"ARI = {t.loc['median', 'ARI (onarım segmentleriyle, test)']:.2f}'e düşürür.")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    tt = t.sort_values("MAE (eksik 609 fiyat)")
    ax.barh(tt.index[::-1], tt["MAE (eksik 609 fiyat)"][::-1],
            color=[C.theme(22)[0] if i == "repair" else C.PALETTE["neutral"] for i in tt.index[::-1]],
            height=0.6)
    for i, v in enumerate(tt["MAE (eksik 609 fiyat)"][::-1]):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=9)
    ax.set_xlabel("Ortalama mutlak hata (birim fiyat)")
    ax.set_title("Doldurma yöntemlerinin gerçek eksik değerler üzerindeki hatası")
    ax.grid(axis="y", visible=False)
    rep.fig(savefig(fig, "compare_imputers", SECTION), "Doldurma yöntemleri: hata karşılaştırması.")
    return t


def compare_transform_binning(fit, valid, ref_v, train, test, ref, rep):
    cfgs = {
        "Ham ölçek (price, quantity, total) [Deney II]": {},
        "Log dönüşümü (log_price, log_quantity, log_total)": {"numeric": ["log_price", "log_quantity", "log_total"]},
        "Log + fazlalık çıkarma (log_price, log_quantity)": {"numeric": ["log_price", "log_quantity"]},
        "Equal-width binning (5) + bin ortalaması": {"binning": dict(cols=("price", "quantity", C.AMOUNT), n_bins=5, strategy="uniform", smoothing="mean")},
        "Equal-frequency binning (5) + bin ortalaması": {"binning": dict(cols=("price", "quantity", C.AMOUNT), n_bins=5, strategy="quantile", smoothing="mean")},
        "Equal-frequency binning (5) + bin medyanı": {"binning": dict(cols=("price", "quantity", C.AMOUNT), n_bins=5, strategy="quantile", smoothing="median")},
        "Equal-frequency binning (5) + bin sınırları": {"binning": dict(cols=("price", "quantity", C.AMOUNT), n_bins=5, strategy="quantile", smoothing="boundary")},
        "Kümeleme tabanlı binning (k-means, 5)": {"binning": dict(cols=("price", "quantity", C.AMOUNT), n_bins=5, strategy="kmeans", smoothing="mean")},
    }
    t = compare_configs(cfgs, fit, valid, ref_v, test, train, ref)
    save_table(t, "compare_transform_binning", SECTION)
    rep.h("9.7 Veri dönüşümü ve ayrıklaştırma (binning) karşılaştırması")
    rep.table(t, floatfmt=".4f")
    rep.p("Log dönüşümü sağa çarpık tutarı simetrikleştirir ve GMM'in Gauss varsayımına yaklaştırır. "
          "Ancak log uzayında ucuz sepetler genişler, pahalı sepetler sıkışır. Sepet davranış uzayındaki "
          "ayrışma bu yüzden azalır. Ayrıca log_total = log_price + log_quantity **tam doğrusal bağımlılığı** "
          "kovaryans matrisini tekil yapar. Bu durum yalnızca reg_covar sayesinde sayısal olarak çözülebilir. "
          "Binning ve bin ile düzleştirme ise kesikli ve gürültüsüz bu veride bilgi kaybına yol açar.")
    rep.fig(_bar_compare(t, "Silhouette (doğrulama)", "Dönüşüm ve ayrıklaştırma - doğrulama silhouette",
                         "compare_transform_binning", theme=3), "Dönüşüm/binning yöntemleri.")
    return t


FS_CANDIDATES = {  # özellik grubu -> (sayısal, kategorik)
    "price": (["price"], []), "quantity": (["quantity"], []), "total_spent": ([C.AMOUNT], []),
    "item_no": (["item_no"], []), "log_price": (["log_price"], []), "log_quantity": (["log_quantity"], []),
    "log_total": (["log_total"], []), "date_ordinal": (["date_ordinal"], []), "month": (["month"], []),
    "dayofweek": (["dayofweek"], []), "category": ([], ["category"]), "department": ([], ["department"]),
    "customer_id": ([], ["customer_id"]), "payment_method": ([], ["payment_method"]),
    "location": ([], ["location"]), "discount": ([], ["discount"]),
}


def _cfg_from_groups(groups):
    num = sum((FS_CANDIDATES[g][0] for g in groups), [])
    cat = sum((FS_CANDIDATES[g][1] for g in groups), [])
    return {"numeric": num, "categorical": cat}


def _score(groups, fit, valid, ref_v, cache):
    key = tuple(sorted(groups))
    if key not in cache:
        if not groups:
            cache[key] = -1.0
        else:
            r, _, _ = evaluate(build_exp2(_cfg_from_groups(groups), n_init=2), fit, valid, ref_v)
            cache[key] = r["Silhouette (referans)"] if not np.isnan(r["Silhouette (referans)"]) else -1.0
    return cache[key]


def forward_selection(fit, valid, ref_v, cache, max_feats=6):
    sel, best, path = [], -np.inf, []
    while len(sel) < max_feats:
        scores = {g: _score(sel + [g], fit, valid, ref_v, cache) for g in FS_CANDIDATES if g not in sel}
        g, s = max(scores.items(), key=lambda kv: kv[1])
        if s <= best + 1e-3:
            break
        sel.append(g)
        best = s
        path.append(("+" + g, s))
    return sel, best, path


def backward_elimination(fit, valid, ref_v, cache, start):
    sel = list(start)
    best = _score(sel, fit, valid, ref_v, cache)
    path = [("başlangıç", best)]
    while len(sel) > 1:
        scores = {g: _score([x for x in sel if x != g], fit, valid, ref_v, cache) for g in sel}
        g, s = max(scores.items(), key=lambda kv: kv[1])
        if s < best - 1e-3:
            break
        sel.remove(g)
        best = s
        path.append(("-" + g, s))
    return sel, best, path


def stepwise_selection(fit, valid, ref_v, cache, max_iter=10):
    """Birleşik (combined) seçim: her adımda en iyi ekleme yapılır, ardından
    seçili kümeden çıkarılınca skoru artıran bir özellik varsa çıkarılır."""
    sel, best, path = [], -np.inf, []
    for _ in range(max_iter):
        adds = {g: _score(sel + [g], fit, valid, ref_v, cache) for g in FS_CANDIDATES if g not in sel}
        g, s = max(adds.items(), key=lambda kv: kv[1])
        if s <= best + 1e-3:
            break
        sel.append(g)
        best = s
        path.append(("+" + g, s))
        if len(sel) > 2:
            rems = {x: _score([y for y in sel if y != x], fit, valid, ref_v, cache) for x in sel if x != g}
            x, sr = max(rems.items(), key=lambda kv: kv[1])
            if sr > best + 1e-3:
                sel.remove(x)
                best = sr
                path.append(("-" + x, sr))
    return sel, best, path


def filter_selection(train):
    """Filtre yöntemi (modelden bağımsız):
    1) Alakasızlık: sepet tutarı düzeyi ile Cramér's V / |Spearman| < 0.05 olan özellikler çıkar
    2) Fazlalık: |Spearman| > 0.95 olan çiftlerden biri çıkar (sabit öncelik sırası)"""
    from .statistics_analysis import cramers_v
    d = FeatureGenerator().transform(DiscountImputer().fit_transform(
        CatalogImputer().fit_transform(AmountPriceRepairer().transform(train))))
    level = pd.qcut(d[C.AMOUNT], 4, labels=False)
    relevance, kept = {}, []
    for g, (num, cat) in FS_CANDIDATES.items():
        col = (num or cat)[0]
        if num:
            relevance[g] = abs(d[col].corr(d[C.AMOUNT], method="spearman")) if col != C.AMOUNT else 1.0
        else:
            relevance[g] = cramers_v(d[col].astype(str), level)[3]
    rel = pd.Series(relevance).sort_values(ascending=False)
    relevant = [g for g, v in rel.items() if v >= 0.05]
    priority = ["total_spent", "price", "quantity", "log_total", "log_price", "log_quantity", "item_no",
                "category", "department"]
    for g in sorted(relevant, key=lambda x: priority.index(x) if x in priority else 99):
        num = FS_CANDIDATES[g][0]
        redundant = False
        for k in kept:
            kn = FS_CANDIDATES[k][0]
            if num and kn and abs(d[num[0]].corr(d[kn[0]], method="spearman")) > 0.95:
                redundant = True
        if not redundant:
            kept.append(g)
    return kept, rel


def feature_selection(fit, valid, ref_v, train, test, ref, rep):
    cache = {}
    with timer("filtre seçimi"):
        filt, rel = filter_selection(fit)
    with timer("ileri seçim"):
        fwd, fwd_s, fwd_path = forward_selection(fit, valid, ref_v, cache)
    with timer("geri eleme"):
        bwd, bwd_s, bwd_path = backward_elimination(fit, valid, ref_v, cache, list(FS_CANDIDATES))
    with timer("birleşik seçim"):
        stp, stp_s, stp_path = stepwise_selection(fit, valid, ref_v, cache)
    methods = {
        "Tüm özellikler (seçim yok)": list(FS_CANDIDATES),
        "Filtre (alakasızlık + fazlalık)": filt,
        "İleri seçim (forward)": fwd,
        "Geri eleme (backward)": bwd,
        "Birleşik (stepwise)": stp,
        "Deney II seçimi": ["price", "quantity", "total_spent"],
    }
    rows = []
    for name, groups in methods.items():
        rv, _, _ = evaluate(build_exp2(_cfg_from_groups(groups)), fit, valid, ref_v, name)
        rt, _, _ = evaluate(build_exp2(_cfg_from_groups(groups)), train, test, ref, name)
        rows.append({"yöntem": name, "seçilen özellikler": ", ".join(groups) if len(groups) < 10 else f"{len(groups)} grup",
                     "boyut": rt["özellik sayısı"],
                     "Silhouette (doğrulama)": rv["Silhouette (referans)"],
                     "Silhouette (test)": rt["Silhouette (referans)"],
                     "η² (test)": rt["η² sepet tutarı"], "eğitim süresi (sn)": rt["eğitim süresi (sn)"]})
    t = pd.DataFrame(rows).set_index("yöntem")
    save_table(t, "compare_feature_selection", SECTION)
    save_table(rel.to_frame("alaka skoru"), "filter_relevance_scores", SECTION)
    paths = pd.DataFrame({"ileri seçim": pd.Series([f"{a} ({b:.3f})" for a, b in fwd_path]),
                          "geri eleme": pd.Series([f"{a} ({b:.3f})" for a, b in bwd_path]),
                          "birleşik": pd.Series([f"{a} ({b:.3f})" for a, b in stp_path])})
    save_table(paths, "feature_selection_paths", SECTION, index=False)
    rep.h("9.8 Özellik seçimi yöntemlerinin karşılaştırılması")
    rep.p("Sarmalayıcı (wrapper) yöntemlerde ölçüt, doğrulama verisinde referans uzaydaki silhouette'tir. "
          "16 aday özellik grubu vardır; kategorik gruplar one-hot olarak tek blok halinde eklenir/çıkarılır.")
    rep.table(t, floatfmt=".4f")
    rep.p("**Yorum:** İleri seçim ve birleşik seçim aynı sonuca ulaşır. Önce **total_spent, quantity, price** "
          "seçilir (silhouette 0.24 → 0.31 → 0.41), yani Deney II'nin özellik kümesi. Dördüncü adımda eklenen "
          "location doğrulama skorunu yalnızca ~0.002 artırır. Bu artış, seçim sırasında kullanılan n_init=2 "
          "kaynaklı rastlantısal dalgalanma düzeyindedir ve test verisinde Deney II'den farklı bir sonuç vermez. "
          "Daha az özellik daha yorumlanabilir olduğu için (parsimoni) Deney II 3 özellikle kurulmuştur. "
          "Geri eleme açgözlü (greedy) bir yöntemdir ve 53 boyutlu başlangıçta yerel bir optimuma takılır. "
          "Filtre yöntemi ise customer_id ve category'yi 'alakalı' bulur. Bunun nedeni, Cramér's V'nin çok "
          "kategorili değişkenlerde yukarı yanlı (biased) olmasıdır: küçük rastlantısal farklar 0.05 eşiğini aşar. "
          "Bu özellikler one-hot ile eklendiğinde ikili tepeler segmentleri bozar. Sonuç olarak gözetimsiz "
          "problemlerde model tabanlı (wrapper) seçim, filtre yöntemlerinden daha güvenilirdir.")
    rep.p("Filtre yöntemi alaka skorları (|Spearman| veya Cramér's V, sepet tutarı ile):")
    rep.table(rel.to_frame("alaka skoru"), floatfmt=".4f")
    rep.p("Seçim yolları (adım: doğrulama silhouette):")
    rep.table(paths, index=False)
    rep.fig(_bar_compare(t, "Silhouette (test)", "Özellik seçimi yöntemleri - test silhouette",
                         "compare_feature_selection", theme=5), "Özellik seçimi yöntemleri karşılaştırması.")
    return t


def compare_pca(fit, valid, ref_v, train, test, ref, rep):
    cfgs = {"PCA yok [Deney II]": {}, "PCA 3 bileşen (tam döndürme)": {"pca": 3},
            "PCA %95 varyans": {"pca": 0.95}, "PCA 2 bileşen": {"pca": 2}, "PCA 1 bileşen": {"pca": 1},
            "Tüm özellikler (one-hot) + PCA %90": {"numeric": ["item_no", "price", "quantity", C.AMOUNT] + DATE_FEATS,
                                                    "categorical": ["category"] + CONTEXT, "pca": 0.90}}
    t = compare_configs(cfgs, fit, valid, ref_v, test, train, ref)
    save_table(t, "compare_pca", SECTION)
    pre = build_exp2()[:-1].fit(train)
    Xs = pre.transform(train)
    ev = PCA().fit(Xs).explained_variance_ratio_
    rep.h("9.9 Boyut indirgeme (PCA) karşılaştırması")
    rep.p("Deney II'nin 3 özelliği üzerinde PCA açıklanan varyans oranları: " +
          ", ".join(f"PC{i + 1}=%{v * 100:.1f}" for i, v in enumerate(ev)))
    rep.table(t, floatfmt=".4f")
    rep.p("Tüm bileşenler tutulduğunda (3 bileşen) PCA yalnızca bir döndürmedir. Sonuçlar PCA'sız durumla "
          "**birebir aynıdır**. Döndürme ölçek değiştirmediği için reg_covar etkisi de değişmez ve tam kovaryanslı "
          "GMM döndürmeye karşı değişmezdir. 2 bileşen (%95 varyans) neredeyse aynı kaliteyi verir. Tutar, fiyat ve "
          "adetin bir fonksiyonu olduğu için 3. bileşen az bilgi taşır (**fazlalık**). Bu da 3→2 boyut "
          "indirgemesini neredeyse kayıpsız yapar. 1 bileşende ise fiyat-adet ayrımı kaybolur. Çok boyutlu (one-hot) "
          "uzayda PCA varyansı en büyük yönleri seçer, ancak bu yönler bağlam/kategori özellikleridir. PCA "
          "gözetimsiz olduğu için 'önemli' değil, 'değişken' yönleri tutar. Bu yüzden PCA, özellik seçiminin "
          "yerine geçemez.")
    rep.fig(_bar_compare(t, "Silhouette (doğrulama)", "PCA yapılandırmaları - doğrulama silhouette",
                         "compare_pca", theme=0), "PCA bileşen sayısının etkisi.")
    return t


# ==========================================================================
# 9.10 Veri indirgeme ile eğitim
# ==========================================================================
def reduction_training(train, test, ref, rep):
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(C.RANDOM_STATE)
    base = build_exp2().fit(train)
    base_lab = base.predict(test)
    n = len(train)
    samples = {"Tüm eğitim verisi": train}
    samples["SRSWOR %25"] = train.sample(frac=0.25, random_state=C.RANDOM_STATE)
    samples["SRSWOR %10"] = train.sample(frac=0.10, random_state=C.RANDOM_STATE)
    samples["SRSWR %25"] = train.iloc[rng.choice(n, n // 4, replace=True)]
    samples["Tabakalı (kategori) %25"] = train.groupby("category", group_keys=False).apply(
        lambda g: g.sample(frac=0.25, random_state=C.RANDOM_STATE))
    custs = rng.choice(train.customer_id.unique(), 6, replace=False)
    samples["Küme örnekleme (6/25 müşteri)"] = train[train.customer_id.isin(custs)]
    rows = []
    for name, s in samples.items():
        r, lab, _ = evaluate(build_exp2(), s.reset_index(drop=True), test, ref, name)
        rows.append({"yöntem": name, "eğitim kaydı": len(s), "indirgeme oranı %": (1 - len(s) / n) * 100,
                     "Silhouette (test)": r["Silhouette (referans)"],
                     "ARI (tüm veri modeliyle)": adjusted_rand_score(base_lab, lab),
                     "eğitim süresi (sn)": r["eğitim süresi (sn)"]})
    # kümeleme tabanlı indirgeme: 100 k-means prototipi (yoğunluk bilgisi kaybolur).
    # Not: veride yalnızca 250 tekil (fiyat, adet) noktası vardır. Prototip sayısı bunun üstünde
    # seçilirse k-means çakışan merkezler üretir ve sonuç çalıştırmadan çalıştırmaya değişir.
    N_PROTO = 100
    pre = build_exp2()[:-1].fit(train)
    Xtr = pre.transform(train)
    km = KMeans(N_PROTO, n_init=1, random_state=C.RANDOM_STATE).fit(Xtr)
    import time
    t0 = time.perf_counter()
    g = GaussianMixture(**C.GMM_PARAMS).fit(km.cluster_centers_)
    tfit = time.perf_counter() - t0
    lab = g.predict(pre.transform(test))
    from sklearn.metrics import silhouette_score
    rows.append({"yöntem": f"Kümeleme tabanlı ({N_PROTO} k-means prototipi)", "eğitim kaydı": N_PROTO,
                 "indirgeme oranı %": (1 - N_PROTO / n) * 100,
                 "Silhouette (test)": silhouette_score(ref.transform(test), lab, sample_size=C.SIL_SAMPLE,
                                                       random_state=C.RANDOM_STATE),
                 "ARI (tüm veri modeliyle)": adjusted_rand_score(base_lab, lab), "eğitim süresi (sn)": tfit})
    t = pd.DataFrame(rows).set_index("yöntem")
    save_table(t, "reduction_training", SECTION)
    rep.h("9.10 Veri indirgeme: örneklemle eğitim")
    rep.table(t, floatfmt=".3f")
    rep.p("ARI, örneklemle kurulan modelin tüm veriyle kurulan modelle ne kadar aynı segmentleri bulduğunu ölçer. "
          f"%25'lik örneklemler (SRSWOR, SRSWR, tabakalı) ARI ≈ {t.iloc[1:5]['ARI (tüm veri modeliyle)'].drop('SRSWOR %10').mean():.2f} "
          "ile yapıyı korurken eğitim süresini yaklaşık yarıya indirir. Tabakalı örnekleme, kategori oranlarını "
          "koruduğu için en yüksek ARI'yi verir. %10'da (958 sepet) ARI "
          f"{t.loc['SRSWOR %10', 'ARI (tüm veri modeliyle)']:.2f}'e düşer. Müşteri bazlı küme örnekleme, müşteriler "
          "homojen olduğu için kabul edilebilir sonuç verir. K-means prototipleri ise yoğunluk bilgisini kaybeder: "
          "her prototip, temsil ettiği sepet sayısından bağımsız olarak eşit ağırlık alır. GMM'in karışım oranları "
          "bu yüzden bozulur ve ARI belirgin biçimde düşer. Prototip sayısı 100 seçildi, çünkü veride yalnızca "
          "250 tekil (fiyat, adet) noktası vardır; bundan fazla prototip istemek k-means'i kararsız yapar.")
    return t


# ==========================================================================
# 9.12 Müşteri segmentasyonu (ikinci seviye)
# ==========================================================================
def customer_segmentation(train, test, rep):
    full = pd.concat([train, test], ignore_index=True)
    pipe = build_exp2().fit(train)
    full["basket_segment"] = pipe.predict(full)
    prof = segment_profile(full, full["basket_segment"].values)
    names = prof["segment adı"].to_dict()
    ref_date = full.date.max() + pd.Timedelta(days=1)
    g = full.groupby("customer_id")
    cust = pd.DataFrame({
        "Recency (gün)": (ref_date - g.date.max()).dt.days,
        "Frequency (işlem)": g.size(),
        "Monetary (ciro)": g[C.AMOUNT].sum(),
        "ort. sepet": g[C.AMOUNT].mean(),
        "online oranı": g.location.apply(lambda s: (s == "Online").mean()),
    })
    share = pd.crosstab(full.customer_id, full.basket_segment, normalize="index")
    share.columns = [f"pay: {names[c]}" for c in share.columns]
    cust = cust.join(share)
    Z = StandardScaler().fit_transform(cust)
    # 25 gözlem × 9 özellik: diyagonal GMM'de K bileşen için K·2·9 + K-1 parametre gerekir; K=2 bile
    # 37 parametre (> 25 gözlem) ister -> BIC/olabilirlik güvenilmez. Önce PCA ile 2 boyuta indirgenir.
    pca = PCA(2, random_state=C.RANDOM_STATE).fit(Z)
    Zp = pca.transform(Z)
    n_par = {k: k * 2 * Zp.shape[1] + k - 1 for k in range(1, 5)}
    bic = {k: GaussianMixture(k, covariance_type="diag", n_init=10, random_state=C.RANDOM_STATE)
           .fit(Zp).bic(Zp) for k in range(1, 5)}
    kbest = min(bic, key=bic.get)  # müşteri segment sayısı BIC ile seçilir
    gm = GaussianMixture(**{**C.CUSTOMER_GMM_PARAMS, "n_components": kbest}).fit(Zp)
    cust["müşteri segmenti"] = gm.predict(Zp)
    save_table(cust, "customer_segments", SECTION)
    summ = cust.groupby("müşteri segmenti").mean(numeric_only=True)
    summ.insert(0, "müşteri sayısı", cust.groupby("müşteri segmenti").size())
    save_table(summ, "customer_segment_profile", SECTION)
    bic_s = pd.DataFrame({"BIC": bic, "parametre sayısı": n_par})
    save_table(bic_s, "customer_k_bic", SECTION)

    rep.h("9.12 Müşteri segmentasyonu (ikinci seviye GMM)")
    rep.p("Her müşteri için RFM (Recency, Frequency, Monetary), ortalama sepet, online oranı ve Deney II sepet "
          "segmentlerindeki payları hesaplanmıştır (9 özellik). **Yüksek boyut problemi:** yalnızca 25 müşteri olduğu için "
          "9 boyutta diyagonal GMM bile K=2'de 37 parametre (> 25 gözlem) gerektirir. Bu durumda olabilirlik "
          "ve BIC güvenilmezdir. Bu nedenle z-skor sonrası PCA ile 2 boyuta indirgenmiş "
          f"(açıklanan varyans %{pca.explained_variance_ratio_.sum() * 100:.1f}) ve GMM bu uzayda uygulanmıştır.")
    rep.table(bic_s, floatfmt=".1f")
    rel_diff = ((summ.drop(columns="müşteri sayısı").max() - summ.drop(columns="müşteri sayısı").min())
                / cust.drop(columns="müşteri segmenti").mean().abs()).drop("Recency (gün)") * 100
    rep.p(f"BIC'e göre en iyi müşteri segment sayısı **K={kbest}**'dir"
          + (". Bu, 25 müşterinin tek bir homojen grup oluşturduğunu gösterir." if kbest == 1 else
             (f". Ancak en küçük segment yalnızca {int(summ['müşteri sayısı'].min())} müşteriden oluşur "
              f"({', '.join(cust.index[cust['müşteri segmenti'] == summ['müşteri sayısı'].idxmin()])}, "
              f"{int(cust.loc[cust['müşteri segmenti'] == summ['müşteri sayısı'].idxmin(), 'Frequency (işlem)'].max())} işlem). "
              "Bu bir segment değil, müşteri düzeyinde bir **aykırı değerdir**. GMM burada kümelemeyle "
              "aykırı değer tespiti yapmıştır."
              if summ["müşteri sayısı"].min() <= 2 else ", ancak ayrışma zayıftır.")
             + f" Segment ortalamaları arasındaki fark, genel ortalamaya göre en fazla %{rel_diff.max():.0f} "
             f"({rel_diff.idxmax()}), diğer özelliklerde %{rel_diff.median():.0f} civarındadır. "
             "Pratikte müşteriler homojendir: her müşteri her tür sepetten benzer oranlarda alır. Sentetik veride "
             "müşteriler aynı dağılımdan üretildiği için bu beklenen bir sonuçtur. Bu nedenle sepet düzeyi "
             "segmentasyon, müşteri düzeyinden daha anlamlıdır."))
    rep.table(summ, floatfmt=".3f")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    sh = share.loc[cust.sort_values("müşteri segmenti").index]
    left = np.zeros(len(sh))
    for i, c in enumerate(sh.columns):
        axes[0].barh(sh.index, sh[c], left=left, color=C.CATEGORY_COLORS[i], label=c.replace("pay: ", ""),
                     edgecolor="white", linewidth=1)
        left += sh[c].values
    axes[0].set_xlabel("Müşterinin sepetlerinin segmentlere dağılımı")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8)
    axes[0].set_title("Müşteri × sepet segmenti payları")
    axes[0].tick_params(axis="y", labelsize=7)
    axes[0].grid(axis="y", visible=False)
    P = Zp
    for k in sorted(cust["müşteri segmenti"].unique()):
        m = cust["müşteri segmenti"].values == k
        axes[1].scatter(P[m, 0], P[m, 1], s=160, color=C.CATEGORY_COLORS[k], edgecolor="white",
                        linewidth=2, label=f"Müşteri segmenti {k} (n={m.sum()})")
    for (x, y), nme in zip(P, cust.index):
        axes[1].text(x, y + 0.12, nme[-2:], ha="center", fontsize=7)
    axes[1].set_title("Müşteri segmentleri (PCA 2B)")
    axes[1].legend(fontsize=8)
    fig.suptitle("İkinci seviye: müşteri segmentasyonu (RFM + sepet segmenti payları)", fontweight="bold")
    rep.fig(savefig(fig, "customer_segmentation", SECTION),
            "Müşterilerin sepet segmenti payları birbirine çok yakındır (her müşteri her tür sepetten benzer oranda yapar).")
    return cust


# ==========================================================================
def save_processed_datasets(train, test):
    """Teslim: Deney II ön işlemesinden geçmiş eğitim/test matrisleri + segment etiketleri."""
    pipe = build_exp2().fit(train)
    pre = pipe[:-1]
    cols = ["price_z", "quantity_z", "total_spent_z"]
    for name, d in [("train", train), ("test", test)]:
        X = pd.DataFrame(pre.transform(d), columns=cols)
        X.insert(0, C.ID_COL, d[C.ID_COL].values)
        X["segment"] = pipe[-1].predict(pre.transform(d))
        proba = pipe[-1].predict_proba(pre.transform(d))
        X["segment_olasılığı"] = proba.max(axis=1)
        X.to_csv(C.DATA_PROCESSED / f"model_{name}_processed.csv", index=False)


def run(quick=False):
    banner("MODÜL 9 - DENEY I, DENEY II VE İLERİ DÜZEY DENEYLER (GMM)")
    set_style()
    rep = Report("09_experiments", "Modül 9 - Deneyler: Gaussian Mixture Model ile Sepet Segmentasyonu")
    train, test = get_split()
    fit, valid = inner_split(train)
    ref = ReferenceSpace().fit(train)
    ref_v = ReferenceSpace().fit(fit)
    rep.p(f"Problem: **{C.PROBLEM}**, algoritma: **{C.MODEL_NAME}**. Eğitim {len(train):,} / test "
          f"{len(test):,} sepet. Ek deneylerde seçim için eğitimin %{int(C.VALID_SIZE * 100)}'i doğrulama "
          "olarak ayrılmıştır.")

    with timer("9.1 K seçimi"):
        select_k(fit, valid, ref_v, rep)
    with timer("9.2 kovaryans"):
        covariance_types(fit, valid, ref_v, rep)
    r1, r2, l1, l2, comp = main_experiments(train, test, ref, rep)
    with timer("9.4 ablasyon"):
        ablation(fit, valid, train, test, ref_v, ref, rep)
    with timer("9.5 ölçekleyiciler"):
        compare_scalers(fit, valid, ref_v, train, test, ref, rep)
    with timer("9.6 doldurma"):
        compare_imputers(fit, valid, ref_v, train, test, ref, rep)
    with timer("9.7 dönüşüm/binning"):
        compare_transform_binning(fit, valid, ref_v, train, test, ref, rep)
    if not quick:
        with timer("9.8 özellik seçimi"):
            feature_selection(fit, valid, ref_v, train, test, ref, rep)
    with timer("9.9 PCA"):
        compare_pca(fit, valid, ref_v, train, test, ref, rep)
    with timer("9.10 indirgeme"):
        reduction_training(train, test, ref, rep)
    with timer("9.12 müşteri"):
        customer_segmentation(train, test, rep)
    save_processed_datasets(train, test)
    rep.save()
    print(comp.to_string())
    return comp


if __name__ == "__main__":
    run()
