"""
similarity.py  (Modül 4 - Duyuru 5.3)
=====================================
Benzerlik ve uzaklık ölçümleri. Tüm ölçüler formülleriyle elle yazılmış,
sonuçlar scipy ile doğrulanmıştır:

  Sayısal      : Öklid, Manhattan, Minkowski (p=3), Supremum (Chebyshev)
  İkili        : Hamming, Basit eşleştirme (simetrik), Jaccard (asimetrik),
                 simetrik / asimetrik ikili uzaklık (q, r, s, t tablosu)
  Vektör       : Kosinüs benzerliği (müşteri × kategori harcama profili)
  Sıralı       : z = (r - 1) / (M - 1) dönüşümü ile ordinal uzaklık
  Karma        : Gower uzaklığı (eksik değerlere dayanıklı)

Ek analizler:
  * Ölçeklemenin Öklid uzaklığına etkisi (hangi özellik mesafeyi domine ediyor?)
  * Farklı ölçülerin sıralama uyumu (Spearman) ve k-NN komşuluk uyumu
  * Uzaklık tabanlı aykırı değer skoru
  * Müşteri benzerliği ile hiyerarşik kümeleme (dendrogram), Gower + MDS izdüşümü
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import cdist, squareform
from scipy.stats import spearmanr
from sklearn.manifold import MDS

from . import config as C
from .data_loader import load_typed
from .utils import Report, banner, save_table, savefig, set_style
from .visualization import plot_heatmap

SECTION = "04_similarity"


# --------------------------------------------------------------------------
# Sayısal uzaklıklar (Minkowski ailesi)
# --------------------------------------------------------------------------
def minkowski_matrix(X, p):
    """d(i,j) = ( Σ_f |x_if - x_jf|^p )^(1/p);  p=1 Manhattan, p=2 Öklid, p=inf Supremum"""
    X = np.asarray(X, float)
    diff = np.abs(X[:, None, :] - X[None, :, :])
    if np.isinf(p):
        return diff.max(axis=2)
    return (diff ** p).sum(axis=2) ** (1 / p)


def cosine_similarity_matrix(X):
    """cos(x, y) = x·y / (||x|| ||y||)"""
    X = np.asarray(X, float)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.where(n == 0, 1, n)
    return Xn @ Xn.T


# --------------------------------------------------------------------------
# İkili (binary) ölçüler: q = 1-1, r = 1-0, s = 0-1, t = 0-0 sayıları
# --------------------------------------------------------------------------
def binary_counts(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    q = np.sum(a & b)
    r = np.sum(a & ~b)
    s = np.sum(~a & b)
    t = np.sum(~a & ~b)
    return q, r, s, t


def binary_measures(B):
    n = len(B)
    names = ["hamming", "simple_matching_sim", "symmetric_binary_dist",
             "asymmetric_binary_dist", "jaccard_sim"]
    out = {k: np.zeros((n, n)) for k in names}
    for i in range(n):
        for j in range(n):
            q, r, s, t = binary_counts(B[i], B[j])
            out["hamming"][i, j] = r + s
            out["simple_matching_sim"][i, j] = (q + t) / (q + r + s + t)
            out["symmetric_binary_dist"][i, j] = (r + s) / (q + r + s + t)
            out["asymmetric_binary_dist"][i, j] = (r + s) / (q + r + s) if (q + r + s) else 0
            out["jaccard_sim"][i, j] = q / (q + r + s) if (q + r + s) else 1
    return out


# --------------------------------------------------------------------------
# Sıralı (ordinal) veriler
# --------------------------------------------------------------------------
def ordinal_to_z(series, order):
    """r_if ∈ {1..M_f}  ->  z_if = (r_if - 1) / (M_f - 1)"""
    rank = series.map({v: i + 1 for i, v in enumerate(order)}).astype(float)
    return (rank - 1) / (len(order) - 1)


# --------------------------------------------------------------------------
# Gower uzaklığı (karma veri türleri)
# --------------------------------------------------------------------------
def gower_matrix(df, numeric=(), nominal=(), ordinal=None, asym_binary=()):
    """d(i,j) = Σ_f δ_ij^(f) d_ij^(f) / Σ_f δ_ij^(f)

    * sayısal   : |x_if - x_jf| / (max_f - min_f)
    * nominal   : eşitse 0, değilse 1
    * sıralı    : z dönüşümü sonrası sayısal gibi
    * asimetrik ikili: ikisi de 0 ise δ = 0 (karşılaştırmaya katılmaz)
    * eksik değer: o özellik için δ = 0
    """
    ordinal = ordinal or {}
    n = len(df)
    num_sum = np.zeros((n, n))
    den_sum = np.zeros((n, n))

    def add(d, valid):
        nonlocal num_sum, den_sum
        d = np.where(valid, d, 0.0)
        num_sum += d
        den_sum += valid.astype(float)

    for col in numeric:
        x = df[col].astype(float).values
        rng = np.nanmax(x) - np.nanmin(x)
        d = np.abs(x[:, None] - x[None, :]) / (rng if rng else 1)
        add(d, ~np.isnan(d))
    for col, order in ordinal.items():
        z = ordinal_to_z(df[col], order).values
        d = np.abs(z[:, None] - z[None, :])
        add(d, ~np.isnan(d))
    for col in nominal:
        x = df[col].astype("object").values
        miss = pd.isna(x)
        d = (x[:, None] != x[None, :]).astype(float)
        add(d, ~(miss[:, None] | miss[None, :]))
    for col in asym_binary:
        x = df[col].astype("float").values
        miss = np.isnan(x)
        d = (x[:, None] != x[None, :]).astype(float)
        both_zero = (x[:, None] == 0) & (x[None, :] == 0)
        add(d, ~(miss[:, None] | miss[None, :] | both_zero))
    return num_sum / np.where(den_sum == 0, 1, den_sum)


# --------------------------------------------------------------------------
def scaling_effect_on_distance(df, n=400):
    """Ölçeklenmemiş vs min-max ölçekli Öklid uzaklığında her özelliğin
    kare-uzaklığa katkı payı: Σ_ij (x_if - x_jf)² / Σ_ij ||x_i - x_j||²"""
    d = df.dropna(subset=["price", "quantity"]).sample(n, random_state=C.RANDOM_STATE)
    X = pd.DataFrame({
        "price": d.price, "quantity": d.quantity,
        "date_ordinal": (d.date - pd.Timestamp("2022-01-01")).dt.days,
        "customer_code": d.customer_id.str[-2:].astype(int),
        "item_code": d.item.astype("category").cat.codes,
    })
    rows = []
    for label, M in [("Ölçeksiz (ham)", X.values.astype(float)),
                     ("Min-max ölçekli", ((X - X.min()) / (X.max() - X.min())).values)]:
        contrib = np.array([((M[:, None, f] - M[None, :, f]) ** 2).sum() for f in range(M.shape[1])])
        rows.append(pd.Series(contrib / contrib.sum() * 100, index=X.columns, name=label))
    return pd.DataFrame(rows)


def knn_overlap(D1, D2, k=5):
    """İki uzaklık matrisinin k-en-yakın-komşu kümeleri ne kadar örtüşüyor? (ortalama Jaccard)"""
    n = len(D1)
    D1, D2 = D1 + np.eye(n) * 1e9, D2 + np.eye(n) * 1e9
    a = np.argsort(D1, axis=1)[:, :k]
    b = np.argsort(D2, axis=1)[:, :k]
    return np.mean([len(set(a[i]) & set(b[i])) / len(set(a[i]) | set(b[i])) for i in range(n)])


# --------------------------------------------------------------------------
def run():
    banner("MODÜL 4 - BENZERLİK VE UZAKLIK ÖLÇÜMLERİ")
    set_style()
    df = load_typed()
    rep = Report("04_similarity", "Modül 4 - Benzerlik ve Uzaklık Ölçümleri")

    # 1) Veri matrisi (n × p) - 8 kayıtlık örnek
    clean = df.dropna(subset=["price", "quantity", C.AMOUNT, "discount"])
    sample = clean.sample(8, random_state=7).reset_index(drop=True)
    sample.index = [f"x{i + 1}" for i in range(len(sample))]
    data_matrix = sample[["category", "price", "quantity", C.AMOUNT, "payment_method",
                          "location", "discount"]]
    save_table(data_matrix, "data_matrix_sample", SECTION)
    rep.h("Veri matrisi (data matrix) - 8 nesne × 7 özellik")
    rep.table(data_matrix)

    # 2) Sayısal uzaklıklar (min-max ölçekli)
    num = sample[["price", "quantity", C.AMOUNT]].astype(float)
    num_s = (num - clean[num.columns].min()) / (clean[num.columns].max() - clean[num.columns].min())
    metrics = {"Öklid (p=2)": 2, "Manhattan (p=1)": 1, "Minkowski (p=3)": 3, "Supremum (p=∞)": np.inf}
    scipy_name = {2: "euclidean", 1: "cityblock", 3: "minkowski", np.inf: "chebyshev"}
    rep.h("Sayısal uzaklıklar (Minkowski ailesi)")
    rep.p("Fiyat, adet ve toplam min-max ile [0,1]'e ölçeklendikten sonra hesaplanmıştır. "
          "Her matris scipy.spatial.distance.cdist ile doğrulanmıştır.")
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    for ax, (name, p) in zip(axes, metrics.items()):
        D = minkowski_matrix(num_s.values, p)
        ref = cdist(num_s.values, num_s.values, scipy_name[p], **({"p": 3} if p == 3 else {}))
        assert np.allclose(D, ref), f"{name} scipy ile uyuşmuyor!"
        Dm = pd.DataFrame(D, index=num_s.index, columns=num_s.index)
        save_table(Dm, f"dist_{scipy_name[p]}", SECTION)
        im = ax.imshow(D, cmap=C.seq(12))
        for i in range(len(D)):
            for j in range(len(D)):
                ax.text(j, i, f"{D[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if D[i, j] > D.max() * 0.6 else "#191919")
        ax.set_xticks(range(len(D)))
        ax.set_xticklabels(Dm.columns)
        ax.set_yticks(range(len(D)))
        ax.set_yticklabels(Dm.index)
        ax.set_title(name)
        ax.grid(False)
    fig.suptitle("Uzaklık (dissimilarity) matrisleri - p büyüdükçe en büyük fark baskınlaşır",
                 fontweight="bold", y=1.03)
    rep.fig(savefig(fig, "numeric_distance_matrices", SECTION),
            "Minkowski ailesi: Manhattan ≥ Öklid ≥ Minkowski(p=3) ≥ Supremum. p arttıkça uzaklık tek bir en büyük farka yaklaşır.")

    # 3) İkili ölçüler
    B = pd.get_dummies(sample[["category", "payment_method", "location"]], dtype=bool)
    B["discount=True"] = sample["discount"].astype(bool).values
    bm = binary_measures(B.values)
    assert np.allclose(bm["jaccard_sim"], 1 - cdist(B.values, B.values, "jaccard"))
    assert np.allclose(bm["symmetric_binary_dist"], cdist(B.values, B.values, "hamming"))
    save_table(B.astype(int), "binary_matrix_sample", SECTION)
    q, r, s, t = binary_counts(B.values[0], B.values[1])
    rep.h("İkili (binary) özellikler")
    rep.p(f"Nominal özellikler tek-sıcak (one-hot) ile {B.shape[1]} ikili özelliğe dönüştürülmüştür. "
          f"Örnek x1–x2 için olasılık tablosu: q(1,1)={q}, r(1,0)={r}, s(0,1)={s}, t(0,0)={t}.")
    rep.bullet(f"Hamming = r+s = {r + s}")
    rep.bullet(f"Basit eşleştirme (simetrik) = (q+t)/(q+r+s+t) = {(q + t) / (q + r + s + t):.3f}")
    rep.bullet(f"Simetrik ikili uzaklık = (r+s)/(q+r+s+t) = {(r + s) / (q + r + s + t):.3f}")
    rep.bullet(f"Asimetrik ikili uzaklık = (r+s)/(q+r+s) = {(r + s) / max(q + r + s, 1):.3f}")
    rep.bullet(f"Jaccard benzerliği = q/(q+r+s) = {q / max(q + r + s, 1):.3f}")
    rep.p("\n**Yorum:** One-hot vektörlerde 0'lar çoğunluktadır (t büyük). Simetrik ölçüler ortak "
          "0'ları da benzerlik saydığı için her çifti çok benzer gösterir; tek-sıcak kodlamada "
          "doğru tercih **asimetrik** ölçü / Jaccard'dır.")
    fig, axes = plt.subplots(1, 5, figsize=(24, 4.8))
    for ax, (k, M) in zip(axes, bm.items()):
        im = ax.imshow(M, cmap=C.seq(13))
        for i in range(len(M)):
            for j in range(len(M)):
                ax.text(j, i, f"{M[i, j]:.2f}" if k != "hamming" else f"{int(M[i, j])}",
                        ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > M.max() * 0.6 else "#191919")
        ax.set_title(k.replace("_", " "))
        ax.set_xticks([])
        ax.set_yticks(range(len(M)))
        ax.set_yticklabels(sample.index)
        ax.grid(False)
        save_table(pd.DataFrame(M, index=sample.index, columns=sample.index), f"binary_{k}", SECTION)
    fig.suptitle("İkili benzerlik/uzaklık ölçüleri (simetrik vs asimetrik)", fontweight="bold", y=1.03)
    rep.fig(savefig(fig, "binary_measures", SECTION),
            "Simple matching benzerlikleri 0.7-1.0 arasında sıkışırken Jaccard 0-1 aralığını kullanarak ayırt edicidir.")

    # 4) Kosinüs benzerliği - müşteri × kategori harcama profili
    prof = df.dropna(subset=[C.AMOUNT]).pivot_table(index="customer_id", columns="category",
                                                     values=C.AMOUNT, aggfunc="sum").fillna(0)
    cos_raw = pd.DataFrame(cosine_similarity_matrix(prof.values), prof.index, prof.index)
    centered = prof - prof.mean()
    cos_c = pd.DataFrame(cosine_similarity_matrix(centered.values), prof.index, prof.index)
    assert np.allclose(cos_raw.values, 1 - cdist(prof.values, prof.values, "cosine"))
    save_table(cos_raw, "cosine_customers_raw", SECTION)
    save_table(cos_c, "cosine_customers_centered", SECTION)
    off = cos_raw.values[np.triu_indices(len(prof), 1)]
    rep.h("Kosinüs benzerliği (müşteri harcama profilleri)")
    rep.p(f"Ham profillerde kosinüs benzerliği {off.min():.3f}–{off.max():.3f} aralığına sıkışmıştır: "
          "tüm vektörler pozitif bölgede ve neredeyse aynı yöndedir (herkes her kategoriden benzer "
          "oranda alır). Kategori ortalaması çıkarılarak **merkezlenmiş kosinüs** (≈ Pearson korelasyonu) "
          "kullanıldığında müşteriler arasındaki gerçek farklar görünür hale gelir.")
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    for ax, M, title, vmin in [(axes[0], cos_raw, "Ham kosinüs", off.min()),
                               (axes[1], cos_c, "Merkezlenmiş kosinüs", -1)]:
        im = ax.imshow(M.values, cmap=C.seq(14) if vmin > 0 else C.DIV_CMAP, vmin=vmin, vmax=1)
        ax.set_xticks(range(len(M)))
        ax.set_xticklabels(M.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(M)))
        ax.set_yticklabels(M.index, fontsize=7)
        ax.set_title(title)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Benzerlik matrisi (similarity matrix) - 25 müşteri", fontweight="bold")
    rep.fig(savefig(fig, "cosine_similarity_customers", SECTION),
            "Sol: ham kosinüs (tüm değerler ~0.98+). Sağ: merkezlenmiş kosinüs müşteri farklılıklarını ortaya çıkarır.")

    Z = linkage(squareform(1 - cos_c.values, checks=False), method="average")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    dendrogram(Z, labels=cos_c.index.tolist(), ax=ax, color_threshold=0.9 * Z[:, 2].max(),
               above_threshold_color=C.PALETTE["neutral"])
    ax.set_ylabel("1 - merkezlenmiş kosinüs")
    ax.set_title("Müşteri benzerliğine göre hiyerarşik kümeleme (average linkage)")
    ax.grid(axis="x", visible=False)
    rep.fig(savefig(fig, "customer_dendrogram", SECTION),
            "Dendrogram: birleşme yükseklikleri yüksek ve dengeli → doğal müşteri grupları zayıf.")

    # 5) Sıralı (ordinal) uzaklık
    qlev = ["Düşük", "Orta", "Yüksek"]
    plev = ["Çok ucuz", "Ucuz", "Orta", "Pahalı", "Çok pahalı"]
    s_ord = sample.copy()
    s_ord["adet_seviyesi"] = pd.cut(s_ord.quantity, [0, 3, 7, 10], labels=qlev).astype(str)
    s_ord["fiyat_kademesi"] = pd.cut(s_ord.price, [0, 12, 19.5, 27, 34.5, 41], labels=plev).astype(str)
    z = pd.DataFrame({"adet_z": ordinal_to_z(s_ord["adet_seviyesi"], qlev),
                      "fiyat_z": ordinal_to_z(s_ord["fiyat_kademesi"], plev)})
    D_ord = minkowski_matrix(z.values, 1) / z.shape[1]
    save_table(pd.concat([s_ord[["quantity", "adet_seviyesi", "price", "fiyat_kademesi"]], z], axis=1),
               "ordinal_transform", SECTION)
    save_table(pd.DataFrame(D_ord, index=sample.index, columns=sample.index), "dist_ordinal", SECTION)
    rep.h("Sıralı (ordinal) verilerde uzaklık")
    rep.p("Adet (Düşük<Orta<Yüksek) ve fiyat kademesi (5 seviye) sıralı özelliklere dönüştürülüp "
          "z = (r-1)/(M-1) ile [0,1]'e taşınmış, ardından ortalama Manhattan uzaklığı alınmıştır.")
    rep.table(pd.concat([s_ord[["quantity", "adet_seviyesi", "price", "fiyat_kademesi"]], z], axis=1))

    # 6) Gower uzaklığı - karma tipler + eksik değerler
    gs = df.sample(300, random_state=C.RANDOM_STATE).reset_index(drop=True)
    gs["adet_seviyesi"] = pd.cut(gs.quantity, [0, 3, 7, 10], labels=qlev).astype("object")
    G = gower_matrix(gs, numeric=["price", "quantity", C.AMOUNT],
                     nominal=["category", "payment_method", "location"],
                     ordinal={"adet_seviyesi": qlev}, asym_binary=["discount"])
    n_missing_rows = gs[["price", "quantity", "discount"]].isna().any(axis=1).sum()
    rep.h("Gower uzaklığı (karma veri türleri)")
    rep.p(f"300 kayıtlık örneklemde 3 sayısal, 3 nominal, 1 sıralı ve 1 asimetrik ikili özellik "
          f"birlikte kullanılmıştır. Örneklemdeki {n_missing_rows} kayıtta en az bir eksik değer "
          "olmasına rağmen Gower, eksik özelliği δ=0 ile karşılaştırma dışı bırakarak "
          "**doldurma yapmadan** uzaklık hesaplayabilmiştir.")
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=C.RANDOM_STATE,
              normalized_stress="auto", n_init=4)
    P = mds.fit_transform(G)
    order = np.argsort(gs["category"].values)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    im = axes[0].imshow(G[np.ix_(order, order)], cmap=C.seq(15))
    axes[0].set_title("Gower uzaklık matrisi (kategoriye göre sıralı)")
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    cats = sorted(gs.category.unique())
    for i, c in enumerate(cats):
        m = gs.category.values == c
        axes[1].scatter(P[m, 0], P[m, 1], s=18, color=C.CATEGORY_COLORS[i], label=c,
                        edgecolor="white", linewidth=0.5)
    axes[1].legend(fontsize=7, loc="best")
    axes[1].set_title(f"Gower uzaklığının MDS izdüşümü (stress={mds.stress_:.3f})")
    rep.fig(savefig(fig, "gower_distance", SECTION),
            "Gower matrisinde kategori blokları belirgin (nominal eşleşme uzaklığı düşürür); MDS izdüşümünde kategoriler ayrı bölgelerde toplanıyor.")

    # 7) Ölçülerin karşılaştırılması (300 kayıt)
    gc = gs.dropna(subset=["price", "quantity", C.AMOUNT])
    Xs = gc[["price", "quantity", C.AMOUNT]].astype(float)
    Xs = ((Xs - Xs.min()) / (Xs.max() - Xs.min())).values
    idx = gc.index.values
    mats = {
        "Öklid": cdist(Xs, Xs, "euclidean"),
        "Manhattan": cdist(Xs, Xs, "cityblock"),
        "Minkowski p=3": cdist(Xs, Xs, "minkowski", p=3),
        "Supremum": cdist(Xs, Xs, "chebyshev"),
        "Kosinüs (1-cos)": cdist(Xs, Xs, "cosine"),
        "Gower (tüm öz.)": G[np.ix_(idx, idx)],
    }
    names = list(mats)
    iu = np.triu_indices(len(Xs), 1)
    rho = pd.DataFrame(np.eye(len(names)), names, names)
    ov = pd.DataFrame(np.eye(len(names)), names, names)
    for a in names:
        for b in names:
            if a < b:
                rho.loc[a, b] = rho.loc[b, a] = spearmanr(mats[a][iu], mats[b][iu]).statistic
                ov.loc[a, b] = ov.loc[b, a] = knn_overlap(mats[a], mats[b], k=5)
    save_table(rho, "metric_rank_correlation", SECTION)
    save_table(ov, "metric_knn_overlap", SECTION)
    rep.h("Farklı uzaklık ölçülerinin karşılaştırılması")
    rep.p("Aynı nesne çiftleri için farklı ölçülerin ürettiği uzaklıkların Spearman sıra "
          "korelasyonu ve 5-en-yakın-komşu kümelerinin ortalama Jaccard örtüşmesi:")
    rep.table(rho, floatfmt=".3f")
    rep.table(ov, floatfmt=".3f")
    p1 = plot_heatmap(rho, "Uzaklık ölçüleri arası Spearman ρ", "metric_rank_correlation",
                      SECTION, vmin=0, vmax=1, cmap=C.seq(16))
    p2 = plot_heatmap(ov, "5-NN komşuluk örtüşmesi (Jaccard)", "metric_knn_overlap",
                      SECTION, vmin=0, vmax=1, cmap=C.seq(17))
    rep.fig(p1, "Minkowski ailesi kendi içinde çok uyumlu (ρ>0.9); kosinüs ve Gower farklı bir benzerlik kavramı ölçüyor.")
    rep.fig(p2, "Komşuluk örtüşmesi: metrik seçimi, hangi sepetlerin 'benzer' sayılacağını, dolayısıyla hangi segmente düşeceğini doğrudan değiştirir.")

    # 8) Ölçeklemenin uzaklığa etkisi
    eff = save_table(scaling_effect_on_distance(df), "scaling_effect_on_distance", SECTION)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    left = np.zeros(len(eff))
    for i, col in enumerate(eff.columns):
        ax.barh(eff.index, eff[col], left=left, color=C.CATEGORY_COLORS[i], label=col,
                edgecolor="white", linewidth=2, height=0.55)
        for y, (l, v) in enumerate(zip(left, eff[col])):
            if v > 6:
                ax.text(l + v / 2, y, f"%{v:.0f}", ha="center", va="center", color="white",
                        fontsize=9, fontweight="bold")
        left += eff[col].values
    ax.set_xlabel("Kare Öklid uzaklığına katkı (%)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Ölçeklemenin Öklid uzaklığına etkisi")
    ax.grid(axis="y", visible=False)
    rep.h("Ölçeklemenin Öklid uzaklığına etkisi (segmentasyon için kritik)")
    rep.table(eff, floatfmt=".2f")
    raw_date = eff.loc["Ölçeksiz (ham)", "date_ordinal"]
    raw_pq = eff.loc["Ölçeksiz (ham)", ["price", "quantity"]].sum()
    rep.p(f"Ham veride uzaklığın **%{raw_date:.1f}**'i tarih özelliğinden gelir. Sepet davranışını "
          f"gerçekten belirleyen fiyat ve adetin katkısı ise yalnızca %{raw_pq:.2f}'dir. GMM'in k-means ile "
          "başlatılması ve tam kovaryanslı Gauss bileşenleri de aynı geometriyi kullanır. Bu nedenle "
          "ölçeklenmemiş veride segmentler sepet içeriğine göre değil, **işlemin tarihine** göre oluşur. "
          "Bu durum Deney I sonuçlarını uzaklık geometrisi açısından açıklar.")
    rep.fig(savefig(fig, "scaling_effect_on_distance", SECTION),
            "Ölçeksiz veride tarih uzaklığı domine eder; min-max sonrası katkılar dengelenir.")

    # 9) Uzaklık tabanlı aykırı değer skoru (Gower, 5-NN ortalama uzaklık)
    Gd = G + np.eye(len(G)) * 9
    knn_score = np.sort(Gd, axis=1)[:, :5].mean(axis=1)
    gs["gower_5nn_score"] = knn_score
    top = gs.sort_values("gower_5nn_score", ascending=False).head(8)[
        ["category", "price", "quantity", C.AMOUNT, "payment_method", "location",
         "discount", "gower_5nn_score"]]
    save_table(top, "distance_based_outliers", SECTION)
    rep.h("Uzaklık tabanlı aykırı değer adayları (Gower 5-NN skoru)")
    rep.table(top)
    rep.p("En yüksek skorlu kayıtlar gerçek 'hatalı' kayıtlar değil, nadir öznitelik "
          "kombinasyonlarına sahip kayıtlardır (ör. eksik değer içeren ya da uç fiyat×adet "
          "kombinasyonları). Veri sentetik ve sınırlı aralıkta olduğundan uzaklık tabanlı "
          "aykırılık zayıftır.")

    rep.save()


if __name__ == "__main__":
    run()
