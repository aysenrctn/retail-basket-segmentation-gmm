"""
advanced_visualization.py  (Modül 3 - Duyuru 5.2 ileri düzey yöntemler)
=======================================================================
Harici kütüphane kullanmadan (yalnızca matplotlib + numpy) elle yazılmış
ileri düzey görselleştirmeler:

  Pixel-Oriented ............ müşteri × gün piksel matrisi, takvim pikselleri
  Circle Segments ........... 8 kategori = 8 dilim, halkalar = aylar
  Geometric Projection ...... PCA 2B/3B izdüşüm, Parallel Coordinates
  Landscapes ................ ay × kategori ciro yüzeyi (3B)
  Icon-Based ................ Chernoff Faces, Stick Figures, Star Glyphs
  Hierarchical .............. Tree-Map (squarified), Sunburst,
                              Dimensional Stacking, Worlds-within-Worlds
  Tag Cloud ................. ciroya göre ölçeklenmiş ürün etiketleri
  Social Network ............ müşteri benzerlik ağı

Bütün ikon/hiyerarşi grafikleri 25 MÜŞTERİ PROFİLİ üzerinden çizilir:
transaction verisi müşteri düzeyinde özetlenir (aggregation).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Circle, Ellipse, Rectangle, Wedge
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data_loader import load_typed
from .utils import Report, banner, savefig, set_style

SECTION = "03_advanced_visualization"


# --------------------------------------------------------------------------
# Müşteri profili (aggregation): her müşteri için özet öznitelikler
# --------------------------------------------------------------------------
def customer_profiles(df):
    d = df.dropna(subset=[C.AMOUNT])
    g = d.groupby("customer_id")
    prof = pd.DataFrame({
        "işlem_sayısı": g.size(),
        "toplam_ciro": g[C.AMOUNT].sum(),
        "ort_sepet": g[C.AMOUNT].mean(),
        "ort_fiyat": g["price"].mean(),
        "ort_adet": g["quantity"].mean(),
        "online_oranı": g["location"].apply(lambda s: (s == "Online").mean()),
        "nakit_oranı": g["payment_method"].apply(lambda s: (s == "Cash").mean()),
        "indirim_oranı": g["discount"].apply(lambda s: s.astype(float).mean()),
    })
    return prof


def _norm01(s):
    return (s - s.min()) / (s.max() - s.min() + 1e-12)


# --------------------------------------------------------------------------
# 1) PIXEL-ORIENTED
# --------------------------------------------------------------------------
def plot_pixel_oriented(df):
    d = df.dropna(subset=[C.AMOUNT])
    days = pd.date_range(d.date.min(), d.date.max(), freq="D")
    mat = (d.pivot_table(index="customer_id", columns="date", values=C.AMOUNT, aggfunc="sum")
           .reindex(columns=days).fillna(0))
    fig, ax = plt.subplots(figsize=(14, 4.5))
    im = ax.imshow(mat.values, aspect="auto", cmap=C.seq(1), interpolation="nearest")
    ax.set_yticks(range(len(mat)))
    ax.set_yticklabels(mat.index, fontsize=6)
    ticks = [i for i, dd in enumerate(days) if dd.day == 1 and dd.month in (1, 7)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([days[i].strftime("%Y-%m") for i in ticks])
    ax.set_title("Pixel-oriented görselleştirme: her piksel = bir müşterinin bir gündeki harcaması")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.02, label="Günlük harcama")
    return savefig(fig, "pixel_customer_day", SECTION)


def plot_calendar_pixels(df):
    """Takvim piksel görünümü: sütun = hafta, satır = haftanın günü, panel = yıl."""
    d = df.dropna(subset=[C.AMOUNT])
    daily = d.groupby("date")[C.AMOUNT].sum()
    years = [2022, 2023, 2024]
    fig, axes = plt.subplots(len(years), 1, figsize=(14, 6.5))
    vmax = daily.quantile(0.98)
    for ax, y in zip(axes, years):
        idx = pd.date_range(f"{y}-01-01", f"{y}-12-31")
        s = daily.reindex(idx).fillna(0)
        week = ((idx - idx[0]).days + idx[0].weekday()) // 7
        grid = np.full((7, week.max() + 1), np.nan)
        grid[idx.weekday, week] = s.values
        im = ax.imshow(grid, aspect="auto", cmap=C.seq(2), vmin=0, vmax=vmax)
        ax.set_yticks(range(7))
        ax.set_yticklabels(["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"], fontsize=7)
        ax.set_ylabel(str(y), rotation=0, labelpad=20, fontweight="bold")
        ax.set_xticks([])
        ax.grid(False)
    fig.colorbar(im, ax=axes, fraction=0.015, label="Günlük ciro")
    fig.suptitle("Takvim pikselleri: hafta içi/sonu veya mevsimsel desen görülmüyor",
                 fontweight="bold")
    return savefig(fig, "pixel_calendar", SECTION)


# --------------------------------------------------------------------------
# 2) CIRCLE SEGMENTS
# --------------------------------------------------------------------------
def plot_circle_segments(df):
    """Her kategori bir daire dilimi; dilim içinde merkezden dışa doğru
    halkalar zaman sırasını (ay) gösterir, renk aylık ciro."""
    d = df.dropna(subset=[C.AMOUNT]).copy()
    d["ay"] = d.date.dt.to_period("M")
    piv = d.pivot_table(index="ay", columns="category", values=C.AMOUNT, aggfunc="sum").fillna(0)
    piv = piv.iloc[:-1]  # yarım ay (Ocak 2025) hariç
    cats = piv.columns
    n_seg, n_ring = len(cats), len(piv)
    norm = plt.Normalize(piv.values.min(), piv.values.max())
    cmap = plt.get_cmap(C.seq(3))
    fig, ax = plt.subplots(figsize=(8, 8))
    for j, cat in enumerate(cats):
        a0, a1 = 360 / n_seg * j, 360 / n_seg * (j + 1)
        for i in range(n_ring):
            r_out = 0.15 + 0.85 * (i + 1) / n_ring
            ax.add_patch(Wedge((0, 0), r_out, a0, a1, width=0.85 / n_ring,
                               facecolor=cmap(norm(piv.iloc[i, j])), edgecolor="none"))
        ax.add_patch(Wedge((0, 0), 1.0, a0, a1, width=0.85, fill=False,
                           edgecolor="white", lw=2))
        mid = np.deg2rad((a0 + a1) / 2)
        ax.text(1.13 * np.cos(mid), 1.13 * np.sin(mid), cat.replace(" and ", "\n& "),
                ha="center", va="center", fontsize=8)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, fraction=0.035, label="Aylık ciro")
    ax.set_title("Circle segments: dilim = kategori, merkezden dışa = Ocak 2022 → Aralık 2024")
    return savefig(fig, "circle_segments", SECTION)


# --------------------------------------------------------------------------
# 3) GEOMETRIC PROJECTION: PCA ve Parallel Coordinates
# --------------------------------------------------------------------------
def plot_pca_projection(df):
    d = df.dropna(subset=["price", "quantity", C.AMOUNT]).copy()
    X = pd.get_dummies(d[["price", "quantity", "category", "location", "payment_method"]],
                       dtype=float)
    Z = StandardScaler().fit_transform(X)
    pca = PCA(n_components=3, random_state=C.RANDOM_STATE).fit(Z)
    P = pca.transform(Z)
    fig = plt.figure(figsize=(14, 5.5))
    ax1 = fig.add_subplot(1, 2, 1)
    sc = ax1.scatter(P[:, 0], P[:, 1], c=d[C.AMOUNT], cmap=C.seq(4), s=4, alpha=0.6)
    ax1.set_xlabel(f"PC1 (%{pca.explained_variance_ratio_[0] * 100:.1f})")
    ax1.set_ylabel(f"PC2 (%{pca.explained_variance_ratio_[1] * 100:.1f})")
    ax1.set_title("PCA 2B izdüşüm (renk = toplam harcama)")
    fig.colorbar(sc, ax=ax1, label="Toplam harcama")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    idx = np.random.default_rng(0).choice(len(P), 3000, replace=False)
    ax2.scatter(P[idx, 0], P[idx, 1], P[idx, 2], c=d[C.AMOUNT].values[idx], cmap=C.seq(5), s=4)
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.set_zlabel("PC3")
    ax2.set_title("PCA 3B izdüşüm")
    fig.suptitle("Geometric projection: tek-sıcak (one-hot) kategoriler nedeniyle varyans "
                 "çok sayıda bileşene yayılıyor", fontweight="bold")
    return savefig(fig, "geometric_projection_pca", SECTION)


def plot_parallel_coordinates(prof):
    z = prof.apply(_norm01)
    tier = pd.qcut(prof["toplam_ciro"], 3, labels=["Düşük ciro", "Orta ciro", "Yüksek ciro"])
    colors = {"Düşük ciro": C.CATEGORY_COLORS[1], "Orta ciro": C.PALETTE["neutral"],
              "Yüksek ciro": C.CATEGORY_COLORS[0]}
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(z.shape[1])
    for cust, row in z.iterrows():
        ax.plot(x, row.values, color=colors[tier[cust]], lw=1.8, alpha=0.8)
    for xi in x:
        ax.axvline(xi, color="#bbb", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(z.columns, rotation=20)
    ax.set_ylabel("Min-max ölçekli değer")
    for lab, col in colors.items():
        ax.plot([], [], color=col, lw=2.5, label=lab)
    ax.legend(loc="upper right", ncol=3)
    ax.set_title("Parallel coordinates: 25 müşteri profili (müşteri düzeyinde özetleme)")
    return savefig(fig, "parallel_coordinates", SECTION)


# --------------------------------------------------------------------------
# 4) LANDSCAPE (3B yüzey)
# --------------------------------------------------------------------------
def plot_landscape(df):
    d = df.dropna(subset=["price", "quantity", C.AMOUNT])
    piv = d.pivot_table(index="quantity", columns="price", values=C.AMOUNT, aggfunc="count")
    X, Y = np.meshgrid(piv.columns.values, piv.index.values)
    d2 = df.dropna(subset=[C.AMOUNT]).copy()
    d2["ay"] = d2.date.dt.to_period("M").astype(str)
    piv2 = d2.pivot_table(index="category", columns="ay", values=C.AMOUNT, aggfunc="sum").iloc[:, :-1]
    X2, Y2 = np.meshgrid(np.arange(piv2.shape[1]), np.arange(piv2.shape[0]))
    fig = plt.figure(figsize=(15, 6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(X, Y, piv.values, cmap=C.seq(6), edgecolor="none", alpha=0.95)
    ax.set_xlabel("Birim fiyat")
    ax.set_ylabel("Adet")
    ax.set_zlabel("İşlem sayısı")
    ax.set_title("Landscape 1: fiyat × adet frekans yüzeyi\n(düz arazi → bağımsız ve düzgün dağılım)")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot_surface(X2, Y2, piv2.values, cmap=C.seq(7), edgecolor="none")
    ax2.set_yticks(range(len(piv2.index)))
    ax2.set_yticklabels([c[:10] for c in piv2.index], fontsize=6)
    ax2.set_xlabel("Ay (0 = Ocak 2022)")
    ax2.set_zlabel("Ciro")
    ax2.set_title("Landscape 2: kategori × ay ciro yüzeyi\n(rastgele dalgalanma, trend yok)")
    return savefig(fig, "landscapes_3d", SECTION)


# --------------------------------------------------------------------------
# 5) ICON-BASED: Chernoff Faces, Stick Figures, Star Glyphs
# --------------------------------------------------------------------------
def _draw_face(ax, f):
    """f: 0-1 arası 6 öznitelik.
    f0 yüz genişliği, f1 göz büyüklüğü, f2 ağız gülümsemesi,
    f3 kaş eğimi, f4 burun uzunluğu, f5 göz bebeği konumu."""
    w = 0.7 + 0.5 * f[0]
    ax.add_patch(Ellipse((0, 0), w, 1.2, facecolor="#fde3c8", edgecolor="#333", lw=1.2))
    er = 0.06 + 0.1 * f[1]
    for sx in (-1, 1):
        ax.add_patch(Ellipse((sx * w * 0.22, 0.2), er * 2, er * 1.4, facecolor="white",
                             edgecolor="#333", lw=1))
        ax.add_patch(Circle((sx * w * 0.22 + (f[5] - 0.5) * er, 0.2), er * 0.45, color="#333"))
        slope = (f[3] - 0.5) * 0.25
        ax.plot([sx * w * 0.12, sx * w * 0.34], [0.36 + sx * slope * -1, 0.36 + sx * slope],
                color="#333", lw=1.5)
    nl = 0.1 + 0.2 * f[4]
    ax.plot([0, 0], [0.1, 0.1 - nl], color="#333", lw=1.2)
    curv = (f[2] - 0.5) * 0.4
    xs = np.linspace(-0.22, 0.22, 30)
    ax.plot(xs, -0.32 - curv * (1 - (xs / 0.22) ** 2), color="#b03030", lw=2)
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(-0.75, 0.75)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_chernoff_faces(prof):
    feats = ["ort_sepet", "işlem_sayısı", "indirim_oranı", "online_oranı", "ort_fiyat", "nakit_oranı"]
    z = prof[feats].apply(_norm01)
    fig, axes = plt.subplots(5, 5, figsize=(11, 12))
    for ax, (cust, row) in zip(axes.ravel(), z.iterrows()):
        _draw_face(ax, row.values)
        ax.set_title(cust, fontsize=9)
    fig.suptitle("Chernoff yüzleri - 25 müşteri\n"
                 "yüz genişliği=ort. sepet, göz=işlem sayısı, gülümseme=indirim oranı, "
                 "kaş=online oranı, burun=ort. fiyat, göz bebeği=nakit oranı",
                 fontweight="bold", fontsize=10)
    return savefig(fig, "chernoff_faces", SECTION)


def _draw_stick(ax, f):
    """Stick figure: gövde sabit; kollar ve bacakların açıları özniteliklerle belirlenir."""
    ax.plot([0, 0], [0, 1], color="#333", lw=2)
    ax.add_patch(Circle((0, 1.18), 0.18, fill=False, lw=2, color="#333"))
    for side, (fa, fl) in zip((-1, 1), ((f[0], f[2]), (f[1], f[3]))):
        a = np.deg2rad(-60 + 120 * fa)
        ax.plot([0, side * 0.6 * np.cos(a)], [0.8, 0.8 + 0.6 * np.sin(a)],
                color=C.CATEGORY_COLORS[0], lw=2.5)
        b = np.deg2rad(-110 + 50 * fl)
        ax.plot([0, side * 0.7 * abs(np.cos(b))], [0, 0.7 * np.sin(b)],
                color=C.CATEGORY_COLORS[1], lw=2.5)
    ax.set_xlim(-0.9, 0.9)
    ax.set_ylim(-0.8, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_stick_figures(prof):
    feats = ["ort_sepet", "ort_adet", "online_oranı", "indirim_oranı"]
    z = prof[feats].apply(_norm01)
    fig, axes = plt.subplots(3, 9, figsize=(14, 5.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (cust, row) in zip(axes.ravel(), z.iterrows()):
        _draw_stick(ax, row.values)
        ax.set_title(cust, fontsize=8)
    fig.suptitle("Stick figures: sol kol=ort. sepet, sağ kol=ort. adet (mavi), "
                 "sol bacak=online oranı, sağ bacak=indirim oranı (turuncu)",
                 fontweight="bold", fontsize=10)
    return savefig(fig, "stick_figures", SECTION)


def plot_star_glyphs(prof):
    z = prof.apply(_norm01)
    k = z.shape[1]
    ang = np.linspace(0, 2 * np.pi, k, endpoint=False)
    fig, axes = plt.subplots(5, 5, figsize=(12, 12), subplot_kw=dict(projection="polar"))
    for ax, (cust, row) in zip(axes.ravel(), z.iterrows()):
        vals = np.r_[row.values, row.values[0]]
        ax.plot(np.r_[ang, ang[0]], vals, color=C.theme(13)[0], lw=1.5)
        ax.fill(np.r_[ang, ang[0]], vals, color=C.theme(13)[0], alpha=0.25)
        ax.set_ylim(0, 1)
        ax.set_xticks(ang)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_title(cust, fontsize=9, pad=4)
    legend = " | ".join(f"{i + 1}:{c}" for i, c in enumerate(z.columns))
    fig.suptitle("Star glyphs (yıldız ikonları) - saat 3 yönünden başlayıp saat yönü tersine:\n"
                 + legend, fontweight="bold", fontsize=9)
    return savefig(fig, "star_glyphs", SECTION)


# --------------------------------------------------------------------------
# 6) HIERARCHICAL: Treemap (squarified), Sunburst, Dimensional Stacking,
#    Worlds-within-Worlds
# --------------------------------------------------------------------------
def _squarify(values, x, y, w, h):
    """Bruls, Huizing & van Wijk (2000) squarified treemap algoritması.
    values: alanlarla orantılı, büyükten küçüğe sıralı pozitif değerler."""
    values = list(values)
    total = sum(values)
    values = [v * w * h / total for v in values]
    rects = []

    def worst(row, side):
        s = sum(row)
        return max(max(side ** 2 * r / s ** 2, s ** 2 / (side ** 2 * r)) for r in row)

    def layout(row, x, y, w, h):
        s = sum(row)
        out = []
        if w >= h:  # sütun olarak yerleştir
            cw = s / h
            yy = y
            for r in row:
                out.append((x, yy, cw, r / cw))
                yy += r / cw
            return out, (x + cw, y, w - cw, h)
        rh = s / w
        xx = x
        for r in row:
            out.append((xx, y, r / rh, rh))
            xx += r / rh
        return out, (x, y + rh, w, h - rh)

    row = []
    while values:
        side = min(w, h)
        v = values[0]
        if not row or worst(row + [v], side) <= worst(row, side):
            row.append(values.pop(0))
        else:
            r, (x, y, w, h) = layout(row, x, y, w, h)
            rects += r
            row = []
    if row:
        rects += layout(row, x, y, w, h)[0]
    return rects


def plot_treemap(df):
    d = df.dropna(subset=[C.AMOUNT]).copy()
    d["department"] = d.category.map(C.CATEGORY_TO_DEPARTMENT)
    cat_rev = d.groupby(["department", "category"])[C.AMOUNT].sum().sort_values(ascending=False)
    dep_rev = cat_rev.groupby(level=0).sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(13, 7))
    dep_rects = _squarify(dep_rev.values, 0, 0, 100, 60)
    ci = 0
    for (dep, _), (x, y, w, h) in zip(dep_rev.items(), dep_rects):
        sub = cat_rev.loc[dep].sort_values(ascending=False)
        for (cat, val), (cx, cy, cw, ch) in zip(sub.items(), _squarify(sub.values, x, y, w, h)):
            ax.add_patch(Rectangle((cx, cy), cw, ch, facecolor=C.CATEGORY_COLORS[ci % 8],
                                   edgecolor="white", lw=2, alpha=0.85))
            label = cat.replace(" and ", " &\n") + f"\n{val / 1e3:,.0f}K"
            ax.text(cx + cw / 2, cy + ch / 2, label,
                    ha="center", va="center", fontsize=8, color="white", fontweight="bold")
            ci += 1
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#191919", lw=3))
        ax.text(x + 1, y + h - 2.5, dep, fontsize=11, fontweight="bold", color="#191919",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    ax.set_title("Tree-map (squarified): Departman → Kategori, alan = toplam ciro")
    return savefig(fig, "treemap", SECTION)


def plot_sunburst(df):
    d = df.dropna(subset=[C.AMOUNT])
    inner = d.groupby("location")[C.AMOUNT].sum()
    outer = d.groupby(["location", "category"])[C.AMOUNT].sum()
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.pie(inner.values, radius=0.6, labels=inner.index, labeldistance=0.45,
           colors=[C.CATEGORY_COLORS[0], C.CATEGORY_COLORS[1]],
           wedgeprops=dict(width=0.6, edgecolor="white", linewidth=2),
           textprops=dict(color="white", fontweight="bold"))
    cats = sorted(d.category.unique())
    cmap = {c: C.CATEGORY_COLORS[i] for i, c in enumerate(cats)}
    ax.pie(outer.values, radius=1.0, colors=[cmap[c] for _, c in outer.index],
           wedgeprops=dict(width=0.38, edgecolor="white", linewidth=1.5, alpha=0.7))
    for c in cats:
        ax.bar(0, 0, color=cmap[c], label=c)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    ax.set_title("Hiyerarşik görselleştirme (sunburst): Lokasyon → Kategori ciro payı")
    return savefig(fig, "sunburst", SECTION)


def plot_dimensional_stacking(df):
    """Dış eksenler: lokasyon (x) × ödeme yöntemi (y)
    İç eksenler   : indirim (x) × kategori (y)  -> hücre = ortalama sepet."""
    d = df.dropna(subset=[C.AMOUNT]).copy()
    d["discount"] = d["discount"].astype("object").fillna("NA").astype(str)
    locs = ["In-store", "Online"]
    pays = ["Cash", "Credit Card", "Digital Wallet"]
    discs = ["False", "True", "NA"]
    cats = sorted(d.category.unique())
    M = np.zeros((len(pays) * len(cats), len(locs) * len(discs)))
    for i, p in enumerate(pays):
        for j, l in enumerate(locs):
            sub = d[(d.payment_method == p) & (d.location == l)]
            piv = sub.pivot_table(index="category", columns="discount", values=C.AMOUNT,
                                  aggfunc="mean").reindex(index=cats, columns=discs)
            M[i * len(cats):(i + 1) * len(cats), j * len(discs):(j + 1) * len(discs)] = piv.values
    fig, ax = plt.subplots(figsize=(10, 11))
    im = ax.imshow(M, cmap=C.seq(8), aspect="auto")
    for i in range(1, len(pays)):
        ax.axhline(i * len(cats) - 0.5, color="#191919", lw=3)
    for j in range(1, len(locs)):
        ax.axvline(j * len(discs) - 0.5, color="#191919", lw=3)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels([f"{l}\nindirim={dd}" for l in locs for dd in discs], fontsize=7)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels([f"{p} | {c[:18]}" for p in pays for c in cats], fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Ortalama sepet tutarı")
    ax.set_title("Dimensional stacking: dış = ödeme × lokasyon, iç = kategori × indirim")
    return savefig(fig, "dimensional_stacking", SECTION)


def plot_worlds_within_worlds(df):
    """Dış dünya: (lokasyon, ödeme yöntemi) değerleri sabitlenir;
    iç dünya: fiyat × adet → toplam harcama 3B dağılımı."""
    d = df.dropna(subset=["price", "quantity", C.AMOUNT])
    fig = plt.figure(figsize=(15, 9))
    k = 1
    for loc in ["In-store", "Online"]:
        for pay in ["Cash", "Credit Card", "Digital Wallet"]:
            sub = d[(d.location == loc) & (d.payment_method == pay)].sample(600, random_state=0)
            ax = fig.add_subplot(2, 3, k, projection="3d")
            ax.scatter(sub.price, sub.quantity, sub[C.AMOUNT], c=sub[C.AMOUNT], cmap=C.seq(9), s=5)
            ax.set_title(f"Dış dünya: {loc} / {pay}", fontsize=9)
            ax.set_xlabel("fiyat", fontsize=7)
            ax.set_ylabel("adet", fontsize=7)
            ax.set_zlabel("toplam", fontsize=7)
            ax.tick_params(labelsize=6)
            k += 1
    fig.suptitle("Worlds-within-worlds: her dış koordinat için iç dünya aynı yüzeyi gösterir → "
                 "lokasyon ve ödeme yöntemi sepet tutarını etkilemez", fontweight="bold")
    return savefig(fig, "worlds_within_worlds", SECTION)


# --------------------------------------------------------------------------
# 7) TAG CLOUD
# --------------------------------------------------------------------------
def plot_tag_cloud(df, top=45):
    """Arşimet spirali üzerinde çakışma kontrollü kelime bulutu (wordcloud paketi yok)."""
    d = df.dropna(subset=[C.AMOUNT, "item"])
    rev = d.groupby("item")[C.AMOUNT].sum().sort_values(ascending=False).head(top)
    sizes = 9 + 26 * _norm01(rev)
    suffix_color = {s: C.CATEGORY_COLORS[i] for i, s in enumerate(sorted(C.ITEM_SUFFIX_TO_CATEGORY))}
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.axis("off")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed = []
    for word, fs in sizes.items():
        t = ax.text(0, 0, word, fontsize=fs, ha="center", va="center", fontweight="bold",
                    color=suffix_color[word.split("_")[-1]])
        for s in np.arange(0, 400, 0.15):
            r = 0.012 * s
            t.set_position((r * np.cos(s) * 1.3, r * np.sin(s)))
            bb = t.get_window_extent(renderer).expanded(1.04, 1.1)
            if not any(bb.overlaps(p) for p in placed):
                placed.append(bb)
                break
    for s, cat in C.ITEM_SUFFIX_TO_CATEGORY.items():
        ax.scatter([], [], color=suffix_color[s], label=cat, s=60)
    ax.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08), fontsize=8)
    ax.set_title(f"Tag cloud: cirosu en yüksek {top} ürün (yazı boyutu = ciro, renk = kategori)")
    return savefig(fig, "tag_cloud", SECTION)


# --------------------------------------------------------------------------
# 8) SOCIAL NETWORK VISUALIZATION
# --------------------------------------------------------------------------
def plot_customer_network(df, top_edges=45):
    """Düğüm = müşteri, kenar = kategori harcama profillerinin kosinüs benzerliği
    (en güçlü 'top_edges' bağ). Düğüm boyutu = toplam ciro."""
    d = df.dropna(subset=[C.AMOUNT])
    M = d.pivot_table(index="customer_id", columns="category", values=C.AMOUNT, aggfunc="sum").fillna(0)
    Xc = M.values - M.values.mean(axis=0)          # kategori ortalamasından sapma profili
    Xn = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
    S = Xn @ Xn.T
    n = len(M)
    iu = np.triu_indices(n, 1)
    order = np.argsort(S[iu])[::-1][:top_edges]
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = np.c_[np.cos(ang), np.sin(ang)]
    rev = M.sum(axis=1).values
    fav = M.columns[np.argmax(Xc, axis=1)]
    cats = sorted(M.columns)
    cmap = {c: C.CATEGORY_COLORS[i] for i, c in enumerate(cats)}
    fig, ax = plt.subplots(figsize=(10, 10))
    smax = S[iu][order].max()
    for k in order:
        i, j = iu[0][k], iu[1][k]
        ax.plot(*pos[[i, j]].T, color="#666", lw=0.5 + 3 * S[i, j] / smax, alpha=0.5, zorder=1)
    ax.scatter(pos[:, 0], pos[:, 1], s=200 + 1200 * _norm01(pd.Series(rev)).values,
               c=[cmap[f] for f in fav], edgecolor="white", linewidth=2, zorder=2)
    for (x, y), name in zip(pos, M.index):
        ax.text(x * 1.13, y * 1.13, name, ha="center", va="center", fontsize=8)
    for c in cats:
        ax.scatter([], [], color=cmap[c], label=f"en çok sapan kategori: {c}", s=60)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Sosyal ağ görselleştirmesi: müşteri benzerlik ağı (kosinüs, en güçlü 45 bağ)")
    return savefig(fig, "social_network_customers", SECTION)


# --------------------------------------------------------------------------
def run():
    banner("MODÜL 3 - İLERİ DÜZEY VERİ GÖRSELLEŞTİRME")
    set_style()
    df = load_typed()
    prof = customer_profiles(df)
    rep = Report("03_advanced_visualization", "Modül 3 - İleri Düzey Veri Görselleştirme")
    rep.p("İkon tabanlı ve hiyerarşik grafikler için işlem verisi müşteri düzeyinde özetlenmiştir "
          "(aggregation): 12.575 işlem → 25 müşteri × 8 öznitelik.")
    rep.table(prof, floatfmt=".3f")
    items = [
        (plot_pixel_oriented(df), "Pixel-oriented: 25 müşteri × 1114 gün. Pikseller zamana ve müşteriye homojen dağılmış; belirli müşterilerde yoğunlaşma yok."),
        (plot_calendar_pixels(df), "Takvim pikselleri: haftanın günleri ve aylar arasında sistematik fark yok → tarih özellikleri sepet davranışını ayırt etmez → segmentasyonda gereksiz özellik."),
        (plot_circle_segments(df), "Circle segments: her kategori diliminde halkalar (aylar) rastgele renkte → mevsimsellik ve trend yok."),
        (plot_pca_projection(df), "Geometric projection (PCA): fiyat/adet ekseni boyunca renk gradyanı var, kategorik one-hot'lar ise ayrık bulutlar oluşturuyor."),
        (plot_parallel_coordinates(prof), "Parallel coordinates: yüksek cirolu müşterileri ayıran şey işlem sayısıdır, sepet/fiyat değil."),
        (plot_landscape(df), "Landscapes: fiyat×adet frekans yüzeyi düz (bağımsız, düzgün dağılım); kategori×ay ciro yüzeyinde trend yok."),
        (plot_chernoff_faces(prof), "Chernoff yüzleri: yüzler farklı görünse de her öznitelik min-max ile [0,1]'e gerilmiştir; gerçek farklar çok küçüktür (ör. ort. sepet yalnızca 121-136 arası). İkon tabanlı yöntemlerin ölçeklemeye duyarlılığı önemli bir derstir."),
        (plot_stick_figures(prof), "Stick figures: uzuv açıları müşteriler arasında küçük farklar gösterir."),
        (plot_star_glyphs(prof), "Star glyphs: ikonların şekilleri farklı görünse de değerler min-max ölçekli olduğundan küçük farklar büyütülmüştür (ölçekleme yorumu etkiler!)."),
        (plot_treemap(df), "Tree-map: ciro kategoriler arasında neredeyse eşit; 'Ev & Elektronik' ile 'Gıda & İçecek' departmanları kategori sayısıyla orantılı."),
        (plot_sunburst(df), "Sunburst: Online ve In-store ciroları eşit, her lokasyonda kategori payları aynı."),
        (plot_dimensional_stacking(df), "Dimensional stacking: 4 kategorik boyutun 144 kombinasyonunda ortalama sepet ~110-150 arasında rastgele değişiyor."),
        (plot_worlds_within_worlds(df), "Worlds-within-worlds: dış koordinat (lokasyon, ödeme) değişse de iç dünyadaki fiyat×adet→toplam yüzeyi aynı."),
        (plot_tag_cloud(df), "Tag cloud: en yüksek cirolu ürünler yüksek item numaralı (pahalı) ürünlerdir; item numarası fiyatı kodlar."),
        (plot_customer_network(df), "Sosyal ağ: müşteri benzerlik ağında belirgin topluluk yok; bağlar dairesel düzende homojen dağılmış."),
    ]
    for path, cap in items:
        rep.fig(path, cap)
    rep.save()


if __name__ == "__main__":
    run()
