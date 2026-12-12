"""
reduction.py  (Modül 8 - Duyuru 5.8 Veri İndirgeme + 5.9 Boyut İndirgeme)
========================================================================
Her yöntem için: başlangıç boyutu, işlem sonrası boyut, indirgeme oranı ve
bilgi kaybı raporlanır (Duyuru 5.8 son paragraf).

Parametrik      : doğrusal / çoklu / doğrusal olmayan regresyon, log-lineer model
Parametrik değil: histogram, kümeleme tabanlı indirgeme, SRSWOR, SRSWR,
                  tabakalı örnekleme, küme örnekleme
Diğer           : veri küpü (roll-up / drill-down), kayıpsız sıkıştırma (gzip,
                  kategorik tip), kayıplı sıkıştırma (Haar DWT, elle yazılmış)
Boyut indirgeme : PCA açıklanan varyans analizi
"""
import gzip
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.preprocessing import StandardScaler

from . import config as C
from .cleaning import build_clean_dataset
from .data_loader import load_raw
from .utils import Report, banner, save_table, savefig, set_style

SECTION = "08_reduction"


# --------------------------------------------------------------------------
# Haar dalgacık dönüşümü (Discrete Wavelet Transform) - elle
# --------------------------------------------------------------------------
def haar_dwt(x):
    """Uzunluğu 2'nin kuvveti olan sinyal için tam Haar ayrışımı.
    Her seviyede: a = (x_2i + x_2i+1)/√2 (yaklaşım), d = (x_2i - x_2i+1)/√2 (detay)."""
    x = np.asarray(x, float)
    coeffs = []
    a = x
    while len(a) > 1:
        even, odd = a[0::2], a[1::2]
        coeffs.append((even - odd) / np.sqrt(2))
        a = (even + odd) / np.sqrt(2)
    return np.concatenate([a] + coeffs[::-1])


def haar_idwt(c):
    c = np.asarray(c, float)
    a = c[:1]
    pos = 1
    while pos < len(c):
        d = c[pos:pos + len(a)]
        out = np.empty(2 * len(a))
        out[0::2] = (a + d) / np.sqrt(2)
        out[1::2] = (a - d) / np.sqrt(2)
        a = out
        pos += len(d)
    return a


def kb(nbytes):
    return nbytes / 1024


# --------------------------------------------------------------------------
def sampling_comparison(df, frac=0.10):
    rng = np.random.default_rng(C.RANDOM_STATE)
    n = len(df)
    m = int(n * frac)
    custs = df.customer_id.unique()
    pick = rng.choice(custs, max(1, round(len(custs) * frac)), replace=False)
    samples = {
        "SRSWOR": df.sample(m, random_state=C.RANDOM_STATE),
        "SRSWR": df.iloc[rng.choice(n, m, replace=True)],
        "Tabakalı (kategori)": df.groupby("category", observed=True, group_keys=False)
                                 .apply(lambda g: g.sample(frac=frac, random_state=C.RANDOM_STATE)),
        f"Küme örnekleme ({len(pick)} müşteri)": df[df.customer_id.isin(pick)],
    }
    full_cat = df.category.value_counts(normalize=True)
    rows = []
    for name, s in samples.items():
        cat = s.category.value_counts(normalize=True).reindex(full_cat.index, fill_value=0)
        rows.append({
            "yöntem": name, "kayıt": len(s), "tekil kayıt": s[C.ID_COL].nunique(),
            "indirgeme oranı %": (1 - len(s) / n) * 100,
            "ortalama tutar": s[C.AMOUNT].mean(),
            "ortalama hata %": abs(s[C.AMOUNT].mean() - df[C.AMOUNT].mean()) / df[C.AMOUNT].mean() * 100,
            "KS istatistiği (tutar)": stats.ks_2samp(s[C.AMOUNT], df[C.AMOUNT]).statistic,
            "kategori oranı maks. sapma (puan)": (cat - full_cat).abs().max() * 100,
        })
    return pd.DataFrame(rows).set_index("yöntem"), samples


def data_cube(df):
    cube = df.pivot_table(index=["year", "category"], columns="location", values=C.AMOUNT,
                          aggfunc="sum", observed=True)
    roll_dept = df.pivot_table(index="year", columns="department", values=C.AMOUNT, aggfunc="sum",
                               observed=True)
    roll_year = df.groupby("year")[C.AMOUNT].sum()
    drill = df.pivot_table(index=df.date.dt.to_period("Q").astype(str), columns="category",
                           values=C.AMOUNT, aggfunc="sum", observed=True)
    return cube, roll_dept, roll_year, drill


def log_linear_model(df):
    """Kategori × ödeme × lokasyon sayım tablosu için bağımsızlık log-lineer modeli:
    log μ_ijk = λ + λ_i(kategori) + λ_j(ödeme) + λ_k(lokasyon)
    Poisson GLM ile tahmin edilir; G² (deviance) ile doymuş modele karşı test edilir."""
    ct = df.groupby(["category", "payment_method", "location"], observed=True).size().rename("n").reset_index()
    X = pd.get_dummies(ct[["category", "payment_method", "location"]], drop_first=True, dtype=float)
    pr = PoissonRegressor(alpha=0, max_iter=1000).fit(X, ct["n"])
    mu = pr.predict(X)
    y = ct["n"].values
    g2 = 2 * np.sum(y * np.log(y / mu))
    dof = len(ct) - (X.shape[1] + 1)
    p = 1 - stats.chi2.cdf(g2, dof)
    return ct.assign(beklenen=mu), X.shape[1] + 1, g2, dof, p


def run():
    banner("MODÜL 8 - VERİ İNDİRGEME VE BOYUT İNDİRGEME")
    set_style()
    rep = Report("08_reduction", "Modül 8 - Veri İndirgeme ve Boyut İndirgeme")
    df, _, _, _ = build_clean_dataset()
    summary = []

    # 1) Örnekleme
    samp, samples = sampling_comparison(df, 0.10)
    save_table(samp, "sampling_comparison", SECTION)
    rep.h("1. Örnekleme yöntemleri (%10)")
    rep.table(samp, floatfmt=".3f")
    rep.p("SRSWR'de bazı kayıtlar birden fazla kez seçildiği için tekil kayıt sayısı örneklem boyutundan "
          "küçüktür. Tabakalı örnekleme kategori oranlarını birebir korur (sapma ≈ 0). Küme örneklemede "
          "örneklem boyutu, seçilen kümelerin büyüklüğüne bağlıdır ve rastlantısaldır. Tüm yöntemlerde KS "
          "istatistiği küçüktür, yani tutar dağılımı korunur.")
    fig, axes = plt.subplots(1, len(samples), figsize=(16, 3.6), sharey=True)
    for ax, (name, s) in zip(axes, samples.items()):
        ax.hist(df[C.AMOUNT], bins=30, density=True, color="#cfcfcf", label="tüm veri")
        ax.hist(s[C.AMOUNT], bins=30, density=True, histtype="step", lw=2, color=C.theme(3)[0],
                label="örneklem")
        ax.set_title(f"{name}\nn={len(s):,}", fontsize=10)
    axes[0].legend()
    fig.suptitle("Örneklem dağılımları tüm veriyle karşılaştırması (tutar)", fontweight="bold", y=1.05)
    rep.fig(savefig(fig, "sampling_distributions", SECTION), "Örneklemler tutar dağılımını korur.")
    for name, s in samples.items():
        summary.append((f"Örnekleme: {name}", len(df), len(s), "kayıt",
                        f"KS={stats.ks_2samp(s[C.AMOUNT], df[C.AMOUNT]).statistic:.3f}"))

    # 2) Veri küpü
    cube, roll_dept, roll_year, drill = data_cube(df)
    for t, n in [(cube, "cube_year_category_location"), (roll_dept, "rollup_year_department"),
                 (roll_year.to_frame(), "rollup_year"), (drill, "drilldown_quarter_category")]:
        save_table(t, n, SECTION)
    rep.h("2. Veri küpü (Data Cube) - roll-up ve drill-down")
    rep.p(f"Küp: yıl × kategori × lokasyon = {cube.size} hücre (ciro toplamı). {len(df):,} kayıt → "
          f"{cube.size} hücre (%{(1 - cube.size / len(df)) * 100:.2f} indirgeme).")
    rep.table(cube.head(8), floatfmt=",.0f")
    rep.p("**Roll-up** (kategori → departman, sonra yalnızca yıl):")
    rep.table(roll_dept, floatfmt=",.0f")
    rep.table(roll_year.to_frame(), floatfmt=",.0f")
    rep.p("2025 yalnızca 18 gün içerdiği için düşük görünür. Bu, özetlenmiş verinin eksik dönem bilgisi "
          "olmadan yanlış yorumlanabileceğini gösterir.")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw=dict(width_ratios=[1, 2]))
    im = axes[0].imshow(roll_dept.values, cmap=C.seq(10), aspect="auto")
    axes[0].set_xticks(range(roll_dept.shape[1]))
    axes[0].set_xticklabels(roll_dept.columns)
    axes[0].set_yticks(range(len(roll_dept)))
    axes[0].set_yticklabels(roll_dept.index)
    for i in range(roll_dept.shape[0]):
        for j in range(roll_dept.shape[1]):
            v = roll_dept.values[i, j]
            axes[0].text(j, i, f"{v / 1e3:,.0f}K", ha="center", va="center",
                         color="white" if v > roll_dept.values.max() * 0.6 else "#191919")
    axes[0].set_title("Roll-up: yıl × departman")
    axes[0].grid(False)
    im = axes[1].imshow(drill.T.values, cmap=C.seq(11), aspect="auto")
    axes[1].set_yticks(range(drill.shape[1]))
    axes[1].set_yticklabels(drill.columns, fontsize=8)
    axes[1].set_xticks(range(len(drill)))
    axes[1].set_xticklabels(drill.index, rotation=90, fontsize=8)
    axes[1].set_title("Drill-down: çeyrek × kategori")
    axes[1].grid(False)
    fig.colorbar(im, ax=axes[1], fraction=0.02, label="Ciro")
    rep.fig(savefig(fig, "data_cube_rollup_drilldown", SECTION),
            "Roll-up genel tabloyu, drill-down ayrıntıyı gösterir; çeyrekler arası belirgin desen yok.")
    summary.append(("Veri küpü (yıl×kategori×lokasyon)", len(df), cube.size, "kayıt→hücre",
                    "toplamlar kayıpsız, kayıt ayrıntısı kaybolur"))

    # 3) Histogram analizi
    counts, edges = np.histogram(df[C.AMOUNT], bins=20)
    mid = (edges[:-1] + edges[1:]) / 2
    b = np.clip(np.digitize(df[C.AMOUNT], edges) - 1, 0, 19)
    recon = mid[b]
    rmse = np.sqrt(((df[C.AMOUNT] - recon) ** 2).mean())
    hist_tab = pd.DataFrame({"alt sınır": edges[:-1], "üst sınır": edges[1:], "sayı": counts})
    save_table(hist_tab, "histogram_reduction", SECTION, index=False)
    rep.h("3. Histogram analizi ile indirgeme")
    rep.p(f"{len(df):,} tutar değeri, 20 kova (alt sınır, üst sınır, sayı) = 60 sayı ile temsil edilir. "
          f"Kova orta noktasıyla geri oluşturmada RMSE = {rmse:.2f}. Ortalama tutar {df[C.AMOUNT].mean():.2f} olduğundan "
          f"göreli hata ≈ %{rmse / df[C.AMOUNT].mean() * 100:.1f}'dir.")
    summary.append(("Histogram (20 kova)", len(df), 60, "değer", f"RMSE={rmse:.2f}"))

    # 4) Kümeleme tabanlı
    P = df[["price", "quantity"]].astype(float).values
    uniq = df.groupby(["price", "quantity"], observed=True).size()
    rep.h("4. Kümeleme tabanlı indirgeme")
    rep.p(f"(fiyat, adet) çiftlerinin yalnızca **{len(uniq)}** farklı kombinasyonu vardır. Veri, "
          f"{len(df):,} satır yerine {len(uniq)} (fiyat, adet, sayı) üçlüsüyle **kayıpsız** temsil edilebilir. "
          "Bu, kesikli verinin doğal bir sıkıştırmasıdır.")
    rows = []
    for k in [10, 25, 50, 100]:
        km = KMeans(k, n_init=5, random_state=C.RANDOM_STATE).fit(P)
        rows.append({"küme (prototip)": k, "SSE": km.inertia_,
                     "ortalama kayıp (birim)": np.sqrt(km.inertia_ / len(P)),
                     "indirgeme oranı %": (1 - k / len(P)) * 100})
    ktab = pd.DataFrame(rows).set_index("küme (prototip)")
    save_table(ktab, "clustering_reduction", SECTION)
    rep.table(ktab, floatfmt=".3f")
    summary.append(("Kümeleme: tekil (fiyat, adet) + sayı", len(df), len(uniq), "satır", "kayıpsız"))
    summary.append(("Kümeleme: 50 k-means prototipi", len(df), 50, "satır",
                    f"RMS={ktab.loc[50, 'ortalama kayıp (birim)']:.2f}"))

    # 5) Parametrik: regresyon
    rep.h("5. Parametrik yöntemler: regresyon ve log-lineer model")
    lp, lq, lt = np.log(df.price), np.log(df.quantity), np.log(df[C.AMOUNT])
    lin = LinearRegression().fit(np.c_[lp, lq], lt)
    r2_log = lin.score(np.c_[lp, lq], lt)
    mlr = LinearRegression().fit(df[["price", "quantity"]], df[C.AMOUNT])
    r2_lin = mlr.score(df[["price", "quantity"]], df[C.AMOUNT])
    rmse_lin = np.sqrt(((mlr.predict(df[["price", "quantity"]]) - df[C.AMOUNT]) ** 2).mean())
    simple = LinearRegression().fit(df[["quantity"]], df[C.AMOUNT])
    r2_simple = simple.score(df[["quantity"]], df[C.AMOUNT])
    reg_tab = pd.DataFrame({
        "model": ["Basit doğrusal: total ~ quantity", "Çoklu doğrusal: total ~ price + quantity",
                  "Doğrusal olmayan (log-log): log total ~ log price + log quantity"],
        "parametreler": [f"b0={simple.intercept_:.2f}, b1={simple.coef_[0]:.2f}",
                         f"b0={mlr.intercept_:.2f}, b_p={mlr.coef_[0]:.2f}, b_q={mlr.coef_[1]:.2f}",
                         f"b0={lin.intercept_:.4f}, b_p={lin.coef_[0]:.4f}, b_q={lin.coef_[1]:.4f}"],
        "R²": [r2_simple, r2_lin, r2_log],
    })
    save_table(reg_tab, "regression_reduction", SECTION, index=False)
    rep.table(reg_tab, index=False, floatfmt=".4f")
    rep.p("Log-log modelin katsayıları tam olarak b0=0, b_p=1, b_q=1 ve R²=1'dir, yani total = price × quantity. "
          f"Bu durumda total_spent kolonunun {len(df):,} değeri yerine **3 parametre** saklamak yeterlidir. Kolon "
          "**kayıpsız** biçimde yeniden hesaplanabilir. Bu, parametrik veri indirgemenin ideal örneğidir. Doğrusal "
          f"çoklu regresyon ise ilişkiyi yalnızca yaklaşık temsil eder (RMSE={rmse_lin:.2f}, kayıplı).")
    summary.append(("Parametrik: log-log regresyon (total kolonu)", len(df), 3, "değer", "kayıpsız (R²=1)"))
    summary.append(("Parametrik: çoklu doğrusal regresyon", len(df), 3, "değer", f"RMSE={rmse_lin:.2f}"))

    ct, n_par, g2, dof, p = log_linear_model(df)
    save_table(ct, "loglinear_counts", SECTION, index=False)
    rep.p(f"**Log-lineer model:** kategori × ödeme × lokasyon sayım tablosu {len(ct)} hücredir. Bağımsızlık "
          f"modeli (yalnızca ana etkiler) {n_par} parametre kullanır. Doymuş modele karşı G² = {g2:.2f}, "
          f"sd = {dof}, p = {p:.3f}. "
          + ("p > 0.05: bağımsızlık modeli reddedilemez. Tablo, 48 hücre yerine 11 parametreyle yeterince "
             "temsil edilir." if p > 0.05 else "p < 0.05: etkileşim terimleri gereklidir."))
    summary.append(("Log-lineer model (sayım tablosu)", len(ct), n_par, "hücre→parametre", f"G²={g2:.1f}, p={p:.2f}"))

    # 6) DWT
    daily = df.groupby("date")[C.AMOUNT].sum().asfreq("D", fill_value=0)
    sig = daily.values[-1024:]
    coef = haar_dwt(sig)
    assert np.allclose(haar_idwt(coef), sig)
    rows = []
    recon = {}
    for keep in [0.02, 0.05, 0.10, 0.25, 0.50]:
        k = int(len(coef) * keep)
        c = coef.copy()
        c[np.argsort(np.abs(c))[:-k]] = 0
        r = haar_idwt(c)
        recon[keep] = r
        rows.append({"tutulan katsayı %": keep * 100, "katsayı": k,
                     "sıkıştırma oranı": len(coef) / k,
                     "RMSE": np.sqrt(((r - sig) ** 2).mean()),
                     "enerji korunan %": (c ** 2).sum() / (coef ** 2).sum() * 100})
    dwt_tab = pd.DataFrame(rows).set_index("tutulan katsayı %")
    save_table(dwt_tab, "dwt_compression", SECTION)
    rep.h("6. Dalgacık dönüşümü (Haar DWT) ile kayıplı sıkıştırma")
    rep.p("Son 1024 günün günlük ciro serisi elle yazılmış Haar DWT ile ayrıştırılmış, en büyük katsayılar "
          "tutulup diğerleri sıfırlanmıştır. Tüm katsayılar tutulduğunda ters dönüşüm orijinali birebir verir "
          "(doğrulanmıştır).")
    rep.table(dwt_tab, floatfmt=".3f")
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    t = daily.index[-1024:]
    axes[0].plot(t, sig, color="#cfcfcf", lw=0.8, label="orijinal")
    axes[0].plot(t, recon[0.05], color=C.theme(5)[0], lw=1.5, label="%5 katsayı")
    axes[0].plot(t, recon[0.02], color=C.theme(5)[1], lw=1.5, label="%2 katsayı")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Haar DWT ile sıkıştırılmış günlük ciro")
    axes[1].plot(t[-120:], sig[-120:], color="#9c9c9c", lw=1, marker="o", markersize=2, label="orijinal")
    axes[1].plot(t[-120:], recon[0.25][-120:], color=C.theme(5)[0], lw=1.5, label="%25 katsayı")
    axes[1].legend(loc="upper right")
    axes[1].set_title("Yakınlaştırma: son 120 gün")
    rep.fig(savefig(fig, "dwt_reconstruction", SECTION),
            "Az sayıda katsayı genel düzeyi korur, günlük gürültüyü atar. Bu, aynı zamanda bir düzleştirmedir.")
    best = dwt_tab.loc[10.0]
    summary.append(("Haar DWT (%10 katsayı)", 1024, int(best["katsayı"]), "değer", f"RMSE={best['RMSE']:.1f}"))

    # 7) Kayıpsız sıkıştırma
    raw_bytes = C.DATA_RAW.read_bytes()
    gz = gzip.compress(raw_bytes)
    raw_mem = load_raw().memory_usage(deep=True).sum()
    clean_mem = df.memory_usage(deep=True).sum()
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    clean_csv = buf.getvalue().encode()
    comp = pd.DataFrame({
        "temsil": ["Ham CSV (disk)", "Ham CSV gzip (kayıpsız)", "Ham DataFrame (bellek)",
                   "Temiz DataFrame, kategorik tipler (bellek)", "Temiz CSV gzip"],
        "boyut (KB)": [kb(len(raw_bytes)), kb(len(gz)), kb(raw_mem), kb(clean_mem),
                       kb(len(gzip.compress(clean_csv)))],
    }).set_index("temsil")
    comp["ham CSV'ye oran"] = comp["boyut (KB)"] / comp["boyut (KB)"].iloc[0]
    save_table(comp, "lossless_compression", SECTION)
    rep.h("7. Kayıpsız sıkıştırma ve veri boyutu")
    rep.table(comp, floatfmt=".3f")
    rep.p("gzip, tekrar eden metinleri (TXN_, CUST_, kategori adları) sözlükle kodlayarak kayıpsız sıkıştırır. "
          "pandas 'category' tipi de aynı fikri bellek içinde uygular: her metin değeri bir kez saklanır, satırlarda "
          "yalnızca tam sayı kodu tutulur.")
    summary.append(("gzip (kayıpsız)", len(raw_bytes), len(gz), "bayt", "kayıpsız"))
    summary.append(("Kategorik tip (kayıpsız)", raw_mem, clean_mem, "bayt", "kayıpsız"))

    # 8) PCA
    num = df[["price", "quantity", C.AMOUNT, "item_no", "month", "dayofweek"]].astype(float)
    oh = pd.get_dummies(df[["category", "payment_method", "location", "discount", "customer_id"]], dtype=float)
    Xall = StandardScaler().fit_transform(pd.concat([num, oh], axis=1))
    ev_all = PCA().fit(Xall).explained_variance_ratio_
    X3 = StandardScaler().fit_transform(df[["price", "quantity", C.AMOUNT]])
    ev3 = PCA().fit(X3).explained_variance_ratio_
    n90 = int(np.searchsorted(np.cumsum(ev_all), 0.90) + 1)
    n95 = int(np.searchsorted(np.cumsum(ev_all), 0.95) + 1)
    rep.h("8. Boyut indirgeme: PCA")
    rep.p(f"Tüm özellikler (one-hot dahil) {Xall.shape[1]} boyuttur. %90 varyans için **{n90}**, %95 için "
          f"**{n95}** bileşen gerekir. Bileşenler neredeyse eşit varyans taşır, çünkü özellikler birbirinden "
          "bağımsızdır ve PCA sıkıştıracak ortak yapı bulamaz. Sepet davranışı özellikleri (fiyat, adet, tutar) ise: " +
          ", ".join(f"PC{i + 1}=%{v * 100:.1f}" for i, v in enumerate(ev3)) +
          ". Tutar fiyat ve adetin fonksiyonu olduğu için son bileşen küçük kalır (fazlalık).")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].bar(range(1, len(ev_all) + 1), ev_all, color=C.PALETTE["neutral"])
    axes[0].plot(range(1, len(ev_all) + 1), np.cumsum(ev_all), color=C.theme(1)[0], lw=2, label="kümülatif")
    axes[0].axhline(0.9, color=C.theme(1)[1], ls="--", lw=1)
    axes[0].set_title(f"Tüm özellikler ({Xall.shape[1]} boyut): %90 için {n90} bileşen")
    axes[0].set_xlabel("Bileşen")
    axes[0].legend()
    axes[1].bar(["PC1", "PC2", "PC3"], ev3, color=C.theme(1)[0])
    for i, v in enumerate(ev3):
        axes[1].text(i, v, f"%{v * 100:.1f}", ha="center", va="bottom")
    axes[1].set_title("Fiyat, adet, tutar (3 boyut)")
    rep.fig(savefig(fig, "pca_scree", SECTION), "PCA scree grafikleri.")
    summary.append(("PCA (tüm özellikler, %90)", Xall.shape[1], n90, "boyut", "%10 varyans kaybı"))

    st = pd.DataFrame(summary, columns=["yöntem", "başlangıç boyutu", "sonraki boyut", "birim", "bilgi kaybı"])
    st["indirgeme oranı %"] = (1 - st["sonraki boyut"] / st["başlangıç boyutu"]) * 100
    save_table(st, "reduction_summary", SECTION, index=False)
    rep.h("ÖZET: Veri indirgeme yöntemleri")
    rep.table(st, index=False, floatfmt=".2f")
    rep.save()
    print(st.to_string(index=False))


if __name__ == "__main__":
    run()
