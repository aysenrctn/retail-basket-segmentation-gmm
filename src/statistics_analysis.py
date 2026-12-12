"""
statistics_analysis.py  (Modül 1 - Duyuru 5.1)
==============================================
Verinin tanınması ve istatistiksel analiz:
  * Merkezi eğilim: ortalama, ağırlıklı ortalama, kırpılmış ortalama, medyan, mod
  * Dağılım: varyans, standart sapma, ortalama mutlak sapma (MAD), çeyreklikler,
             IQR, beş sayı özeti, çarpıklık, basıklık
  * Normallik: Shapiro-Wilk, D'Agostino K^2, Kolmogorov-Smirnov, Anderson-Darling
  * İlişki: kovaryans matrisi, Pearson & Spearman korelasyon matrisi
  * Kategorik ilişki: Ki-kare testi ve Cramér's V matrisi
  * Ek: Kategoriye göre harcama için Kruskal-Wallis testi, eksik değer
        mekanizması (MCAR) için ki-kare testleri
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .data_loader import ATTRIBUTE_TYPES, load_typed
from .utils import Report, banner, save_table

SECTION = "01_statistics"


# --------------------------------------------------------------------------
# Tanımlayıcı istatistikler (formüller elle de yazılmıştır)
# --------------------------------------------------------------------------
def mean_absolute_deviation(x):
    """MAD = (1/n) * Σ|x_i - x̄|"""
    x = np.asarray(x, dtype=float)
    return np.mean(np.abs(x - x.mean()))


def weighted_mean(x, w):
    """x̄_w = Σ w_i x_i / Σ w_i"""
    x, w = np.asarray(x, float), np.asarray(w, float)
    return np.sum(w * x) / np.sum(w)


def descriptive_table(df):
    rows = {}
    for col in C.NUMERIC_COLS:
        x = df[col].dropna()
        q1, q2, q3 = x.quantile([0.25, 0.50, 0.75])
        rows[col] = {
            "n (dolu)": len(x),
            "eksik": df[col].isna().sum(),
            "ortalama": x.mean(),
            "kırpılmış ort. (%10)": stats.trim_mean(x, 0.10),
            "medyan": x.median(),
            "mod": x.mode().iloc[0],
            "varyans": x.var(ddof=1),
            "std. sapma": x.std(ddof=1),
            "ort. mutlak sapma (MAD)": mean_absolute_deviation(x),
            "değişim katsayısı": x.std(ddof=1) / x.mean(),
            "min": x.min(), "Q1": q1, "Q2": q2, "Q3": q3, "max": x.max(),
            "IQR": q3 - q1,
            "açıklık (range)": x.max() - x.min(),
            "çarpıklık": stats.skew(x),
            "basıklık (excess)": stats.kurtosis(x),
        }
    return pd.DataFrame(rows).T


def weighted_means(df):
    """Ağırlıklı ortalama örnekleri:
    * Birim fiyatın adet ile ağırlıklı ortalaması = satılan 1 ürünün ortalama fiyatı
    * Adetin harcama ile ağırlıklı ortalaması
    """
    d = df.dropna(subset=["price", "quantity", "total_spent"])
    return pd.DataFrame({
        "ölçüm": ["Birim fiyat (adet ağırlıklı)", "Birim fiyat (basit ortalama)",
                  "Adet (harcama ağırlıklı)", "Adet (basit ortalama)"],
        "değer": [weighted_mean(d.price, d.quantity), d.price.mean(),
                  weighted_mean(d.quantity, d.total_spent), d.quantity.mean()],
    }).set_index("ölçüm")


def five_number_summary(df):
    out = {}
    for col in C.NUMERIC_COLS:
        x = df[col].dropna()
        out[col] = {"Minimum": x.min(), "Q1": x.quantile(.25), "Medyan": x.median(),
                    "Q3": x.quantile(.75), "Maksimum": x.max()}
    return pd.DataFrame(out).T


def normality_tests(df, sample_size=5000):
    rng = np.random.default_rng(C.RANDOM_STATE)
    rows = []
    for col in C.NUMERIC_COLS:
        x = df[col].dropna().values
        xs = rng.choice(x, size=min(sample_size, len(x)), replace=False)  # Shapiro n<=5000
        sw = stats.shapiro(xs)
        da = stats.normaltest(x)
        ks = stats.kstest((x - x.mean()) / x.std(ddof=1), "norm")
        ad = stats.anderson(x, dist="norm")
        rows.append({
            "özellik": col,
            "Shapiro-Wilk W": sw.statistic, "Shapiro p": sw.pvalue,
            "D'Agostino K²": da.statistic, "D'Agostino p": da.pvalue,
            "KS D": ks.statistic, "KS p": ks.pvalue,
            "Anderson A²": ad.statistic, "Anderson kritik (%5)": ad.critical_values[2],
            "Normal mi? (α=0.05)": "Hayır" if da.pvalue < 0.05 else "Evet",
        })
    return pd.DataFrame(rows).set_index("özellik")


def numeric_frame(df):
    """Korelasyon/kovaryans için sayısal görünüm (tarih -> gün sayısı, bool -> 0/1)."""
    d = df[C.NUMERIC_COLS].copy()
    d["date_ordinal"] = (df[C.DATE_COL] - df[C.DATE_COL].min()).dt.days
    d["discount"] = df["discount"].astype("float")
    d["item_no"] = df["item"].str.extract(r"Item_(\d+)_")[0].astype(float)
    return d


# --------------------------------------------------------------------------
# Kategorik ilişkiler: Ki-kare ve Cramér's V
# --------------------------------------------------------------------------
def cramers_v(x, y):
    """V = sqrt( χ² / (n * (min(r,c) - 1)) )"""
    ct = pd.crosstab(x, y)
    chi2, p, dof, _ = stats.chi2_contingency(ct, correction=False)
    n = ct.values.sum()
    r, c = ct.shape
    v = np.sqrt(chi2 / (n * (min(r, c) - 1))) if min(r, c) > 1 else np.nan
    return chi2, p, dof, v


def chi_square_table(df, cols):
    rows = []
    for a, b in itertools.combinations(cols, 2):
        d = df[[a, b]].dropna()
        chi2, p, dof, v = cramers_v(d[a], d[b])
        rows.append({"özellik 1": a, "özellik 2": b, "χ²": chi2, "sd": dof,
                     "p-değeri": p, "Cramér's V": v,
                     "bağımlı mı? (α=0.05)": "Evet" if p < 0.05 else "Hayır"})
    return pd.DataFrame(rows)


def cramers_v_matrix(df, cols):
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for a, b in itertools.combinations(cols, 2):
        d = df[[a, b]].dropna()
        v = cramers_v(d[a], d[b])[3]
        m.loc[a, b] = m.loc[b, a] = v
    return m


def missingness_mcar_tests(df):
    """Eksiklik bir kategoriye bağlı mı? (MCAR varsayımının ki-kare ile sınanması)
    H0: eksik olma durumu ile kategorik özellik bağımsızdır."""
    rows = []
    for miss_col in ["item", "price", "quantity", "discount"]:
        flag = df[miss_col].isna().map({True: "eksik", False: "dolu"})
        for by in ["category", "payment_method", "location", "customer_id"]:
            chi2, p, dof, v = cramers_v(flag, df[by])
            rows.append({"eksik kolon": miss_col, "karşılaştırılan": by,
                         "χ²": chi2, "p-değeri": p, "Cramér's V": v})
    out = pd.DataFrame(rows)
    # Çoklu test düzeltmesi: 16 test birlikte yapıldığından Bonferroni (α / test sayısı)
    alpha_bonf = 0.05 / len(out)
    out["anlamlı (α=0.05)"] = np.where(out["p-değeri"] < 0.05, "Evet", "Hayır")
    out["sonuç (Bonferroni)"] = np.where(out["p-değeri"] < alpha_bonf, "MCAR değil", "MCAR ile uyumlu")
    return out


def group_difference_tests(df):
    """Sepet tutarı kategorik özelliklere göre farklılaşıyor mu? (Kruskal-Wallis)"""
    rows = []
    d = df.dropna(subset=[C.AMOUNT])
    for by in ["category", "payment_method", "location", "customer_id", "discount"]:
        dd = d.dropna(subset=[by])
        groups = [g[C.AMOUNT].values for _, g in dd.groupby(by)]
        h, p = stats.kruskal(*groups)
        rows.append({"grup": by, "grup sayısı": len(groups), "H": h, "p-değeri": p,
                     "medyanlar farklı mı?": "Evet" if p < 0.05 else "Hayır"})
    return pd.DataFrame(rows).set_index("grup")


# --------------------------------------------------------------------------
def run():
    banner("MODÜL 1 - VERİNİN TANINMASI VE İSTATİSTİKSEL ANALİZ")
    df = load_typed()
    rep = Report("01_statistics", "Modül 1 - Verinin Tanınması ve İstatistiksel Analiz")

    # 1) Genel bilgiler
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "dolu": df.notna().sum(),
        "eksik": df.isna().sum(),
        "eksik %": (df.isna().mean() * 100).round(2),
        "tekil değer": df.nunique(),
    })
    save_table(info, "dataset_info", SECTION)
    save_table(ATTRIBUTE_TYPES, "attribute_types", SECTION)
    rep.h("Veri setinin genel yapısı")
    rep.p(f"Kayıt sayısı: **{len(df):,}**, özellik sayısı: **{df.shape[1]}**, "
          f"tarih aralığı: **{df.date.min():%Y-%m-%d} – {df.date.max():%Y-%m-%d}**, "
          f"bellek: **{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB**")
    rep.table(info)
    rep.h("Özellik türleri (Attribute Types)")
    rep.table(ATTRIBUTE_TYPES)

    # 2) Tanımlayıcı istatistikler
    desc = save_table(descriptive_table(df), "descriptive_stats", SECTION)
    wm = save_table(weighted_means(df), "weighted_means", SECTION)
    fns = save_table(five_number_summary(df), "five_number_summary", SECTION)
    rep.h("Tanımlayıcı istatistikler")
    rep.table(desc.T)
    rep.h("Ağırlıklı ortalama", 3)
    rep.table(wm)
    rep.p("Adet ağırlıklı birim fiyat, basit ortalamaya çok yakındır: pahalı ve ucuz ürünler "
          "benzer adetlerde satılmaktadır (fiyat-adet bağımsızlığının ilk işareti).")
    rep.h("Beş sayı özeti", 3)
    rep.table(fns)
    sk = desc["çarpıklık"]
    rep.p(f"**Yorum:** `total_spent` çarpıklığı {sk['total_spent']:.2f} (sağa çarpık), "
          f"`price` {sk['price']:.2f} ve `quantity` {sk['quantity']:.2f} ise ~0'dır. "
          "Basıklık değerleri negatif (≈-1.2) olan fiyat ve adet, **düzgün (uniform)** dağılıma "
          "işaret eder. Toplam harcama ise iki düzgün değişkenin çarpımı olduğu için sağa çarpıktır.")

    # 3) Normallik
    norm = save_table(normality_tests(df), "normality_tests", SECTION)
    rep.h("Normal dağılım analizi")
    rep.table(norm)
    rep.p("Dört testin dördü de üç sayısal değişken için normalliği reddeder (p < 0.05). "
          "Bu nedenle ilişki analizinde Pearson'ın yanında sıra tabanlı Spearman da kullanılmış, "
          "aykırı değer tespitinde yalnızca Z-score'a güvenilmemiştir.")

    # 4) Kovaryans & korelasyon
    num = numeric_frame(df)
    cov = save_table(num.cov(), "covariance_matrix", SECTION)
    pear = save_table(num.corr("pearson"), "correlation_pearson", SECTION)
    spear = save_table(num.corr("spearman"), "correlation_spearman", SECTION)
    rep.h("Kovaryans ve korelasyon analizi")
    rep.table(cov, floatfmt=".2f")
    rep.table(pear, floatfmt=".3f")
    rep.p(f"`total_spent` ile `quantity` (r={pear.loc['total_spent', 'quantity']:.3f}) ve "
          f"`price` (r={pear.loc['total_spent', 'price']:.3f}) güçlü pozitif ilişkilidir. "
          f"`item_no` ile `price` arasında r={pear.loc['item_no', 'price']:.3f}: item kodundaki "
          "numara fiyatı **birebir** belirler (fazlalık / redundancy). Tarih ve indirim ise sepet tutarıyla "
          "ilişkisizdir (|r| < 0.02). Kovaryans ölçeğe bağlı olduğu için (ör. tarih ~10⁴ mertebesi) "
          "yorumlanması zordur; korelasyon bu yüzden tercih edilir.")

    # 5) Ki-kare & Cramér's V
    cat_cols = ["customer_id", "category", "payment_method", "location", "discount"]
    d_cat = df.copy()
    d_cat["discount"] = d_cat["discount"].astype("object")
    d_cat["total_level"] = pd.qcut(df[C.AMOUNT], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    chi = save_table(chi_square_table(d_cat, cat_cols + ["total_level"]), "chi_square_tests",
                     SECTION, index=False)
    cv = save_table(cramers_v_matrix(d_cat, cat_cols + ["total_level"]), "cramers_v_matrix", SECTION)
    rep.h("Ki-kare testi ve Cramér's V")
    rep.table(chi, index=False)
    sig = chi[chi["p-değeri"] < 0.05]
    vmax = chi["Cramér's V"].max()
    rep.p(f"{len(chi)} kategorik çiftten yalnızca {len(sig)} tanesi α=0.05 düzeyinde anlamlıdır; "
          f"en büyük Cramér's V = {vmax:.3f} (V<0.1 = ihmal edilebilir ilişki). Kategorik özellikler arasında "
          "pratik olarak ilişki yoktur → müşteri, ödeme yöntemi, lokasyon ve indirim harcamayı "
          "açıklamaz (**gereksiz/irrelevant özellik adayları**).")

    # 6) Eksiklik mekanizması
    mcar = save_table(missingness_mcar_tests(df), "missingness_mcar_tests", SECTION, index=False)
    rep.h("Eksik değer mekanizması (MCAR testi)")
    rep.table(mcar, index=False)
    alpha_bonf = 0.05 / len(mcar)
    n_raw = (mcar["p-değeri"] < 0.05).sum()
    n_bonf = (mcar["p-değeri"] < alpha_bonf).sum()
    rep.p(f"{len(mcar)} testten {n_raw} tanesi α=0.05'te anlamlıdır; ancak çoklu test yapıldığı için "
          f"Bonferroni düzeltmesi (α={alpha_bonf:.4f}) uygulandığında anlamlı test sayısı **{n_bonf}**'dır. "
          "Yani eksiklik kategorik özelliklerden bağımsızdır, **MCAR** varsayımıyla uyumludur. "
          "Bu durumda satır silme yanlılık üretmez ama bilgi kaybına yol açar; bu yüzden "
          "doldurma (imputation) ve deterministik geri kazanım tercih edilmiştir.")

    # 7) Grup farkları
    kw = save_table(group_difference_tests(df), "kruskal_wallis_target", SECTION)
    rep.h("Sepet tutarının gruplara göre farkı (Kruskal-Wallis)")
    rep.table(kw)
    sig_groups = kw.index[kw["p-değeri"] < 0.05].tolist()
    cat_means = df.groupby("category")["price"].mean().sort_values()
    rep.p(f"Anlamlı fark çıkan gruplar: **{', '.join(sig_groups) or 'yok'}**. "
          f"Kategoriye göre ortalama birim fiyat {cat_means.iloc[0]:.1f} ({cat_means.index[0]}) ile "
          f"{cat_means.iloc[-1]:.1f} ({cat_means.index[-1]}) arasında değiştiği için kategori etkisi "
          "istatistiksel olarak anlamlıdır, ancak Cramér's V≈0.05 ile **pratik etkisi çok küçüktür** "
          "(büyük örneklemde küçük farklar da anlamlı çıkar). Diğer grupların etkisi yoktur.")

    rep.save()
    print(desc[["ortalama", "medyan", "std. sapma", "çarpıklık"]].round(3))
    return {"descriptive": desc, "pearson": pear}


if __name__ == "__main__":
    run()
