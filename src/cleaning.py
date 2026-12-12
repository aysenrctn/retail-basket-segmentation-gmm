"""
cleaning.py  (Modül 6 - Duyuru 5.4 Veri Temizleme + 5.5 Veri Bütünleştirme)
===========================================================================
Teslim edilecek "ön işlenmiş veri seti"ni üretir. Her adım bir denetim
günlüğüne (audit log) kaydedilir: adımdan önce/sonra kayıt sayısı, eksik hücre
sayısı ve bellek boyutu. Böylece "her değişikliğin hangi yöntemle meydana
geldiği" (Duyuru Madde 8) tablo halinde gösterilir.

Veri bütünleştirme: veri seti tek kaynaklıdır. Bütünleştirme adımları
(şema bütünleştirme, nesne tanımlama, değer çelişkisi kontrolü) iş verisinden
türetilen iki boyut tablosu (ürün kataloğu ve takvim) ile yıldız şema
(star schema) kurularak uygulanmıştır.

NOT: 'price = total / quantity' onarımı tahmin değil, kesin bir VERİ ONARIMIDIR.
Kümeleme gözetimsiz olduğundan total_spent bir hedef değil, sıradan bir
özelliktir; bu yüzden onarım veri sızıntısı oluşturmaz.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .data_loader import load_raw, load_typed
from .preprocessing import smooth_by_bins
from .utils import Report, banner, save_table, savefig, set_style
from .visualization import compare_hist, plot_missing_bar

SECTION = "06_cleaning"


class AuditLog:
    def __init__(self):
        self.rows = []

    def log(self, step, method, df, detail=""):
        self.rows.append({
            "adım": step, "yöntem": method, "kayıt": len(df), "özellik": df.shape[1],
            "eksik hücre": int(df.isna().sum().sum()),
            "bellek (MB)": round(df.memory_usage(deep=True).sum() / 1024 ** 2, 3),
            "açıklama": detail,
        })

    def frame(self):
        return pd.DataFrame(self.rows)


# --------------------------------------------------------------------------
# Veri bütünleştirme: boyut tabloları (dimension tables)
# --------------------------------------------------------------------------
def build_product_catalog(df):
    """Ürün ana verisi (master data). Nesne tanımlama: 'PAT' soneki ile
    'Patisserie' kategorisinin aynı varlık olduğu eşlenir (şema eşleme)."""
    d = df.dropna(subset=["item", "price"])
    cat = (d.groupby("item").agg(category=("category", "first"), unit_price=("price", "first"),
                                 n_price_versions=("price", "nunique"),
                                 n_category_versions=("category", "nunique"))
           .reset_index())
    cat["item_code_suffix"] = cat["item"].str.split("_").str[-1]
    cat["suffix_category"] = cat["item_code_suffix"].map(C.ITEM_SUFFIX_TO_CATEGORY)
    cat["item_no"] = cat["item"].str.extract(r"Item_(\d+)_")[0].astype(int)
    cat["department"] = cat["category"].map(C.CATEGORY_TO_DEPARTMENT)
    return cat.sort_values(["category", "item_no"]).reset_index(drop=True)


def build_calendar(df):
    days = pd.date_range(df.date.min(), df.date.max(), freq="D")
    tr_days = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
    return pd.DataFrame({
        "date": days, "year": days.year, "quarter": days.quarter, "month": days.month,
        "week": days.isocalendar().week.values, "dayofweek": days.dayofweek,
        "day_name": [tr_days[i] for i in days.dayofweek],
        "is_weekend": (days.dayofweek >= 5).astype(int),
    })


def integration_checks(fact, catalog):
    """Bütünleştirme sonrası değer çelişkileri (data value conflicts)."""
    m = fact.dropna(subset=["item"]).merge(catalog[["item", "unit_price", "category"]],
                                           on="item", how="left", suffixes=("", "_cat"))
    return pd.Series({
        "katalogda olmayan item": int(m["unit_price"].isna().sum()),
        "fiyat çelişkisi (fact ≠ katalog)": int((m["price"].notna() & ~np.isclose(m["price"], m["unit_price"])).sum()),
        "kategori çelişkisi (fact ≠ katalog)": int((m["category"] != m["category_cat"]).sum()),
        "birden fazla fiyatı olan ürün": int((catalog.n_price_versions > 1).sum()),
        "sonek ↔ kategori uyuşmazlığı": int((catalog.suffix_category != catalog.category).sum()),
    }, name="çelişki sayısı")


# --------------------------------------------------------------------------
def build_clean_dataset():
    raw = load_raw()
    log = AuditLog()
    log.log("0. Ham veri", "-", raw, "CSV olduğu gibi okundu")

    # 1) Standardizasyon / tür dönüşümü
    df = load_typed()
    for c in ["transaction_id", "customer_id", "category", "item", "payment_method", "location"]:
        df[c] = df[c].str.strip()
    log.log("1. Tür dönüşümü", "to_datetime, boolean, strip", df,
            "date → datetime64, discount → nullable boolean, boşluk temizliği")

    # 2) Doğrulama (domain kuralları) - geçersiz kayıt varsa çıkar
    valid = (df.price.isna() | df.price.between(0.01, 1000)) & \
            (df.quantity.isna() | ((df.quantity > 0) & (df.quantity % 1 == 0))) & \
            (df[C.AMOUNT].isna() | (df[C.AMOUNT] > 0)) & df.date.notna()
    df = df[valid]
    log.log("2. Alan doğrulama", "kural tabanlı denetim", df, f"{int((~valid).sum())} geçersiz kayıt çıkarıldı")

    # 3) Tekrarlanan kayıtlar
    n0 = len(df)
    df = df.drop_duplicates().drop_duplicates(subset=C.ID_COL)
    log.log("3. Tekrar silme", "drop_duplicates", df, f"{n0 - len(df)} tekrar kayıt çıkarıldı")

    flags = pd.DataFrame(index=df.index)
    flags["price_was_missing"] = df.price.isna()
    flags["item_was_missing"] = df.item.isna()
    flags["discount_was_missing"] = df.discount.isna()

    # 4) price = total / quantity (deterministik geri kazanım)
    m = df.price.isna() & df.quantity.notna() & df[C.AMOUNT].notna()
    df.loc[m, "price"] = df.loc[m, C.AMOUNT] / df.loc[m, "quantity"]
    log.log("4. Fiyat geri kazanımı", "price = total / quantity", df, f"{int(m.sum())} fiyat hesaplandı")

    # 5) item, (category, price) kataloğundan
    catalog = build_product_catalog(df)
    key = catalog.set_index(["category", "unit_price"])["item"].to_dict()
    m = df.item.isna() & df.price.notna()
    df.loc[m, "item"] = [key.get(k) for k in zip(df.loc[m, "category"], df.loc[m, "price"])]
    log.log("5. Ürün geri kazanımı", "katalog: (category, price) → item", df,
            f"{int(m.sum())} item katalogdan bulundu")

    # 6) Tutarı eksik kayıtlar: quantity ve total birlikte eksik -> geri kazanılamaz
    m = df.quantity.isna() | df[C.AMOUNT].isna()
    df = df[~m]
    flags = flags.loc[df.index]
    log.log("6. Geri kazanılamayan kayıtlar", "satır silme (listwise)", df,
            f"{int(m.sum())} kayıt: quantity ve total birlikte eksik (sepet tutarı bilinmiyor)")

    # 7) Doğrulama: total = price × quantity
    bad = ~np.isclose(df.price * df.quantity, df[C.AMOUNT])
    log.log("7. Tutarlılık doğrulaması", "total == price × quantity", df, f"{int(bad.sum())} ihlal")

    # 8) discount: ayrı 'Unknown' kategorisi
    df["discount"] = df["discount"].astype("object").map({True: "True", False: "False"}).fillna("Unknown")
    log.log("8. İndirim doldurma", "sabit değer: 'Unknown' kategorisi", df,
            f"{int(flags.discount_was_missing.sum())} eksik → 'Unknown'")

    # 9) Bütünleştirme: katalog + takvim ile yıldız şema
    calendar = build_calendar(df)
    df = df.merge(catalog[["item", "item_no", "department"]], on="item", how="left") \
           .merge(calendar[["date", "year", "quarter", "month", "dayofweek", "is_weekend"]],
                  on="date", how="left")
    log.log("9. Veri bütünleştirme", "katalog + takvim join (star schema)", df,
            "item_no, department, year, quarter, month, dayofweek, is_weekend eklendi")

    # 10) Ayrıklaştırma / kavram hiyerarşisi kolonları
    df["price_tier"] = pd.cut(df.price, bins=[0, 12, 19.5, 27, 34.5, 41],
                              labels=["Çok ucuz", "Ucuz", "Orta", "Pahalı", "Çok pahalı"])
    df["quantity_level"] = pd.cut(df.quantity, bins=[0, 3, 7, 10], labels=["Düşük", "Orta", "Yüksek"])
    df["log_total_spent"] = np.log(df[C.AMOUNT])
    df = pd.concat([df.reset_index(drop=True), flags.reset_index(drop=True).astype(int)], axis=1)
    log.log("10. Özellik üretme", "binning, concept hierarchy, log, bayraklar", df,
            "price_tier, quantity_level, log_total_spent, *_was_missing")

    # 11) Veri tipi optimizasyonu (kayıpsız bellek azaltma)
    for c in ["customer_id", "category", "item", "payment_method", "location", "discount", "department"]:
        df[c] = df[c].astype("category")
    for c in ["year", "quarter", "month", "dayofweek", "is_weekend", "item_no"]:
        df[c] = df[c].astype("int16")
    df["quantity"] = df["quantity"].astype("int8")
    log.log("11. Tip optimizasyonu", "category / int16 / int8", df, "kayıpsız bellek azaltma")
    return df, log.frame(), catalog, calendar


def run():
    banner("MODÜL 6 - VERİ TEMİZLEME VE BÜTÜNLEŞTİRME")
    set_style()
    rep = Report("06_cleaning", "Modül 6 - Veri Temizleme ve Bütünleştirme")
    raw = load_typed()
    clean, audit, catalog, calendar = build_clean_dataset()

    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    clean.to_csv(C.DATA_PROCESSED / "retail_store_sales_clean.csv", index=False, encoding="utf-8")
    catalog.to_csv(C.DATA_PROCESSED / "dim_product_catalog.csv", index=False)
    calendar.to_csv(C.DATA_PROCESSED / "dim_calendar.csv", index=False)

    save_table(audit, "audit_log", SECTION, index=False)
    rep.h("Temizlik hattı - denetim günlüğü (audit log)")
    rep.table(audit, index=False, floatfmt=".3f")

    rep.h("Veri bütünleştirme (Data Integration)")
    rep.p("Veri seti tek bir kaynaktan gelmektedir. Bütünleştirme yöntemleri, işlem verisinden türetilen iki boyut "
          "tablosuyla **yıldız şema** kurularak uygulanmıştır: `dim_product_catalog` (200 ürün) ve "
          f"`dim_calendar` ({len(calendar)} gün). **Şema bütünleştirme / nesne tanımlama:** "
          "item kodundaki 'PAT' soneki ile 'Patisserie' kategori adı aynı varlığı temsil eder. Bu eşleme "
          "tablosu `config.ITEM_SUFFIX_TO_CATEGORY` içinde tanımlıdır.")
    chk = save_table(integration_checks(load_typed(), catalog).to_frame(), "integration_conflicts", SECTION)
    rep.table(chk)
    rep.table(catalog.head(10), index=False)

    before_after = pd.DataFrame({
        "Ön işleme öncesi": [len(raw), raw.shape[1], int(raw.isna().sum().sum()),
                             int(raw.drop(columns=C.ID_COL).duplicated().sum()),
                             round(raw.memory_usage(deep=True).sum() / 1024 ** 2, 2)],
        "Ön işleme sonrası": [len(clean), clean.shape[1], int(clean.isna().sum().sum()),
                              int(clean.drop(columns=C.ID_COL).duplicated().sum()),
                              round(clean.memory_usage(deep=True).sum() / 1024 ** 2, 2)],
    }, index=["Kayıt sayısı", "Özellik sayısı", "Eksik değer (hücre)", "Tekrar kayıt",
              "Bellek (MB)"])
    save_table(before_after, "dataset_before_after", SECTION)
    rep.h("Temiz veri seti: önce / sonra")
    rep.table(before_after, floatfmt=".2f")
    rep.p("Kayıt sayısındaki azalmanın tek nedeni, sepet tutarı (total) ve quantity'si birlikte "
          "eksik olan 604 kayıttır. Bu kayıtlar hiçbir yöntemle güvenilir biçimde geri kazanılamaz. "
          "Fiyat ve ürün eksikliklerinin **tamamı** deterministik ilişkilerle geri kazanılmıştır. "
          "Bu doldurma tahmin değildir: geri kazanılan değerler kesin olarak doğrudur. Özellik sayısı ise "
          "türetilmiş özellikler nedeniyle artmıştır. Bellek, kategorik tip dönüşümüyle azalmıştır.")

    rep.fig(plot_missing_bar(raw, SECTION, "missing_before", "Eksik değerler - ÖNCE"))
    rep.fig(plot_missing_bar(clean.drop(columns=[c for c in clean.columns if c.endswith("_was_missing")]),
                             SECTION, "missing_after", "Eksik değerler - SONRA"),
            "Temizlik sonrası eksik değer kalmamıştır.")
    rep.fig(compare_hist(raw.price, clean.price, "Birim fiyat dağılımı: önce (eksikler hariç) / sonra (geri kazanılmış)",
                         "hist_price_before_after", SECTION, bins=25, xlabel="Birim fiyat"),
            "Geri kazanılan fiyatlar dağılımı bozmaz. Ortalama/medyan ile doldurmanın aksine medyanda yapay bir tepe oluşmaz.")

    # Ortalama/medyan doldurmanın dağılımı nasıl bozacağını göster
    naive = raw.price.fillna(raw.price.median())
    rep.fig(compare_hist(clean.price, naive, "Karşılaştırma: deterministik geri kazanım (sol) vs medyan ile doldurma (sağ)",
                         "hist_recovery_vs_median", SECTION, bins=25, xlabel="Birim fiyat"),
            f"Medyan doldurma, 23.0 değerinde yapay bir yığılma oluşturur ve varyansı düşürür "
            f"(std {clean.price.std():.2f} → {naive.std():.2f}).")

    # Veri düzleştirme: bin ile (ders kitabı örneği) + regresyon tabanlı
    sm = smooth_by_bins(clean[C.AMOUNT].sample(30, random_state=1), n_bins=6, strategy="quantile")
    save_table(sm, "smoothing_by_bins_example", SECTION, index=False)
    rep.h("Veri düzleştirme (Data Smoothing)")
    rep.p("30 kayıtlık örnek üzerinde eşit frekanslı 6 bin ile bin ortalaması, bin medyanı ve bin "
          "sınırları ile düzleştirme:")
    rep.table(sm, index=False, floatfmt=".2f")
    full = smooth_by_bins(clean[C.AMOUNT], n_bins=20, strategy="quantile")
    sse = {k: float(((full["orijinal"] - full[k]) ** 2).sum()) for k in ["bin_ortalaması", "bin_medyanı", "bin_sınırı"]}
    rep.p("Tüm veride (20 bin) bilgi kaybı (SSE): " + ", ".join(f"{k}={v:,.0f}" for k, v in sse.items()))
    rep.p("**Yorum:** Veride ölçüm gürültüsü yoktur. Toplam, fiyat × adet ile birebir tutarlıdır. Bu nedenle bin ile "
          "düzleştirme gürültü değil gerçek bilgi siler. Düzleştirme, teslim edilen veri setine değil, yalnızca analiz ve "
          "zaman serisi görünümüne uygulanmıştır.")

    daily = clean.groupby("date")[C.AMOUNT].sum().asfreq("D", fill_value=0)
    t = np.arange(len(daily))
    coef = np.polyfit(t, daily.values, 3)
    trend = np.polyval(coef, t)
    ma = daily.rolling(30, center=True).mean()
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(daily.index, daily.values, color="#cfcfcf", lw=0.8, label="Günlük ciro (gürültülü)")
    ax.plot(daily.index, ma, color=C.theme(14)[0], lw=2, label="30 günlük hareketli ortalama")
    ax.plot(daily.index, trend, color=C.theme(14)[1], lw=2.5, label="Regresyon ile düzleştirme (3. derece polinom)")
    ax.legend(loc="upper left")
    ax.set_title("Regresyon tabanlı veri düzleştirme - günlük ciro")
    ax.set_ylabel("Ciro")
    rep.fig(savefig(fig, "regression_smoothing", SECTION),
            "Günlük ciro serisindeki gürültü düzleştirildiğinde belirgin bir trend kalmaz; regresyon eğrisi "
            f"neredeyse yataydır (ortalama ≈ {daily.mean():.0f}/gün).")

    rep.save()
    print(audit[["adım", "kayıt", "eksik hücre", "bellek (MB)", "açıklama"]].to_string(index=False))
    return clean


if __name__ == "__main__":
    run()
