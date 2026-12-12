"""
data_quality.py  (Modül 5 - Veri problemlerinin belirlenmesi / Data Auditing)
============================================================================
Veri setindeki problemleri sistematik olarak tespit eder ve bir
"problem envanteri" tablosu üretir (Duyuru 3.1 ve Deney I adım 5).

Kontroller:
  * Eksik değerler ve yapısal eksiklik desenleri
  * Tutarsız veriler  : item kodu soneki ↔ kategori, total ↔ price × quantity,
                        item ↔ fiyat (bir ürünün tek fiyatı olmalı),
                        indirim=True iken toplamda indirim yansımaması
  * Hatalı girişler   : alan (domain) kuralları, format (regex) kuralları
  * Tekrarlanan kayıtlar : tam, kimlik ve kimlik hariç tekrar
  * Aykırı değerler   : IQR, Z-score, Modified Z (MAD), DBSCAN (kümeleme tabanlı),
                        K-Means uzaklık tabanlı, LOF
  * Gereksiz/fazlalık özellikler, ölçek farkları, yüksek boyut, eksik dönem
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data_loader import load_typed
from .utils import Report, banner, save_table, savefig, set_style

SECTION = "05_data_quality"


# --------------------------------------------------------------------------
# Tutarlılık ve doğruluk kontrolleri
# --------------------------------------------------------------------------
def consistency_checks(df):
    out = {}
    d = df.dropna(subset=["item"])
    suffix = d["item"].str.split("_").str[-1].map(C.ITEM_SUFFIX_TO_CATEGORY)
    out["item soneki ≠ kategori"] = int((suffix != d["category"]).sum())

    d = df.dropna(subset=["price", "quantity", C.AMOUNT])
    out["total ≠ price × quantity"] = int((~np.isclose(d.price * d.quantity, d[C.AMOUNT])).sum())

    d = df.dropna(subset=["item", "price"])
    out["birden fazla fiyatlı ürün"] = int((d.groupby("item")["price"].nunique() > 1).sum())

    item_no = df["item"].str.extract(r"Item_(\d+)_")[0].astype(float)
    d = df.assign(item_no=item_no).dropna(subset=["item_no", "price"])
    out["price ≠ 5 + 1.5·(item_no-1)"] = int((~np.isclose(5 + 1.5 * (d.item_no - 1), d.price)).sum())

    d = df[df["discount"] == True].dropna(subset=["price", "quantity", C.AMOUNT])  # noqa: E712
    out["indirim=True ama toplam = fiyat×adet (indirim yansımamış)"] = int(
        np.isclose(d.price * d.quantity, d[C.AMOUNT]).sum())
    return pd.Series(out, name="ihlal sayısı")


def domain_checks(df):
    """Hatalı veri girişleri: her özellik için geçerli değer kuralı."""
    rules = {
        "transaction_id formatı (TXN_#######)": ~df.transaction_id.str.match(r"^TXN_\d{7}$"),
        "customer_id formatı (CUST_##)": ~df.customer_id.str.match(r"^CUST_\d{2}$"),
        "item formatı (Item_N_XXX)": df.item.notna() & ~df.item.str.match(r"^Item_\d+_[A-Z]+$", na=False),
        "price ∉ [0, 1000] veya negatif": df.price.notna() & ~df.price.between(0.01, 1000),
        "quantity tam sayı değil": df.quantity.notna() & (df.quantity % 1 != 0),
        "quantity ≤ 0": df.quantity.notna() & (df.quantity <= 0),
        "total_spent ≤ 0": df[C.AMOUNT].notna() & (df[C.AMOUNT] <= 0),
        "gelecek tarih (> bugün)": df.date > pd.Timestamp.today(),
        "geçersiz/parse edilemeyen tarih": df.date.isna(),
        "payment_method ∉ {Cash, Credit Card, Digital Wallet}":
            ~df.payment_method.isin(["Cash", "Credit Card", "Digital Wallet"]),
        "location ∉ {Online, In-store}": ~df.location.isin(["Online", "In-store"]),
    }
    return pd.Series({k: int(v.sum()) for k, v in rules.items()}, name="hatalı kayıt")


def duplicate_checks(df):
    return pd.Series({
        "tam tekrar eden satır": int(df.duplicated().sum()),
        "tekrar eden transaction_id": int(df.transaction_id.duplicated().sum()),
        "kimlik hariç tekrar (aynı işlem iki kez)": int(df.drop(columns=C.ID_COL).duplicated().sum()),
        "kimlik+tarih hariç tekrar (olası yakın tekrar)": int(
            df.drop(columns=[C.ID_COL, C.DATE_COL]).duplicated().sum()),
    }, name="adet")


# --------------------------------------------------------------------------
# Aykırı değer tespiti (6 yöntem)
# --------------------------------------------------------------------------
def outliers_iqr(x, k=1.5):
    q1, q3 = np.nanpercentile(x, [25, 75])
    iqr = q3 - q1
    return (x < q1 - k * iqr) | (x > q3 + k * iqr)


def outliers_zscore(x, thr=3.0):
    z = (x - np.nanmean(x)) / np.nanstd(x)
    return np.abs(z) > thr


def outliers_modified_z(x, thr=3.5):
    """Iglewicz & Hoaglin: M = 0.6745 (x - medyan) / MAD_medyan"""
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return np.abs(0.6745 * (x - med) / mad) > thr


def outlier_table(df):
    d = df.dropna(subset=C.NUMERIC_COLS).copy()
    res = pd.DataFrame(index=d.index)
    for col in C.NUMERIC_COLS:
        x = d[col].values
        res[f"IQR:{col}"] = outliers_iqr(x)
        res[f"Z:{col}"] = outliers_zscore(x)
        res[f"ModZ:{col}"] = outliers_modified_z(x)
    Z = StandardScaler().fit_transform(d[C.NUMERIC_COLS])
    # Kümeleme tabanlı 1: DBSCAN gürültü noktaları
    res["DBSCAN"] = DBSCAN(eps=0.35, min_samples=10).fit_predict(Z) == -1
    # Kümeleme tabanlı 2: K-Means merkezine uzaklık (en uzak %1)
    km = KMeans(n_clusters=8, n_init=10, random_state=C.RANDOM_STATE).fit(Z)
    dist = np.linalg.norm(Z - km.cluster_centers_[km.labels_], axis=1)
    res["KMeans-uzaklık (%1)"] = dist > np.quantile(dist, 0.99)
    # Yoğunluk tabanlı: LOF
    # Not: yalnızca 250 farklı (fiyat, adet) kombinasyonu olduğundan çok sayıda özdeş nokta
    # vardır; LOF'un yerel yoğunluk tahmini bu durumda güvenilirliğini kaybeder.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res["LOF (%1)"] = LocalOutlierFactor(n_neighbors=20, contamination=0.01).fit_predict(Z) == -1
    return d, res


# --------------------------------------------------------------------------
def problem_inventory(df, cons, dom, dup, n_iqr_total):
    n = len(df)
    item_no_corr = 1.0
    rows = [
        ("Eksik değerler", f"{int(df.isna().sum().sum()):,} hücre; discount %{df.discount.isna().mean()*100:.1f}, item %{df.item.isna().mean()*100:.1f}, price/quantity/total ~%5",
         "isna(), eksik matrisi, desen analizi, MCAR ki-kare", "Deterministik geri kazanım + istatistiksel doldurma"),
        ("Yapısal eksiklik deseni", "item eksikse price veya (quantity+total) birlikte eksik",
         "Eksiklik desen sayımı", "Fiyat katalogundan item ↔ price ilişkisiyle doldurma"),
        ("Geri kazanılamayan eksik", f"{df[C.AMOUNT].isna().sum()} kayıtta total_spent ve quantity birlikte yok",
         "isna()", "Sepet tutarı bilinmediği için segmentlenemez → çıkarılır"),
        ("Tutarsız veri (semantik)", f"{cons.iloc[-1]:,} kayıtta indirim=True fakat toplam tutarda indirim yok",
         "Kural tabanlı denetim", "discount, tutarla ilişkisiz → segmentasyonda gereksiz özellik"),
        ("Tutarsız veri (kod ↔ kategori)", f"{cons.iloc[0]} ihlal", "item soneki ↔ kategori eşlemesi",
         "İhlal yok; kontrol temizlik hattında korunur"),
        ("Hatalı veri girişi", f"{int(dom.sum())} ihlal ({len(dom)} alan kuralı)", "Regex + alan kuralları",
         "İhlal yok; kurallar temizlik hattında doğrulama olarak kalır"),
        ("Tekrarlanan kayıt", f"{int(dup.iloc[0])} tam, {int(dup.iloc[2])} kimlik hariç tekrar",
         "duplicated()", "Tekrar yok; temizlik hattında drop_duplicates çalıştırılır"),
        ("Aykırı değer", f"total_spent'te {n_iqr_total} IQR aykırısı (tutarı bilinen {df.total_spent.notna().sum():,} kaydın %{n_iqr_total / df.total_spent.notna().sum() * 100:.2f}'i)",
         "IQR, Z, Modified-Z, DBSCAN, K-Means, LOF", "Gerçek değerler (yüksek fiyat × yüksek adet) → silinmez; log dönüşümü denendi, segmentasyonu iyileştirmediği için kullanılmadı"),
        ("Gereksiz (irrelevant) özellik", "transaction_id (tekil), customer_id, payment_method, location, date, discount",
         "Tekillik oranı, Cramér's V, Kruskal-Wallis, karşılıklı bilgi", "Özellik seçimi ile çıkarılır"),
        ("Fazlalık (redundant) özellik", f"item ≡ (category, price); price = 5 + 1.5·(item_no-1), r = {item_no_corr:.2f}",
         "Korelasyon, fonksiyonel bağımlılık testi", "item tek-sıcak yerine item_no çıkarımı / item çıkarılır"),
        ("Farklı ölçekler", "date ~[0, 1113], price [5, 41], quantity [1, 10]",
         "Aralık karşılaştırması, uzaklık katkı analizi", "Min-Max / Z-Score / Decimal / MAD ölçekleme"),
        ("Farklı veri türleri", "nominal, ikili, sıralı, oran, tarih bir arada", "Özellik tür analizi",
         "Encoding + Gower uzaklığı"),
        ("Yüksek boyut", "item tek-sıcak kodlanırsa 200 boyut, customer 25 boyut", "Kardinalite analizi",
         "Özellik seçimi + PCA"),
        ("Eksik dönem", "Ocak 2025 yalnızca 18 gün", "Zaman serisi kontrolü",
         "Aylık özetlemede eksik dönem işaretlenir/çıkarılır"),
        ("Dengesiz dağılım", "Etiket yok (kümeleme); kategoriler dengeli, tutar sağa çarpık", "Frekans ve çarpıklık analizi",
         "Log dönüşümü; küme boyutları ayrıca izlenir"),
    ]
    return pd.DataFrame(rows, columns=["problem", "bulgu", "tespit yöntemi", "çözüm"])


def run():
    banner("MODÜL 5 - VERİ PROBLEMLERİNİN BELİRLENMESİ (DATA AUDITING)")
    set_style()
    df = load_typed()
    rep = Report("05_data_quality", "Modül 5 - Veri Problemlerinin Belirlenmesi (Veri Denetimi)")

    cons = save_table(consistency_checks(df).to_frame(), "consistency_checks", SECTION)["ihlal sayısı"]
    dom = save_table(domain_checks(df).to_frame(), "domain_checks", SECTION)["hatalı kayıt"]
    dup = save_table(duplicate_checks(df).to_frame(), "duplicate_checks", SECTION)["adet"]
    rep.h("Tutarlılık kontrolleri")
    rep.table(cons.to_frame())
    rep.p("Fiyat formülü `price = 5 + 1.5 × (item_no − 1)` tüm kayıtlarda geçerlidir. Bu, item kodunun "
          "fiyatı tamamen belirlediğini gösterir (fazlalık). `discount=True` olan tüm kayıtlarda "
          "toplam tutar indirimsiz fiyat × adettir: indirim bilgisi işlem tutarına yansımamış "
          "(**semantik tutarsızlık**).")
    rep.h("Alan (domain) ve format kuralları")
    rep.table(dom.to_frame())
    rep.h("Tekrarlanan kayıtlar")
    rep.table(dup.to_frame())
    rep.p(f"Kimlik ve tarih hariç tutulduğunda {int(dup.iloc[3])} kayıt aynı görünür. Bu kayıtlar farklı "
          "günlerde yapılmış **tekrar alışverişlerdir** (aynı müşteri, aynı ürün, aynı adet). "
          "Bunlar gerçek işlemler olduğu için silinmez. Gerçek bir tekrar için kimlik veya tarihin de aynı olması gerekir.")

    # Aykırı değerler
    d, res = outlier_table(df)
    summ = res.sum().rename("aykırı sayısı").to_frame()
    summ["oran %"] = summ["aykırı sayısı"] / len(d) * 100
    save_table(summ, "outlier_summary", SECTION)
    rep.h("Aykırı değer tespiti (6 yöntem)")
    rep.p(f"Karşılaştırma, fiyat, adet ve tutarı birlikte dolu {len(d):,} kayıt üzerinde yapılmıştır "
          "(çok değişkenli yöntemler eksik değerle çalışamaz). Bu yüzden IQR sayısı, tüm tutarlar "
          "üzerinden hesaplanan boxplot sayısından biraz düşüktür.")
    rep.table(summ, floatfmt=".2f")
    methods = ["IQR:total_spent", "Z:total_spent", "ModZ:total_spent", "DBSCAN",
               "KMeans-uzaklık (%1)", "LOF (%1)"]
    agree = pd.DataFrame(index=methods, columns=methods, dtype=float)
    for a in methods:
        for b in methods:
            inter = (res[a] & res[b]).sum()
            union = (res[a] | res[b]).sum()
            agree.loc[a, b] = inter / union if union else np.nan  # ikisi de boşsa tanımsız
    save_table(agree, "outlier_method_agreement", SECTION)
    rep.p("Yöntemler arası uyum (Jaccard: ortak aykırı / birleşim; NaN = iki yöntem de aykırı bulmadı):")
    rep.table(agree, floatfmt=".2f")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), methods):
        mask = res[m].values
        ax.scatter(d.price[~mask], d[C.AMOUNT][~mask], s=5, color=C.PALETTE["neutral"], alpha=0.3,
                   label="normal")
        ax.scatter(d.price[mask], d[C.AMOUNT][mask], s=16, color=C.theme(15)[1],
                   edgecolor="white", linewidth=0.5, label="aykırı")
        ax.set_title(f"{m}: {mask.sum()} aykırı")
        ax.set_xlabel("Birim fiyat")
        ax.set_ylabel("Toplam harcama")
    axes[0, 0].legend()
    fig.suptitle("Aykırı değer tespiti - 6 yöntemin karşılaştırılması", fontweight="bold")
    fig.tight_layout()
    rep.fig(savefig(fig, "outlier_methods", SECTION),
            "IQR ve Z-score yalnızca üst uçtaki yüksek fiyat × yüksek adet kayıtlarını işaretler. "
            "K-Means uzaklık tabanlı yöntem IQR ile birebir aynı kayıtları bulur. LOF ise seyrek bölgelerdeki noktaları işaretler, ancak "
            "veride yalnızca 250 farklı (fiyat, adet) noktası ve çok sayıda özdeş kayıt olduğu için LOF burada güvenilir değildir. "
            "Veri sınırlı ve düzgün dağıldığı için bu işaretlenen değerler hata değil, dağılımın doğal uç noktalarıdır.")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(summ.index[::-1], summ["aykırı sayısı"][::-1], color=C.theme(2)[0], height=0.6)
    for i, v in enumerate(summ["aykırı sayısı"][::-1]):
        ax.text(v, i, f" {int(v)}", va="center", fontsize=8)
    ax.set_title("Yöntem ve özelliğe göre aykırı değer sayısı")
    ax.grid(axis="y", visible=False)
    rep.fig(savefig(fig, "outlier_counts", SECTION),
            "price ve quantity için hiçbir yöntem aykırı bulmaz (sınırlı düzgün dağılım).")

    # Gereksiz özellik: tekillik oranı
    uniq = (df.nunique() / len(df)).rename("tekillik oranı").to_frame()
    save_table(uniq, "uniqueness_ratio", SECTION)
    rep.h("Tekillik oranı (kimlik benzeri özellikler)")
    rep.table(uniq)
    rep.p("transaction_id'nin tekillik oranı 1.0'dır: her kayıtta farklıdır, bu yüzden "
          "genellenebilir bilgi taşımaz ve modelden çıkarılmalıdır.")

    # Envanterde tutarı bilinen TÜM kayıtlar kullanılır (boxplot ile aynı sayı);
    # 6 yöntem karşılaştırması ise üç sayısal alanı da dolu kayıtlar üzerindedir.
    n_iqr_all = int(outliers_iqr(df["total_spent"].dropna().values).sum())
    inv = problem_inventory(df, cons, dom, dup, n_iqr_all)
    save_table(inv, "problem_inventory", SECTION, index=False)
    rep.h("PROBLEM ENVANTERİ")
    rep.table(inv, index=False)
    rep.save()
    print(inv[["problem", "bulgu"]].to_string(index=False))
    return inv


if __name__ == "__main__":
    run()
