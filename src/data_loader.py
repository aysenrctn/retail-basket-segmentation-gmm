"""
data_loader.py
==============
Ham veriyi okur, kolon isimlerini sadeleştirir ve özellik türlerini
(Attribute Types) tanımlar. Bu modül veri üzerinde HİÇBİR temizlik yapmaz;
yalnızca okuma ve tür dönüşümü (tarih, boolean) yapar.
"""
import pandas as pd

from . import config as C


def load_raw():
    """CSV'yi olduğu gibi okur, sadece kolon isimlerini kısaltır."""
    df = pd.read_csv(C.DATA_RAW)
    return df.rename(columns=C.RENAME_MAP)


def load_typed():
    """Ham veri + tür dönüşümü (eksik değerler korunur).

    * date      : string -> datetime64
    * discount  : 'True'/'False' -> pandas nullable boolean (NaN korunur)
    """
    df = load_raw()
    df[C.DATE_COL] = pd.to_datetime(df[C.DATE_COL], errors="coerce")
    df["discount"] = df["discount"].map({True: True, False: False,
                                         "True": True, "False": False}).astype("boolean")
    return df


# Veri türlerinin belirlenmesi (Attribute Types) - Duyuru 5.1
ATTRIBUTE_TYPES = pd.DataFrame([
    ("transaction_id", "Nominal (tanımlayıcı)", "Kategorik", "Her satır için tekil kimlik; bilgi taşımaz"),
    ("customer_id", "Nominal", "Kategorik", "25 farklı müşteri"),
    ("category", "Nominal", "Kategorik", "8 ürün kategorisi"),
    ("item", "Nominal (gizli sıralı bilgi)", "Kategorik", "200 ürün; kod içindeki numara fiyat kademesini verir"),
    ("price", "Sayısal - Oran ölçekli (ratio)", "Sürekli", "Birim fiyat; 5.0-41.0 arası 1.5'lik adımlar"),
    ("quantity", "Sayısal - Oran ölçekli (ratio)", "Kesikli", "1-10 arası adet"),
    ("total_spent", "Sayısal - Oran ölçekli (ratio)", "Sürekli", "Sepet tutarı = price x quantity (segmentasyonun ana değişkeni)"),
    ("payment_method", "Nominal", "Kategorik", "Cash / Credit Card / Digital Wallet"),
    ("location", "İkili (simetrik)", "Kategorik", "Online / In-store"),
    ("date", "Sayısal - Aralık ölçekli (interval)", "Zaman", "2022-01-01 .. 2025-01-18"),
    ("discount", "İkili (asimetrik)", "Kategorik", "True/False; %33 eksik"),
], columns=["özellik", "tür", "veri tipi", "açıklama"]).set_index("özellik")
