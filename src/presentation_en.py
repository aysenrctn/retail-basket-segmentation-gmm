"""
MODÜL 11b - İngilizce sunum (PPTX)
==================================
Türkçe sunumun (modül 11) birebir İngilizce kopyasını üretir. Türkçe sunuma,
Türkçe grafiklere ve tablolara dokunulmaz.

Nasıl çalışır?
  1. figures : Tüm analiz modülleri ayrı bir süreçte yeniden çalıştırılır. Grafikler
               kaydedilmeden hemen önce içlerindeki her yazı (başlık, eksen, tik
               etiketi, lejant, not) sözlükten İngilizceye çevrilir ve
               outputs/figures_en/ altına yazılır. Tablolar / raporlar / işlenmiş veri
               geçici bir klasöre yazılır, yani orijinal çıktılar değişmez.
  2. deck    : Türkçe sunumu üreten modül 11 aynen çalıştırılır; slayta yazı yazan
               yardımcılar (metin, tablo, native grafik, kod kutusu) sözlükten çeviri
               yapacak şekilde sarılır. Sayılar orijinal tablolardan okunduğu için
               Türkçe sunumla aynıdır; yalnızca binlik ayırıcı İngilizce yazılır (9,576).
               Yerleşim, renkler ve slayt sırası değişmez.

Sözlükler : src/i18n/en_deck.json (slayt metinleri), src/i18n/en_figures.json (grafik yazıları)
Eksikler  : sözlükte karşılığı olmayan Türkçe metinler src/i18n/missing_*.json'a yazılır.

Kullanım:  python main.py --stage presentation_en      (~5 dk)
Çıktı   :  outputs/sunum/Retail_Basket_Segmentation_GMM_EN.pptx
"""
import json
import re
import subprocess
import sys
import shutil
from pathlib import Path

from . import config as C

I18N = Path(__file__).resolve().parent / "i18n"
FIG_EN = C.OUT / "figures_en"
OUT_FILE_EN = C.OUT / "sunum" / "Retail_Basket_Segmentation_GMM_EN.pptx"
LETTERS = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]")
PERCENT = re.compile(r"%(\d+(?:\.\d+)?)")
SECONDS = re.compile(r"[\d.]+s")  # grafikteki süre etiketleri (ör. 2.658s): çeviri gerekmez
TXN_ID = re.compile(r"TXN_\d+")   # ham verideki işlem kimlikleri (ör. TXN_6867343): çeviri gerekmez


class Translator:
    """Sözlük tabanlı çevirmen. Karşılığı olmayan metni değiştirmeden döndürür ve kaydeder."""

    def __init__(self, kind):
        self.kind = kind
        path = I18N / f"en_{kind}.json"
        self.d = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.known = set(self.d.values())
        self.missing = set()

    def __call__(self, s):
        if not isinstance(s, str):
            return s
        if s in self.d:
            return self.d[s]
        if not LETTERS.search(s) or SECONDS.fullmatch(s) or TXN_ID.fullmatch(s):
            return PERCENT.sub(r"\1%", s)  # yalnız sayı: Türkçe %72 -> İngilizce 72%
        if s not in self.known:
            self.missing.add(s)
        return s

    def mark(self, s):
        """Çeviri sonucunu 'bilinen' olarak işaretle (ör. büyük harfe çevrilmiş başlık)."""
        self.known.add(s)
        return s

    def dump(self, name=None):
        path = I18N / f"missing_{name or self.kind}.json"
        if self.missing:
            path.write_text(json.dumps(sorted(self.missing), ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  UYARI: {len(self.missing)} çevrilmemiş metin -> {path.relative_to(C.ROOT)}")
        elif path.exists():
            path.unlink()


# --------------------------------------------------------------------------
# Grafikler: matplotlib kaydetmeden önce yazıları çevir
# --------------------------------------------------------------------------
def patch_matplotlib(T):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.text import Text

    original = Figure.savefig

    def translate_figure(fig):
        fig.canvas.draw()  # tik etiketleri ancak çizimden sonra oluşur
        for ax in fig.axes:
            axes_ = [ax.xaxis, ax.yaxis] + ([ax.zaxis] if hasattr(ax, "zaxis") else [])
            for axis in axes_:
                labels = [t.get_text() for t in axis.get_majorticklabels()]
                new = [T(s) for s in labels]
                if new != labels:
                    axis.set_ticks(axis.get_majorticklocs(), labels=new)
        for t in fig.findobj(Text):
            s = t.get_text()
            n = T(s)
            if n != s:
                t.set_text(n)

    def savefig(self, *a, **k):
        translate_figure(self)
        return original(self, *a, **k)

    Figure.savefig = savefig


def build_figures():
    """Analiz modüllerini İngilizce grafiklerle yeniden çalıştırır (orijinal çıktılar değişmez)."""
    tmp = C.OUT / "_tmp_en"  # proje içinde olmalı (raporlar yolları köke göre yazar); sonunda silinir
    C.FIG_DIR = FIG_EN
    C.TAB_DIR, C.REP_DIR, C.DATA_PROCESSED = tmp / "tables", tmp / "reports", tmp / "processed"
    C.ensure_dirs()
    T = Translator("figures")
    patch_matplotlib(T)
    from . import (advanced_visualization, cleaning, data_quality, experiments, reduction,
                   report, similarity, statistics_analysis, transformation, visualization)
    for mod in (statistics_analysis, visualization, advanced_visualization, similarity, data_quality,
                cleaning, transformation, reduction, experiments, report):
        mod.run()
    shutil.rmtree(tmp, ignore_errors=True)
    T.dump()


# --------------------------------------------------------------------------
# Sunum: modül 11'i çeviri sarmalayıcılarıyla çalıştır
# --------------------------------------------------------------------------
def en_number(n, d=0):
    """İngilizce sayı biçimi: binlik ayırıcı virgül (9,576), ondalık nokta (0.403)."""
    return f"{int(round(n)):,}" if d == 0 else f"{n:.{d}f}"


def build_deck():
    from . import presentation as P
    T = Translator("deck")
    FT = Translator("figures")
    patch_matplotlib(FT)  # sunuma özel grafikler (modül 11 kendisi çiziyor)

    P.FIG, P.OUT_FILE = FIG_EN, OUT_FILE_EN
    P.FOOTER = T(P.FOOTER)
    P.tr = en_number
    P.up = lambda s: T.mark(T(s).upper())

    def wrap(fn, pre):
        def inner(*a, **k):
            a, k = pre(list(a), dict(k))
            return fn(*a, **k)
        return inner

    runs = P._runs
    P._runs = lambda p, s, *a, **k: runs(p, T(s), *a, **k)
    axis_title = P._style_axis_title
    P._style_axis_title = lambda axis, s, *a, **k: axis_title(axis, T(s), *a, **k)

    def chart_args(a, k):  # chart_bar(slide, x, y, w, h, cats, series|values, ...)
        a[5] = [T(c) for c in a[5]]
        if isinstance(a[6], list) and a[6] and isinstance(a[6][0], tuple):
            a[6] = [(T(n), v) for n, v in a[6]]
        for key in ("cat_title", "val_title", "name"):
            if key in k:
                k[key] = T(k[key])
        if len(a) > 7 and isinstance(a[7], str):  # chart_line: name konumsal
            a[7] = T(a[7])
        return a, k

    P.chart_bar = wrap(P.chart_bar, chart_args)
    P.chart_line = wrap(P.chart_line, chart_args)

    def code_args(a, k):  # code(slide, x, y, w, h, lines, title=None)
        a[5] = [T(ln) for ln in a[5]]
        return a, k

    P.code = wrap(P.code, code_args)

    path, n = P.build()
    T.dump()
    FT.dump("figures_deck")
    return path, n


def run():
    """İki aşamayı ayrı süreçlerde çalıştırır (dizin ayarları birbirine karışmasın)."""
    root = str(C.ROOT)
    for phase in ("figures", "deck"):
        print(f"  [EN] {phase} ...")
        subprocess.run([sys.executable, "-m", "src.presentation_en", phase], cwd=root, check=True)
    print(f"  İngilizce sunum: {OUT_FILE_EN}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase == "figures":
        build_figures()
    elif phase == "deck":
        p, n = build_deck()
        print(f"  Sunum: {p}  ({n} slayt)")
    else:
        run()
