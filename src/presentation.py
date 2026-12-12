"""
MODÜL 11 - Proje sunumu (PPTX)
==============================
Duyuru Madde 11'deki 17 bölümü kapsayan sunumu üretir.

* Sayılar elle yazılmaz: outputs/tables altındaki CSV'lerden okunur. Analiz yeniden
  çalıştırılırsa sunum da güncel sayılarla yeniden üretilir.
* Basit karşılaştırma grafikleri PowerPoint'in kendi (native) grafikleridir: eksen
  başlıkları ve veri etiketleri PowerPoint içinde düzenlenebilir.
* Karmaşık grafikler (ısı haritası, saçılım, silhouette vb.) önceki modüllerin PNG
  çıktılarıdır; her birinin yanında "nasıl okunur" kartı (X ekseni / Y ekseni / sonuç) vardır.
* Sunuma özel birkaç grafik (fiyat onarımı vs medyan, normalizasyon) burada büyük yazı
  tipiyle yeniden çizilir: outputs/figures/11_presentation/

Kullanım:  python main.py --stage presentation
Çıktı   :  outputs/sunum/Perakende_Sepet_Segmentasyonu_GMM.pptx
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import (XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE,
                             XL_TICK_LABEL_POSITION, XL_TICK_MARK)
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from . import config as C
from .data_quality import outliers_iqr
from .utils import set_style

SECTION = "11_presentation"
OUT_DIR = C.OUT / "sunum"
OUT_FILE = OUT_DIR / "Perakende_Sepet_Segmentasyonu_GMM.pptx"
FIG = C.FIG_DIR
TAB = C.TAB_DIR

# --------------------------------------------------------------------------
# Tasarım sistemi
# --------------------------------------------------------------------------
SW, SH = 13.333, 7.5
NAVY, INK, MUTED = "13233F", "1F2933", "5B6675"
SOFT, LINE, WHITE = "F2F5F9", "D5DBE3", "FFFFFF"
ORANGE, BLUE = "F47230", "257DE0"          # öncesi (Deney I) / sonrası (Deney II): tüm projede aynı
TEAL, GOLD, GRAY = "00B894", "F2A600", "8C8C8C"
GOOD, BAD = "00875A", "C93C3C"
SEG_COLORS = {0: BLUE, 1: ORANGE, 2: TEAL, 3: GOLD}   # PNG segment grafikleriyle aynı renkler
# Grafik renk çiftleri (ana, vurgu): config.THEMES ile aynı, her grafik farklı bir çift kullanır
TH = [(m[1:].upper(), a[1:].upper()) for m, a in C.THEMES]
HEAD, BODY, MONO = "Cambria", "Calibri", "Consolas"
FOOTER = "Veri Madenciliği · Perakende Sepet Segmentasyonu (GMM)"


def In(v):
    return Inches(v)


def rgb(h):
    return RGBColor.from_string(h)


def up(s):
    """Türkçe büyük harf: i → İ, ı → I (str.upper() 'i'yi 'I' yapar)."""
    return s.replace("i", "İ").replace("ı", "I").upper()


def tr(n, d=0):
    """Türkçe sayı biçimi: binlik ayırıcı nokta (12.575); ondalık nokta korunur (0.403)."""
    if d == 0:
        return f"{int(round(n)):,}".replace(",", ".")
    return f"{n:.{d}f}"


# --------------------------------------------------------------------------
# Yardımcılar: metin, şekil, resim, tablo, grafik, kod
# --------------------------------------------------------------------------
def _runs(p, s, size, color, bold, font, accent, italic=False):
    """'**kalın**' işaretli metni run'lara böler."""
    for i, part in enumerate(s.split("**")):
        if not part:
            continue
        r = p.add_run()
        r.text = part
        f = r.font
        f.size, f.name, f.italic = Pt(size), font, italic
        f.bold = bold or i % 2 == 1
        f.color.rgb = rgb(accent if (i % 2 == 1 and accent) else color)


def _bullet(p, color, indent=0.22):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(In(indent))))
    pPr.set("indent", str(-int(In(indent))))
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def text(slide, x, y, w, h, paras, size=16, color=INK, font=BODY, bold=False, align="l",
         anchor="t", accent=None, after=6, bullet=False, italic=False, name=None, line=None):
    shp = slide.shapes.add_textbox(In(x), In(y), In(w), In(h))
    if name:
        shp.name = name
    tf = shp.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    paras = [paras] if isinstance(paras, str) else paras
    for i, s in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        p.space_after = Pt(after)
        if line:
            p.line_spacing = line
        _runs(p, s, size, color, bold, font, accent, italic)
        if bullet:
            _bullet(p, accent or BLUE)
    return shp


def box(slide, x, y, w, h, fill=SOFT, line=None, rounded=True, radius=0.05, shape=None, name=None):
    kind = shape or (MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE)
    shp = slide.shapes.add_shape(kind, In(x), In(y), In(w), In(h))
    if name:
        shp.name = name
    shp.shadow.inherit = False
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    shp.text_frame.text = ""
    return shp


def label_in(shp, s, size=14, color=WHITE, bold=True, align="c", font=BODY, accent=None, margin=0.08, wrap=True):
    tf = shp.text_frame
    tf.word_wrap = wrap
    tf.margin_left = tf.margin_right = In(margin)
    tf.margin_top = tf.margin_bottom = In(0.03)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = [s] if isinstance(s, str) else s
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER}[align]
        _runs(p, ln, size if i == 0 else size - 2, color, bold if i == 0 else False, font, accent)
    return shp


def circle(slide, x, y, d, s, fill=BLUE, color=WHITE, size=14):
    shp = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = shp.text_frame
    return label_in(shp, s, size=size, color=color, margin=0, wrap=False)


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=1.75, head=True):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, In(x1), In(y1), In(x2), In(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    if not head:
        return c
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def pic(slide, path, x, y, w, h, valign="m", halign="c", crop=None):
    """Resmi oranını bozmadan kutuya sığdırır. crop=(sol, üst, sağ, alt) piksel oranı 0-1."""
    path = str(path)
    if crop:
        im = Image.open(path)
        W, H = im.size
        l, t, r, b = crop
        out = FIG / SECTION / (f"crop_{abs(hash((path, crop))) % 10**8}.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        im.crop((int(l * W), int(t * H), int(r * W), int(b * H))).save(out)
        path = str(out)
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    px = x + (w - pw) / 2 if halign == "c" else x
    py = y + (h - ph) / 2 if valign == "m" else y
    slide.shapes.add_picture(path, In(px), In(py), In(pw), In(ph))
    return px, py, pw, ph


def guide(slide, x, y, w, h, items, size=12, fit=True):
    """Grafik okuma kartı: [(etiket, açıklama), ...]. fit=True: yükseklik içeriğe göre küçülür."""
    paras = [f"**{lab}:** {s}" for lab, s in items]
    if fit:
        cpl = max(10, (w - 0.3) / (0.5 * size / 72))          # satır başına yaklaşık karakter
        lines = sum(int(np.ceil(len(p.replace("**", "")) / cpl)) for p in paras)
        h = min(h, 0.26 + lines * size * 1.22 / 72 + (len(paras) - 1) * 4 / 72)
    box(slide, x, y, w, h, fill=SOFT, name="okuma_karti")
    t = text(slide, x + 0.15, y + 0.1, w - 0.3, h - 0.2, paras, size=size, color=INK, after=4,
             anchor="m")
    # etiketleri renklendir
    for p, (lab, _) in zip(t.text_frame.paragraphs, items):
        p.runs[0].font.color.rgb = rgb(NAVY if lab.startswith("Sonuç") else BLUE)
    return t


def verdict(slide, x, y, w, h, s, size=13, label="SONUÇ"):
    """Grafiğin yorumunu gösteren renkli bant: solda etiket, sağda tek cümlelik sonuç."""
    box(slide, x, y, w, h, fill="E3F4EC", name="sonuc_bandi")
    box(slide, x, y, 0.09, h, fill=GOOD, rounded=False)
    pill = box(slide, x + 0.22, y + (h - 0.34) / 2, 1.05, 0.34, fill=GOOD, radius=0.5)
    label_in(pill, label, size=11, margin=0.02)
    text(slide, x + 1.42, y + 0.05, w - 1.55, h - 0.1, s, size=size, color=INK, accent=GOOD, anchor="m", line=0.95)


def stat(slide, x, y, w, h, value, label, color=BLUE, fill=SOFT, vsize=30, lsize=12, lcolor=MUTED):
    box(slide, x, y, w, h, fill=fill)
    text(slide, x + 0.12, y + 0.08, w - 0.24, h * 0.58, value, size=vsize, color=color, bold=True,
         font=BODY, align="c", anchor="b")
    text(slide, x + 0.12, y + h * 0.62, w - 0.24, h * 0.36, label, size=lsize, color=lcolor, align="c",
         anchor="t", line=0.95)


def table(slide, x, y, w, rows, col_w, row_h=0.34, size=12, header_fill=NAVY, align=None,
          fills=None, colors=None, bold_cols=(), zebra=True, header_size=None):
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, In(x), In(y), In(w), In(row_h * nr))
    tbl = shp.table
    tbl.first_row = True
    tbl.horz_banding = False
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = In(w * cw / tot)
    for i in range(nr):
        tbl.rows[i].height = In(row_h)
        for j in range(nc):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = In(0.07)
            cell.margin_top = cell.margin_bottom = In(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            fill = header_fill if i == 0 else (SOFT if zebra and i % 2 == 0 else WHITE)
            if fills and (i, j) in fills:
                fill = fills[(i, j)]
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(fill)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            a = (align[j] if align else "l") if i > 0 else (align[j] if align else "l")
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[a]
            col = WHITE if i == 0 else INK
            if colors and (i, j) in colors:
                col = colors[(i, j)]
            _runs(p, str(rows[i][j]), (header_size or size) if i == 0 else size, col,
                  i == 0 or j in bold_cols, BODY, None)
    return shp


KEYWORDS = r"\b(def|class|return|import|from|for|in|if|else|not|and|self|None|True|False)\b"


def code(slide, x, y, w, h, lines, title=None, size=12):
    box(slide, x, y, w, h, fill="1E2433", radius=0.03, name="kod")
    top = y + 0.12
    if title:
        text(slide, x + 0.2, top, w - 0.4, 0.28, title, size=11, color="9AA5B1", font=MONO)
        top += 0.34
    shp = slide.shapes.add_textbox(In(x + 0.2), In(top), In(w - 0.4), In(h - (top - y) - 0.1))
    tf = shp.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(0)
        p.line_spacing = 1.0
        code_part, comment = ln, ""
        if "#" in ln:
            k = ln.index("#")
            code_part, comment = ln[:k], ln[k:]
        for tok in re.split(KEYWORDS, code_part):
            if not tok:
                continue
            r = p.add_run()
            r.text = tok
            r.font.name, r.font.size = MONO, Pt(size)
            r.font.color.rgb = rgb("FF9E64" if re.fullmatch(KEYWORDS, tok) else "E6EDF3")
        if comment:
            r = p.add_run()
            r.text = comment
            r.font.name, r.font.size, r.font.italic = MONO, Pt(size), True
            r.font.color.rgb = rgb("8FA1B3")
    return shp


def _style_axis_title(axis, s, size=12):
    axis.has_title = True
    tf = axis.axis_title.text_frame
    tf.text = s
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.size, r.font.bold, r.font.name = Pt(size), True, BODY
            r.font.color.rgb = rgb(MUTED)


def chart_bar(slide, x, y, w, h, cats, series, horizontal=False, colors=None, point_colors=None,
              cat_title=None, val_title=None, fmt="0.000", tick_fmt=None, vmin=None, vmax=None,
              legend=False, labels=True, gap=60, overlap=None, stacked=False, size=12, label_size=11):
    cats = list(cats)
    series = [(n, list(v)) for n, v in series]
    if horizontal:  # PowerPoint yatay çubukları alttan üste çizer: sırayı korumak için ters çevir
        cats = cats[::-1]
        series = [(n, v[::-1]) for n, v in series]
        point_colors = point_colors[::-1] if point_colors else None
    cd = CategoryChartData()
    cd.categories = cats
    for n, v in series:
        cd.add_series(n, v)
    if stacked:
        kind = XL_CHART_TYPE.BAR_STACKED if horizontal else XL_CHART_TYPE.COLUMN_STACKED
    else:
        kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = slide.shapes.add_chart(kind, In(x), In(y), In(w), In(h), cd).chart
    ch.has_title = False
    ch.font.size, ch.font.name = Pt(size), BODY
    ch.font.color.rgb = rgb(INK)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
    plot = ch.plots[0]
    plot.gap_width = gap
    if overlap is not None:
        plot.overlap = overlap
    colors = colors or [BLUE, ORANGE, TEAL, GOLD]
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(colors[i % len(colors)])
        s.invert_if_negative = False
    if point_colors:
        for j, c in enumerate(point_colors):
            pt = plot.series[0].points[j]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(c)
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = fmt, False
        dl.font.size = Pt(label_size)
        dl.font.color.rgb = rgb(INK)
        dl.position = XL_LABEL_POSITION.CENTER if stacked else XL_LABEL_POSITION.OUTSIDE_END
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(LINE)
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.major_tick_mark = XL_TICK_MARK.NONE
    va.tick_labels.font.size = Pt(size - 1)
    va.tick_labels.font.color.rgb = rgb(MUTED)
    va.tick_labels.number_format = tick_fmt or fmt
    va.tick_labels.number_format_is_linked = False
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    ca = ch.category_axis
    ca.format.line.color.rgb = rgb(LINE)
    ca.major_tick_mark = XL_TICK_MARK.NONE
    ca.tick_labels.font.size = Pt(size)
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if cat_title:
        _style_axis_title(ca, cat_title)
    if val_title:
        _style_axis_title(va, val_title)
    return ch


def chart_line(slide, x, y, w, h, cats, values, name, color=BLUE, cat_title=None, val_title=None,
               fmt="0", highlight=None, size=12, vmin=None, vmax=None, labels=False, hcolor=ORANGE):
    cd = CategoryChartData()
    cats = list(cats)
    cd.categories = cats
    cd.add_series(name, list(values))
    ch = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, In(x), In(y), In(w), In(h), cd).chart
    ch.has_title = False
    ch.font.size, ch.font.name = Pt(size), BODY
    ch.has_legend = False
    s = ch.plots[0].series[0]
    s.smooth = False
    s.format.line.color.rgb = rgb(color)
    s.format.line.width = Pt(2.25)
    s.marker.style = XL_MARKER_STYLE.CIRCLE
    s.marker.size = 7
    s.marker.format.fill.solid()
    s.marker.format.fill.fore_color.rgb = rgb(color)
    s.marker.format.line.color.rgb = rgb(WHITE)
    if highlight is not None:
        pt = s.points[highlight]
        pt.marker.size = 13
        pt.marker.style = XL_MARKER_STYLE.CIRCLE
        pt.marker.format.fill.solid()
        pt.marker.format.fill.fore_color.rgb = rgb(hcolor)
        dl = pt.data_label
        dl.position = XL_LABEL_POSITION.ABOVE
        dl.text_frame.text = f"K = {cats[highlight]}"
        for r in dl.text_frame.paragraphs[0].runs:
            r.font.size, r.font.bold = Pt(12), True
            r.font.color.rgb = rgb(INK)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(LINE)
    va.format.line.fill.background()
    va.major_tick_mark = XL_TICK_MARK.NONE
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = fmt, False
    va.tick_labels.font.size = Pt(size - 1)
    va.tick_labels.font.color.rgb = rgb(MUTED)
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    ca = ch.category_axis
    ca.format.line.color.rgb = rgb(LINE)
    ca.major_tick_mark = XL_TICK_MARK.NONE
    if cat_title:
        _style_axis_title(ca, cat_title)
    if val_title:
        _style_axis_title(va, val_title)
    return ch


# --------------------------------------------------------------------------
# Slayt çerçevesi
# --------------------------------------------------------------------------
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = In(SW), In(SH)
        self.n = 0

    def slide(self, kicker=None, title=None, tag=None, dark=False, notes=None):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.n += 1
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        if dark:
            s.background.fill.solid()
            s.background.fill.fore_color.rgb = rgb(NAVY)
            return s
        if kicker:
            text(s, 0.6, 0.32, 9.5, 0.3, up(kicker), size=12, color=BLUE, bold=True, name="kicker")
        if title:
            text(s, 0.6, 0.6, 10.25, 0.8, title, size=26, color=INK, bold=True, font=HEAD, name="baslik",
                 anchor="t", line=0.95)
        if tag:
            pill = box(s, 11.0, 0.3, 1.73, 0.34, fill=SOFT, radius=0.5, name="duyuru_etiketi")
            label_in(pill, tag, size=10, color=MUTED, bold=True)
        text(s, 0.6, 7.05, 9, 0.3, FOOTER, size=10, color=MUTED, name="altbilgi")
        text(s, 11.9, 7.05, 0.83, 0.3, str(self.n), size=10, color=MUTED, align="r", name="sayfa_no")
        return s

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.prs.save(path)
        except PermissionError:  # dosya PowerPoint'te açıksa kilitlidir: yan dosyaya kaydet
            path = path.with_name(path.stem + "_guncel.pptx")
            self.prs.save(path)
            print(f"  UYARI: sunum PowerPoint'te açık olduğu için {path.name} olarak kaydedildi.")
        return path


# --------------------------------------------------------------------------
# Veriler (tablolardan)
# --------------------------------------------------------------------------
def T(section, name, **kw):
    return pd.read_csv(TAB / section / f"{name}.csv", encoding="utf-8-sig", **kw)


def load_numbers():
    from .data_loader import load_typed
    raw = load_typed()
    n = {}
    n["rows"], n["cols"] = raw.shape
    n["miss_col"] = raw.isna().sum()
    n["miss_total"] = int(raw.isna().sum().sum())
    n["rows_any_missing"] = int(raw.isna().any(axis=1).sum())
    n["n_cat"] = raw.category.nunique()
    n["n_item"] = raw.item.nunique()
    n["n_cust"] = raw.customer_id.nunique()
    n["date_min"], n["date_max"] = raw.date.min(), raw.date.max()
    n["iqr_total"] = int(outliers_iqr(raw.total_spent.dropna().values).sum())
    n["n_total_known"] = int(raw.total_spent.notna().sum())
    n["complete_numeric"] = int(raw[["price", "quantity", "total_spent"]].notna().all(axis=1).sum())
    n["raw"] = raw
    return n


# --------------------------------------------------------------------------
# Sunuma özel grafikler (büyük yazı, açık eksen başlıkları)
# --------------------------------------------------------------------------
def make_figures():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    from .modeling import load_model_data
    set_style()
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
    out = FIG / SECTION
    out.mkdir(parents=True, exist_ok=True)
    d = load_model_data()
    miss = d.price.isna()
    repaired = d.price.fillna(d[C.AMOUNT] / d.quantity)
    med = d.price.median()
    edges = np.arange(4.25, 42.5, 1.5)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, filled, title, col in [
        (axes[0], repaired[miss], "Hesapla onarım: fiyat = tutar ÷ adet", "#" + TH[0][0]),
        (axes[1], pd.Series(med, index=d.index[miss]), f"Medyan ile doldurma (609 değerin hepsi {med:.1f})", "#" + TH[0][1]),
    ]:
        ax.hist([d.price[~miss], filled], bins=edges, stacked=True, color=["#c3cad3", col],
                label=["Orijinal (dolu) fiyatlar", f"Doldurulan {int(miss.sum())} fiyat"],
                edgecolor="white", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Birim fiyat")
        ax.legend(loc="upper left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Kayıt sayısı (işlem)")
    fig.tight_layout()
    fig.savefig(out / "price_repair_vs_median.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Normalizasyon: aynı dağılım, farklı eksen
    t = d[C.AMOUNT].values
    variants = [("Orijinal sepet tutarı", t, "Tutar (orijinal birim)", "#" + TH[3][1]),
                ("Min-Max", (t - t.min()) / (t.max() - t.min()), "Ölçekli tutar  [0, 1]", "#" + TH[3][0]),
                ("Z-Score", (t - t.mean()) / t.std(), "Z-skor  (ortalama 0, std 1)", "#" + TH[3][0]),
                ("Decimal scaling", t / 10 ** np.ceil(np.log10(np.abs(t).max())), "Tutar / 10³", "#" + TH[3][0])]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    for ax, (ttl, v, xl, col) in zip(axes.ravel(), variants):
        ax.hist(v, bins=30, color=col, edgecolor="white", linewidth=0.6)
        ax.set_title(f"{ttl}   [{v.min():.2f}, {v.max():.2f}]")
        ax.set_xlabel(xl)
        ax.set_ylabel("Kayıt sayısı")
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "normalization_total.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # PCA açıklanan varyans (Deney II'nin 3 özelliği, z-skor)
    X = np.column_stack([repaired, d.quantity, d[C.AMOUNT]])
    pca = PCA().fit(StandardScaler().fit_transform(X))
    return {"pca_var": pca.explained_variance_ratio_}


def placement_rates():
    """Kümelemede 'accuracy' karşılığı: doğru segmente yerleşen sepet oranı.

    Gerçek etiket olmadığı için klasik doğruluk (accuracy) hesaplanamaz. Silhouette
    s(i) > 0 ise sepet kendi segmentine, en yakın diğer segmentten daha yakındır:
    yani 'doğru yere' atanmıştır. Oran = (s(i) > 0 olan test sepeti) / (tüm test sepeti).
    Kümülatif ablasyonun her adımı için aynı test seti ve referans uzayda hesaplanır."""
    from sklearn.metrics import silhouette_samples

    from .experiments import ablation_pipelines
    from .modeling import ReferenceSpace, get_split
    path = TAB / "09_experiments" / "placement_rate.csv"
    train, test = get_split()
    R = ReferenceSpace().fit(train).transform(test)
    rows = []
    for name, builder in ablation_pipelines():
        labels = builder().fit(train).predict(test)
        s = silhouette_samples(R, labels)
        rows.append({"adım": name, "doğru yerleşen sepet %": (s > 0).mean() * 100,
                     "ortalama silhouette": s.mean()})
    t = pd.DataFrame(rows)
    t.to_csv(path, index=False, encoding="utf-8-sig")
    return t


def top_pairs(df, largest=True, k=1):
    """Simetrik matrisin köşegen dışı en büyük / en küçük k çifti: [(değer, satır, sütun)]."""
    m = df.values.astype(float)
    out = [(m[i, j], df.index[i], df.columns[j]) for i in range(len(m)) for j in range(i + 1, len(m))]
    return sorted(out, reverse=largest)[:k]


# --------------------------------------------------------------------------
# Sunum
# --------------------------------------------------------------------------
def build():
    N = load_numbers()
    F = make_figures()
    raw = N["raw"]
    audit = T("06_cleaning", "audit_log")
    exp = T("09_experiments", "exp1_vs_exp2", index_col=0)
    seg = T("09_experiments", "segment_profile_exp2")
    abl = T("09_experiments", "ablation_cumulative")
    ksel = T("09_experiments", "k_selection")
    imp = T("09_experiments", "compare_imputers")
    scl = T("09_experiments", "compare_scalers")
    tb_ = T("09_experiments", "compare_transform_binning")
    fs = T("09_experiments", "compare_feature_selection")
    red = T("09_experiments", "reduction_training")
    boot = T("09_experiments", "bootstrap_stability", index_col=0)
    cov = T("09_experiments", "covariance_types")
    dq = T("10_summary", "data_quality_before_after", index_col=0)
    desc = T("01_statistics", "descriptive_stats", index_col=0)
    kw = T("01_statistics", "kruskal_wallis_target", index_col=0)
    mcar = T("01_statistics", "missingness_mcar_tests")
    outl = T("05_data_quality", "outlier_summary", index_col=0)
    cons = T("05_data_quality", "consistency_checks", index_col=0)
    split = pd.read_csv(C.DATA_PROCESSED / "train_test_split_ids.csv").split.value_counts()
    n_train, n_test = int(split["train"]), int(split["test"])
    n_valid = int(np.ceil(n_train * C.VALID_SIZE))
    n_model = n_train + n_test
    n_figs = sum(1 for p in FIG.rglob("*.png") if SECTION not in str(p))
    n_tabs = sum(1 for p in TAB.rglob("*.csv"))
    e1, e2 = exp.iloc[:, 0], exp.iloc[:, 1]
    sil1, sil2 = e1["Silhouette (referans)"], e2["Silhouette (referans)"]
    seg = seg.sort_values("ort. sepet tutarı")
    top = seg.iloc[-1]
    n_inconsistent = int(cons.iloc[-1, 0])
    n_out_box = int((raw[C.AMOUNT] == raw[C.AMOUNT].max()).sum())
    a = audit.set_index("adım")["eksik hücre"].values  # 7229, ..., 0
    miss_after_price, miss_after_item, miss_after_drop = int(a[4]), int(a[5]), int(a[6])
    n_dropped = int(audit["kayıt"].iloc[0] - audit["kayıt"].iloc[-1])
    acc = placement_rates()
    acc1, acc2 = acc["doğru yerleşen sepet %"].iloc[0], acc["doğru yerleşen sepet %"].iloc[4]
    # benzerlik / ilişki sonuçları (grafik yorumları için)
    pear = T("01_statistics", "correlation_pearson", index_col=0)
    cv = T("01_statistics", "cramers_v_matrix", index_col=0)
    cv_max = top_pairs(cv)[0]
    d_eu = T("04_similarity", "dist_euclidean", index_col=0)
    eu_near, eu_far = top_pairs(d_eu, largest=False)[0], top_pairs(d_eu)[0]
    near_same = all(top_pairs(T("04_similarity", f, index_col=0), largest=False)[0][1:] == eu_near[1:]
                    for f in ["dist_cityblock", "dist_minkowski", "dist_chebyshev"])
    rank = T("04_similarity", "metric_rank_correlation", index_col=0)
    knn = T("04_similarity", "metric_knn_overlap", index_col=0)
    rk_max, rk_min = top_pairs(rank)[0], top_pairs(rank, largest=False)[0]
    cosc = T("04_similarity", "cosine_customers_centered", index_col=0)
    cosr = T("04_similarity", "cosine_customers_raw", index_col=0)
    cus_max, cus_min = top_pairs(cosc)[0], top_pairs(cosc, largest=False)[0]
    jac = top_pairs(T("04_similarity", "binary_jaccard_sim", index_col=0))[0]

    D = Deck()

    # ---------------------------------------------------------------- 1. Başlık
    s = D.slide(dark=True)
    text(s, 0.7, 0.75, 7.5, 0.35, "VERİ MADENCİLİĞİ PROJESİ · 2026–2027 GÜZ", size=13, color="F7A072", bold=True)
    text(s, 0.7, 1.35, 7.4, 1.6, "Perakende Sepet Segmentasyonu", size=44, color=WHITE, bold=True, font=HEAD, line=0.9)
    text(s, 0.7, 2.95, 7.0, 0.95, "Gaussian Mixture Model ile veri ön işlemenin kümeleme başarısına etkisi",
         size=20, color="C9D6E8", line=1.0)
    text(s, 0.7, 4.55, 7.2, 1.6, ["**Öğrenci:** Ayşe Nur Çetin · 2211504066",
                                  "**Ders sorumlusu:** Dr. Öğr. Üyesi Bahar Milani",
                                  "Bandırma Onyedi Eylül Üniversitesi · Bilgisayar Mühendisliği (İngilizce)"],
         size=16, color=WHITE, after=8)
    box(s, 8.35, 0.75, 4.35, 3.55, fill=WHITE, radius=0.04)
    pic(s, FIG / "09_experiments" / "segments_price_quantity.png", 8.45, 0.85, 4.15, 3.35,
        crop=(0.49, 0.07, 1.0, 1.0))
    text(s, 8.35, 4.45, 4.35, 0.3, "Deney II'nin bulduğu 4 sepet segmenti", size=12, color="C9D6E8", align="c")
    stat(s, 8.35, 5.0, 2.05, 1.35, tr(sil1, 3), "Silhouette\nDeney I (ham)", color=ORANGE, fill="1D3254",
         lcolor="C9D6E8")
    stat(s, 10.65, 5.0, 2.05, 1.35, tr(sil2, 3), "Silhouette\nDeney II (işlenmiş)", color="5AA2F0", fill="1D3254",
         lcolor="C9D6E8")
    arrow(s, 10.43, 5.62, 10.62, 5.62, color="C9D6E8", width=2)

    # ---------------------------------------------------------------- 2. Problem ve amaç
    s = D.slide("Problemin tanımı ve amaç", "Hangi sepet türleri var, ciroyu hangisi taşıyor?", "Duyuru 11.2")
    items = [("Problem türü: Kümeleme", f"{tr(N['rows'])} perakende işlem etiket olmadan, sepet davranışına göre gruplanır."),
             ("Algoritma: Gaussian Mixture Model", "Her sepet, 4 Gauss bileşeninden birine olasılıkla atanır (yumuşak kümeleme)."),
             ("Amaç: ön işlemenin etkisini ölçmek", "Aynı GMM, aynı parametreler, aynı test seti: önce ham veri, sonra işlenmiş veri.")]
    for i, (h, d_) in enumerate(items):
        yy = 1.75 + i * 1.6
        circle(s, 0.6, yy, 0.6, str(i + 1), fill=BLUE, size=18)
        text(s, 1.4, yy - 0.02, 4.7, 0.4, h, size=18, bold=True)
        text(s, 1.4, yy + 0.42, 4.7, 0.9, d_, size=15, color=MUTED)
    # akış şeması
    b = box(s, 6.75, 1.75, 2.2, 1.0, fill=NAVY)
    label_in(b, ["Ham veri", f"{tr(N['rows'])} × {N['cols']}"], size=16)
    for k, (yy, col, l1, l2, res) in enumerate([
            (1.55, ORANGE, "Minimum düzenleme", "kod, −1 doldurma", "Deney I"),
            (3.05, BLUE, "Ön işleme hattı", "12 adım", "Deney II")]):
        b = box(s, 9.55, yy, 1.75, 0.95, fill=col)
        label_in(b, [l1, l2], size=14)
        b = box(s, 11.6, yy, 1.15, 0.95, fill=WHITE, line=col)
        label_in(b, ["GMM", res], size=14, color=INK)
        arrow(s, 11.32, yy + 0.47, 11.58, yy + 0.47)
    arrow(s, 8.97, 2.1, 9.53, 2.0)
    arrow(s, 8.97, 2.4, 9.53, 3.5)
    b = box(s, 6.75, 4.6, 6.0, 1.1, fill=SOFT)
    label_in(b, ["Karşılaştırma (aynı test seti)", "Silhouette · Davies-Bouldin · Calinski-Harabasz · WCSS · η²"],
             size=16, color=INK)
    arrow(s, 12.17, 4.03, 12.17, 4.58)
    arrow(s, 12.75, 2.02, 13.0, 2.02, head=False)
    arrow(s, 13.0, 2.02, 13.0, 5.15, head=False)
    arrow(s, 13.0, 5.15, 12.77, 5.15)
    text(s, 6.75, 5.95, 6.0, 0.8, "İş sorusu: hangi tür sepetler var, ciroyu hangisi taşıyor ve "
         "ön işleme bu cevabı nasıl değiştiriyor?", size=14, color=MUTED, italic=True)

    # ---------------------------------------------------------------- 3. Yol haritası
    s = D.slide("Yol haritası", "Proje 11 modülden oluşan tek bir hattır", "Tüm maddeler")
    mods = [("İstatistik", "statistics_analysis.py", "5.1"), ("Temel görselleştirme", "visualization.py", "5.2"),
            ("İleri görselleştirme", "advanced_visualization.py", "5.2"), ("Benzerlik / uzaklık", "similarity.py", "5.3"),
            ("Veri kalitesi", "data_quality.py", "3.1"), ("Temizleme + bütünleştirme", "cleaning.py", "5.4–5.5"),
            ("Dönüştürme + ayrıklaştırma", "transformation.py", "5.6–5.7"), ("İndirgeme", "reduction.py", "5.8–5.9"),
            ("Deneyler (GMM)", "experiments.py", "6, 10"), ("Rapor + sunum", "report.py · presentation.py", "8, 11")]
    cw, ch_, gx, gy = 2.25, 1.75, 0.22, 0.3
    for i, (nm, fl, ref) in enumerate(mods):
        r, c = divmod(i, 5)
        xx, yy = 0.6 + c * (cw + gx), 1.7 + r * (ch_ + gy)
        col = BLUE if i < 8 else NAVY
        box(s, xx, yy, cw, ch_, fill=SOFT)
        circle(s, xx + 0.15, yy + 0.15, 0.5, str(i + 1), fill=col, size=15)
        text(s, xx + 0.15, yy + 0.75, cw - 0.3, 0.55, nm, size=15, bold=True, line=0.95)
        text(s, xx + 0.15, yy + 1.3, cw - 0.3, 0.3, fl, size=10, color=MUTED, font=MONO)
        text(s, xx + 0.8, yy + 0.24, cw - 0.95, 0.3, f"Duyuru {ref}", size=11, color=MUTED, align="r")
    code(s, 0.6, 5.85, 7.0, 0.95, ["python main.py                      # tüm hat (~5 dk)",
                                   "python main.py --stage experiments  # tek modül"], size=13)
    text(s, 7.9, 5.9, 4.85, 0.9, [f"**{n_figs}** grafik · **{n_tabs}** tablo · **10** yorumlu rapor",
                                  "Her çıktı kodla, tek komutla yeniden üretilir."],
         size=15, color=INK, accent=BLUE, after=4, anchor="m")

    # ---------------------------------------------------------------- 4. Veri seti
    s = D.slide("Veri setinin kaynağı ve genel özellikleri", "Kaggle: Retail Store Sales — kirli perakende verisi",
                "Duyuru 11.3")
    tiles = [(tr(N["rows"]), "işlem (satır)"), (str(N["cols"]), "özellik (kolon)"), (str(N["n_cat"]), "ürün kategorisi"),
             (str(N["n_item"]), "farklı ürün"), (str(N["n_cust"]), "müşteri"),
             ("3 yıl", f"{N['date_min']:%d.%m.%Y} – {N['date_max']:%d.%m.%Y}")]
    for i, (v, l) in enumerate(tiles):
        stat(s, 0.6 + i * 2.05, 1.65, 1.85, 1.3, v, l, color=BLUE, vsize=28)
    # kirli örnek kayıtlar
    ex_idx = [raw.notna().all(axis=1).idxmax(),
              raw[raw.price.isna() & raw.item.isna()].index[0],
              raw[raw.quantity.isna() & raw.item.isna()].index[0],
              raw[raw.discount.isna() & raw.notna().drop(columns="discount").all(axis=1)].index[0]]
    cols = ["customer_id", "category", "item", "price", "quantity", "total_spent", "payment_method", "location", "date", "discount"]
    hdr = ["Customer", "Category", "Item", "Price", "Qty", "Total", "Payment", "Location", "Date", "Discount"]
    rows, fills = [hdr], {}
    for i, ix in enumerate(ex_idx, start=1):
        r = []
        for j, c in enumerate(cols):
            v = raw.at[ix, c]
            if pd.isna(v):
                r.append("EKSİK")
                fills[(i, j)] = "FDE3D4"
            elif c == "date":
                r.append(f"{v:%Y-%m-%d}")
            elif c in ("price", "quantity", "total_spent"):
                r.append(f"{v:g}")
            else:
                r.append(str(v))
        rows.append(r)
    text(s, 0.6, 3.25, 12, 0.35, "Ham veriden 4 örnek kayıt (turuncu = eksik hücre)", size=14, bold=True)
    table(s, 0.6, 3.65, 12.13, rows, [1.0, 1.55, 1.25, 0.65, 0.55, 0.7, 1.2, 0.85, 1.05, 0.85], row_h=0.42,
          size=12, fills=fills, colors={k: BAD for k in fills})
    text(s, 0.6, 5.95, 12.13, 0.75, ["**Kaynak:** kaggle.com/datasets/ahmedmohamed2003/retail-store-sales-dirty-for-data-cleaning",
                                     "Veri seti temizlik pratiği için kirli yayımlanmıştır; projede veriye **yapay hata eklenmemiştir**."],
         size=13, color=MUTED, accent=INK, after=4)

    # ---------------------------------------------------------------- 5. Özellik türleri
    s = D.slide("Veri setinin tanınması", "11 özellik: dört farklı ölçek türü bir arada", "Duyuru 11.3")
    at = T("01_statistics", "attribute_types")
    info = T("01_statistics", "dataset_info", index_col=0)
    rows = [["Özellik", "Tür", "Tekil değer", "Eksik %", "Açıklama"]]
    fills = {}
    for i, r in enumerate(at.itertuples(index=False), start=1):
        miss_p = info.loc[r[0], "eksik %"]
        rows.append([r[0], r[1], tr(info.loc[r[0], "tekil değer"]), f"{miss_p:.1f}" if miss_p else "0", r[3]])
        if miss_p > 0:
            fills[(i, 3)] = "FDE3D4"
    table(s, 0.6, 1.6, 12.13, rows, [1.45, 2.6, 0.95, 0.8, 5.0], row_h=0.41, size=12,
          align=["l", "l", "r", "r", "l"], fills=fills, bold_cols=(0,))
    text(s, 0.6, 6.6, 12.13, 0.35, "Nominal, ikili, oran ölçekli ve zaman özellikleri bir arada → tek bir uzaklık ölçüsü "
         "yetmez (Gower), sayısal olanlar ise farklı ölçeklerde (normalizasyon gerekir).", size=13, color=MUTED)

    # ---------------------------------------------------------------- 6. Gizli kurallar
    s = D.slide("Veri setinin analizi", "Veride üç kesin kural var: eksikleri hesaplamayı sağlıyor", "Duyuru 11.3")
    rules = [("total = price × quantity", f"Fiyat, adet ve tutarı dolu {tr(N['complete_numeric'])} kayıtta **0 ihlal**."),
             ("price = 5 + 1.5 · (N − 1)", "Item_N_XXX ürününün fiyatı ürün numarasından hesaplanır: **25 farklı fiyat**."),
             ("(kategori, fiyat) → ürün", f"Her kategori + fiyat çifti tek bir ürüne karşılık gelir: **{N['n_item']} ürün, 0 çelişki**.")]
    for i, (f_, d_) in enumerate(rules):
        yy = 1.65 + i * 1.5
        box(s, 0.6, yy, 5.6, 1.3, fill=SOFT)
        circle(s, 0.8, yy + 0.35, 0.6, str(i + 1), fill=NAVY, size=16)
        text(s, 1.6, yy + 0.15, 4.45, 0.45, f_, size=17, bold=True, font=MONO, color=NAVY)
        text(s, 1.6, yy + 0.62, 4.45, 0.6, d_, size=13, color=INK, accent=BLUE)
    text(s, 0.6, 6.25, 5.6, 0.6, "Sonuç: eksik fiyat ve ürün bilgisi **tahmin edilmeden, hesapla** geri kazanılabilir.",
         size=14, color=INK, accent=GOOD)
    pic(s, FIG / "02_visualization" / "scatter_price_total.png", 6.5, 1.55, 6.25, 3.3, crop=(0, 0.06, 0.5, 1.0))
    guide(s, 6.5, 5.0, 6.25, 1.75, [("X ekseni", "birim fiyat"), ("Y ekseni", "sepet tutarı; renk = adet"),
                                    ("Sonuç", "noktalar 10 düz çizgi üzerinde: her çizgi bir adet değeri (tutar = fiyat × adet)")])

    # ---------------------------------------------------------------- 7. Eksik değerler
    s = D.slide("Veri setindeki problemler · 1", f"{tr(N['miss_total'])} hücre eksik: en çok indirim ve ürün kolonunda",
                "Duyuru 11.4")
    mc = N["miss_col"].sort_values(ascending=False)
    chart_bar(s, 0.6, 1.55, 7.6, 5.3, list(mc.index), [("Eksik hücre", mc.values)], horizontal=True,
              point_colors=[TH[0][1] if v > 0 else GRAY for v in mc.values], fmt="#,##0", gap=45,
              cat_title="Kolon", val_title="Eksik hücre sayısı")
    stat(s, 8.6, 1.65, 2.0, 1.35, tr(N["miss_total"]), "eksik hücre", color=ORANGE)
    stat(s, 10.75, 1.65, 2.0, 1.35, f"%{N['miss_total'] / (N['rows'] * N['cols']) * 100:.1f}", "tüm hücrelerin", color=ORANGE)
    stat(s, 8.6, 3.15, 4.15, 1.2, tr(N["rows_any_missing"]),
         f"kayıtta en az bir eksik var (%{N['rows_any_missing'] / N['rows'] * 100:.0f})", color=ORANGE, vsize=26)
    guide(s, 8.6, 4.55, 4.15, 2.3, [("X ekseni", "eksik hücre sayısı"), ("Y ekseni", "ham verideki 11 kolon"),
                                    ("Sonuç", "eksiklik 5 kolonda toplanıyor; kimlik, kategori, ödeme, lokasyon ve tarih tam")])

    # ---------------------------------------------------------------- 8. Eksiklik deseni
    s = D.slide("Veri setindeki problemler · 2", "Eksiklik yapısal: kolonlar hep birlikte eksik", "Duyuru 11.4")
    pic(s, FIG / "02_visualization" / "missing_patterns.png", 0.6, 1.55, 7.2, 3.6)
    guide(s, 0.6, 5.3, 7.2, 1.5, [("X ekseni", "kayıt sayısı"), ("Y ekseni", "aynı kayıtta birlikte eksik olan kolonlar"),
                                  ("Sonuç", "ürün (item) hiçbir zaman tek başına eksik değil")])
    m = N["miss_col"]
    cards = [(ORANGE, f"item + price eksik → {tr(m['price'])} kayıt", "Tutar ve adet biliniyor → fiyat = tutar ÷ adet ile **geri kazanılır**", GOOD),
             (ORANGE, f"item + quantity + total eksik → {tr(m['quantity'])} kayıt", "Yalnız fiyat biliniyor → sepet tutarı **hesaplanamaz**", BAD),
             (ORANGE, f"discount eksik → {tr(m['discount'])} kayıt", "Diğer kolonlardan bağımsız (MCAR) → **'Unknown'** kategorisi", BLUE)]
    for i, (_, h, d_, ac) in enumerate(cards):
        yy = 1.6 + i * 1.75
        box(s, 8.15, yy, 4.6, 1.55, fill=SOFT)
        text(s, 8.35, yy + 0.15, 4.2, 0.4, h, size=15, bold=True)
        text(s, 8.35, yy + 0.65, 4.2, 0.8, d_, size=14, color=INK, accent=ac)

    # ---------------------------------------------------------------- 9. Diğer problemler
    s = D.slide("Veri setindeki problemler · 3", "Eksik değer dışında altı problem daha tespit edildi", "Duyuru 11.4")
    probs = [(tr(n_inconsistent), "Tutarsız veri", "indirim = True ama tutar = fiyat × adet: indirim tutara yansımamış", "kural denetimi"),
             (str(n_out_box), "Aykırı değer", "sepet tutarı = 410 (41 × 10): mümkün olan en büyük sepet", "IQR + 5 yöntem daha"),
             ("1.0", "Gereksiz kimlik", "transaction_id her satırda farklı: genellenebilir bilgi yok", "tekillik oranı"),
             ("≤ 0.05", "Bağımsız bağlam", "müşteri, ödeme, lokasyon, indirim sepet tutarıyla ilişkisiz", "ki-kare, Cramér's V"),
             ("%98", "Ölçek farkı", "ölçeksiz Öklid uzaklığının %98'ini tarih belirliyor", "uzaklık katkı analizi"),
             ("200", "Fazlalık + yüksek boyut", "item ≡ (kategori, fiyat); one-hot ile 200 boyut", "fonksiyonel bağımlılık")]
    for i, (v, h, d_, how) in enumerate(probs):
        r, c = divmod(i, 3)
        xx, yy = 0.6 + c * 4.1, 1.6 + r * 2.35
        box(s, xx, yy, 3.9, 2.15, fill=SOFT)
        text(s, xx + 0.2, yy + 0.12, 3.5, 0.6, v, size=30, bold=True, color=ORANGE)
        text(s, xx + 0.2, yy + 0.75, 3.5, 0.35, h, size=16, bold=True)
        text(s, xx + 0.2, yy + 1.12, 3.5, 0.65, d_, size=13, color=INK, line=0.95)
        text(s, xx + 0.2, yy + 1.8, 3.5, 0.3, f"Tespit: {how}", size=11, color=MUTED)
    text(s, 0.6, 6.35, 12.13, 0.5, "Kontrol edilip temiz çıkanlar: tam tekrar **0** · hatalı format **0** · ürün kodu ↔ kategori çelişkisi **0** · "
         "eksik dönem: Ocak 2025 yalnızca **18 gün**", size=13, color=MUTED, accent=INK)

    # ---------------------------------------------------------------- 10. İstatistik
    s = D.slide("İstatistiksel analiz · 1", "Fiyat ve adet düzgün dağılıyor, sepet tutarı sağa çarpık", "Duyuru 11.5")
    pic(s, FIG / "02_visualization" / "histograms.png", 0.6, 1.55, 8.0, 2.75)
    guide(s, 0.6, 4.45, 8.0, 1.25, [("X ekseni", "değer (birim fiyat / adet / sepet tutarı)"), ("Y ekseni", "frekans (kayıt sayısı); pembe çizgi = ortalama, siyah kesikli = medyan")])
    text(s, 0.6, 5.85, 8.0, 0.95, ["Tutarda **ortalama (129.7) > medyan (108.5)**: çarpıklık 0.83 → büyük sepetler ortalamayı yukarı çekiyor.",
                                   "Fiyat ve adette çarpıklık ≈ 0 ve basıklık ≈ −1.2: **düzgün (uniform)** dağılım."],
         size=13, color=INK, accent=NAVY, bullet=True, after=4)
    metrics = [("ortalama", "ortalama"), ("medyan", "medyan"), ("std. sapma", "std. sapma"), ("min", "min"),
               ("Q1", "Q1"), ("Q3", "Q3"), ("max", "max"), ("IQR", "IQR"), ("çarpıklık", "çarpıklık"), ("basıklık", "basıklık (excess)")]
    rows = [["Ölçü", "Fiyat", "Adet", "Tutar"]]
    for lab, col in metrics:
        rows.append([lab] + [f"{desc.loc[c, col]:.2f}" for c in ["price", "quantity", "total_spent"]])
    table(s, 8.9, 1.6, 3.85, rows, [1.35, 0.85, 0.8, 0.85], row_h=0.44, size=12, align=["l", "r", "r", "r"], bold_cols=(0,))

    # ---------------------------------------------------------------- 11. İstatistiksel testler
    s = D.slide("İstatistiksel analiz · 2", "Testler: dağılımlar normal değil, bağlam özellikleri bağımsız", "Duyuru 11.5")
    pic(s, FIG / "02_visualization" / "heatmap_cramers_v.png", 0.6, 1.45, 4.9, 3.75)
    guide(s, 0.6, 5.3, 4.9, 1.55, [("Satır / sütun", "kategorik özellikler"), ("Renk", "Cramér's V (0 = ilişki yok, 1 = tam ilişki)"),
                                   ("Sonuç", f"en ilişkili çift bile {cv_max[1]} – {cv_max[2]} (V = {cv_max[0]:.2f}): pratikte ilişki yok")], size=12)
    n_bonf = int((mcar["sonuç (Bonferroni)"] == "MCAR değil").sum())
    tests = [("Normallik testleri", "Shapiro-Wilk, D'Agostino, Kolmogorov-Smirnov, Anderson-Darling",
              "3 özelliğin **hiçbiri normal değil** (tüm p < 0.001) → parametrik olmayan testler kullanıldı"),
             ("Kruskal-Wallis", "Sepet tutarı gruplara göre farklı mı?",
              f"yalnız **kategori** anlamlı (H = {kw.loc['category', 'H']:.1f}, p < 0.001); ödeme, lokasyon, müşteri, indirim değil"),
             ("Ki-kare + Cramér's V", "Kategorik özellik çiftleri bağımlı mı?",
              "tüm çiftlerde **V ≤ 0.05** → bağlam özellikleri birbirinden ve tutardan bağımsız"),
             ("MCAR testi (16 ki-kare)", "Eksik olma durumu bir kategoriye bağlı mı?",
              f"Bonferroni düzeltmesi sonrası **{n_bonf} anlamlı test** → eksiklik rastgele (MCAR)")]
    for i, (h, q, r_) in enumerate(tests):
        yy = 1.55 + i * 1.27
        box(s, 5.85, yy, 6.9, 1.15, fill=SOFT)
        text(s, 6.05, yy + 0.1, 6.5, 0.35, h, size=15, bold=True)
        text(s, 6.05, yy + 0.43, 6.5, 0.3, q, size=12, color=MUTED, italic=True)
        text(s, 6.05, yy + 0.73, 6.5, 0.45, r_, size=13, color=INK, accent=NAVY)
    text(s, 5.85, 6.62, 6.9, 0.25, "Ayrıca: kovaryans, Pearson ve Spearman korelasyonu, ağırlıklı ortalama, beş sayı özeti (Modül 1).",
         size=11, color=MUTED)

    # ---------------------------------------------------------------- 12. Temel görselleştirme
    s = D.slide("Veri görselleştirme · 1", "Temel grafikler: dağılım, ilişki ve zaman", "Duyuru 11.6")
    # Geniş grafikler solda üst üste, kare scatter matrix sağda büyük: her grafik alanını en iyi kullanır
    wide = [(FIG / "02_visualization" / "boxplots.png", "Boxplot",
             "X: özellik · Y: değer. Kutu = Q1–Q3, çizgi = medyan.", "tutarda 60 üst aykırı (hepsi 410)."),
            (FIG / "02_visualization" / "qq_plots.png", "Q-Q grafiği",
             "X: teorik normal kantil · Y: gözlenen değer.", "uçlar düz çizgiden sapıyor → normal değil."),
            (FIG / "02_visualization" / "monthly_revenue.png", "Aylık ciro",
             "X: ay · Y: aylık toplam ciro.", "belirgin trend yok; Ocak 2025 yalnızca 18 gün.")]
    for i, (p, h, how, res_) in enumerate(wide):
        yy = 1.42 + i * 1.62
        box(s, 0.6, yy, 8.0, 1.52, fill=WHITE, line=LINE)
        pic(s, p, 0.66, yy + 0.05, 4.95, 1.42)
        text(s, 5.75, yy + 0.1, 2.75, 0.32, h, size=15, bold=True)
        text(s, 5.75, yy + 0.45, 2.75, 1.05, [how, f"**Sonuç:** {res_}"], size=11, color=INK, accent=GOOD,
             after=2, line=0.95)
    box(s, 8.8, 1.42, 3.93, 4.76, fill=WHITE, line=LINE)
    pic(s, FIG / "02_visualization" / "scatter_matrix.png", 8.88, 1.47, 3.77, 3.6)
    text(s, 8.95, 5.08, 3.65, 0.3, "Scatter matrix", size=15, bold=True)
    text(s, 8.95, 5.4, 3.65, 0.78, ["X / Y: özellik çiftleri; köşegen = histogram.",
                                    "**Sonuç:** tutar fiyat ve adetle artıyor, tarihle ilişkisiz."],
         size=11, color=INK, accent=GOOD, after=2, line=0.95)
    verdict(s, 0.6, 6.32, 12.13, 0.6, f"En güçlü ilişki **adet ↔ tutar (r = {pear.loc['quantity', 'total_spent']:.2f})**, ardından "
            f"**fiyat ↔ tutar (r = {pear.loc['price', 'total_spent']:.2f})**. Tarih hiçbir özellikle ilişkili değil "
            f"(|r| < 0.02) → segmentleri fiyat ve adet belirleyecek.", size=13)

    # ---------------------------------------------------------------- 13. İleri görselleştirme
    s = D.slide("Veri görselleştirme · 2", "İleri görselleştirme: 14 teknik elle kodlandı, 3 örnek", "Duyuru 11.6")
    adv = [("chernoff_faces", "Chernoff yüzleri",
            "Her yüz bir müşteri: genişlik = ort. sepet, göz = işlem sayısı, gülümseme = indirim oranı.",
            "yüzler birbirine çok benziyor; en farklısı CUST_24 (iri gözler = en çok işlem)."),
           ("social_network_customers", "Müşteri benzerlik ağı",
            "Düğüm = müşteri, kalın çizgi = güçlü kosinüs benzerliği, renk = en çok saptığı kategori.",
            "bağlar her yöne dağılmış: birbirinden ayrılan müşteri grupları yok."),
           ("treemap", "Squarified tree-map",
            "Kutu alanı = ciro; departman → kategori hiyerarşisi.",
            "8 kategorinin cirosu birbirine yakın: satışlar kategoriler arasında dengeli.")]
    for i, (f_, h, how, res_) in enumerate(adv):
        xx = 0.6 + i * 4.1
        box(s, xx, 1.42, 3.95, 4.7, fill=WHITE, line=LINE)
        pic(s, FIG / "03_advanced_visualization" / f"{f_}.png", xx + 0.08, 1.5, 3.79, 3.05)
        text(s, xx + 0.15, 4.62, 3.65, 0.3, h, size=15, bold=True)
        text(s, xx + 0.15, 4.95, 3.65, 1.15, [how, f"**Sonuç:** {res_}"], size=11, color=INK, accent=GOOD,
             after=3, line=0.95)
    verdict(s, 0.6, 6.22, 12.13, 0.68, "Üç görselin ortak mesajı: **müşteriler ve kategoriler birbirine çok benziyor**; tek belirgin fark "
            "sepet tutarında. Diğer 11 teknik (paralel koordinatlar, takvim pikselleri, star glyph, sunburst…) Modül 3 raporunda.", size=12)

    # ---------------------------------------------------------------- 14. Benzerlik
    s = D.slide("Benzerlik ve uzaklık ölçümleri · 1", "11 ölçü elle kodlandı ve scipy ile doğrulandı", "Duyuru 11.7")
    groups = [("Sayısal", ["Öklid (p=2)", "Manhattan (p=1)", "Minkowski (p=3)", "Supremum (p=∞)"], BLUE),
              ("İkili", ["Hamming", "Basit eşleşme (SMC)", "Jaccard", "Simetrik / asimetrik ikili"], TEAL),
              ("Vektör / sıralı / karma", ["Kosinüs (ham + merkezlenmiş)", "Sıralı (z-dönüşümü)", "Gower (karma + eksik)"], GOLD)]
    yy = 1.6
    for h, lst, col in groups:
        text(s, 0.6, yy, 4.6, 0.3, h, size=14, bold=True, color=NAVY)
        yy += 0.34
        for itm in lst:
            b = box(s, 0.6, yy, 4.6, 0.3, fill=SOFT, radius=0.3)
            circle(s, 0.7, yy + 0.06, 0.18, "", fill=col)
            text(s, 1.05, yy + 0.01, 4.0, 0.28, itm, size=12, anchor="m")
            yy += 0.34
        yy += 0.1
    pic(s, FIG / "04_similarity" / "numeric_distance_matrices.png", 5.5, 1.5, 7.25, 2.2)
    text(s, 5.5, 3.7, 7.25, 0.3, "Aynı 8 sepet için 4 uzaklık matrisi: satır/sütun = kayıt, renk ve değer = uzaklık (koyu = uzak)",
         size=11, color=MUTED)
    verdict(s, 5.5, 4.0, 7.25, 0.62, f"En benzer çift **{eu_near[1]} – {eu_near[2]}** (Öklid {eu_near[0]:.2f})"
            + (", dört ölçüde de aynı" if near_same else "") + f"; en uzak **{eu_far[1]} – {eu_far[2]}** ({eu_far[0]:.2f}).", size=12)
    code(s, 5.5, 4.75, 7.25, 2.1, [
        "def minkowski_matrix(X, p):",
        "    # d(i,j) = ( Σ |x_if − x_jf|^p )^(1/p)",
        "    diff = np.abs(X[:, None, :] - X[None, :, :])",
        "    if np.isinf(p):            # Supremum: en büyük fark",
        "        return diff.max(axis=2)",
        "    return (diff ** p).sum(axis=2) ** (1 / p)"], title="src/similarity.py", size=13)

    # ---------------------------------------------------------------- 15. Ölçeklemenin etkisi
    s = D.slide("Benzerlik ve uzaklık ölçümleri · 2", "Ölçeksiz veride uzaklığın %98'ini tarih belirliyor", "Duyuru 11.7")
    pic(s, FIG / "04_similarity" / "scaling_effect_on_distance.png", 0.6, 1.55, 7.9, 3.7)
    guide(s, 0.6, 5.4, 7.9, 1.45, [("X ekseni", "her özelliğin kare Öklid uzaklığına katkısı (%)"),
                                   ("Y ekseni", "ölçeksiz ham veri ve min-max ölçekli veri"),
                                   ("Sonuç", "tarih 0–1113 gün, adet 1–10 aralığında: büyük ölçekli özellik uzaklığı ele geçiriyor")])
    box(s, 8.85, 1.6, 3.9, 2.55, fill=SOFT)
    text(s, 9.05, 1.75, 3.5, 2.3, ["**Neden önemli?**",
                                   "GMM uzaklık / kovaryans tabanlıdır. Ölçek eşitlenmezse model sepeti değil, **hangi gün** alışveriş yapıldığını kümeler."],
         size=14, color=INK, accent=NAVY, after=8)
    box(s, 8.85, 4.35, 3.9, 2.5, fill=SOFT)
    text(s, 9.05, 4.5, 3.5, 2.25, ["**Ölçüler aynı sırayı mı veriyor?**",
                                   "Öklid, Manhattan ve Supremum sıralamaları yüksek korelasyonlu; Gower ve kosinüs farklı komşular seçiyor (5-NN örtüşmesi, Modül 4)."],
         size=14, color=INK, accent=NAVY, after=8)

    # ---------------------------------------------------------------- 16. Benzerlik sonuçları
    s = D.slide("Benzerlik ve uzaklık ölçümleri · 3", "Sonuçlar: aralarında en çok benzerlik olan hangisi?", "Duyuru 11.7")
    others = [c for c in rank.columns if c != "Öklid"]
    short_m = {"Minkowski p=3": "Minkowski p=3", "Manhattan": "Manhattan", "Supremum": "Supremum",
               "Kosinüs (1-cos)": "Kosinüs", "Gower (tüm öz.)": "Gower"}
    order_m = sorted(others, key=lambda c: -rank.loc["Öklid", c])
    chart_bar(s, 0.6, 1.45, 5.6, 3.85, [short_m.get(c, c) for c in order_m],
              [("Sıralama benzerliği (Spearman ρ)", [rank.loc["Öklid", c] for c in order_m]),
               ("5 en yakın komşu örtüşmesi", [knn.loc["Öklid", c] for c in order_m])],
              colors=list(TH[1]), fmt="0.00", vmin=0, vmax=1.1, legend=True, gap=55, overlap=-5, size=11, label_size=10,
              cat_title="Öklid ile karşılaştırılan ölçü", val_title="Öklid'e benzerlik (1 = aynı)")
    guide(s, 0.6, 5.4, 5.6, 0.85, [("Okuma", "çubuk ne kadar yüksekse ölçü, Öklid ile o kadar aynı komşuları seçiyor")], size=12)
    cards = [("En benzer iki ölçü", f"{rk_max[1]} ↔ {rk_max[2]}",
              f"ρ = {rk_max[0]:.3f} · 5-NN örtüşme %{knn.loc[rk_max[1], rk_max[2]] * 100:.0f}: neredeyse aynı sıralama", TH[1][0]),
             ("En farklı iki ölçü", f"{short_m.get(rk_min[1], rk_min[1])} ↔ {short_m.get(rk_min[2], rk_min[2])}",
              f"ρ = {rk_min[0]:.2f}: Gower nominal özellikleri de sayıyor, 5-NN örtüşme yalnız %{knn.loc[rk_min[1], rk_min[2]] * 100:.0f}", TH[1][1]),
             ("En benzer iki müşteri", f"{cus_max[1]} ↔ {cus_max[2]}",
              f"merkezlenmiş kosinüs {cus_max[0]:.2f}; en farklı çift {cus_min[1]} ↔ {cus_min[2]} ({cus_min[0]:.2f})", TH[0][0]),
             ("En benzer iki sepet (ikili öz.)", f"{jac[1]} ↔ {jac[2]}",
              f"Jaccard {jac[0]:.2f}: one-hot özelliklerin %{jac[0] * 100:.0f}'i ortak", TH[2][1])]
    for i, (h, v, d_, col) in enumerate(cards):
        yy = 1.45 + i * 1.2
        box(s, 6.5, yy, 6.25, 1.08, fill=SOFT)
        box(s, 6.5, yy, 0.09, 1.08, fill=col, rounded=False)
        text(s, 6.75, yy + 0.08, 2.6, 0.3, h, size=12, bold=True, color=MUTED)
        text(s, 9.3, yy + 0.06, 3.35, 0.36, v, size=16, bold=True, color=NAVY, align="r")
        text(s, 6.75, yy + 0.48, 5.9, 0.55, d_, size=12, color=INK, line=0.95)
    verdict(s, 0.6, 6.35, 12.15, 0.58, f"Minkowski ailesi aynı komşuları seçiyor → GMM'nin Öklid tabanlı yapısı yeterli. Ham kosinüste tüm müşteriler "
            f"{cosr.values[np.triu_indices(len(cosr), 1)].min():.2f}–{cosr.values[np.triu_indices(len(cosr), 1)].max():.2f} arası: **müşteriler birbirine çok benziyor**.", size=12)

    # ---------------------------------------------------------------- 17. GMM
    s = D.slide("Seçilen problem ve algoritma", "Gaussian Mixture Model: her sepet bir olasılık dağılımına ait", "Duyuru 11.8")
    box(s, 0.6, 1.6, 6.0, 1.25, fill=NAVY)
    text(s, 0.8, 1.72, 5.6, 0.6, "p(x) = Σₖ πₖ · 𝒩(x | μₖ, Σₖ)", size=26, color=WHITE, font=HEAD, align="c", anchor="m")
    text(s, 0.8, 2.33, 5.6, 0.45, "πₖ: segment ağırlığı · μₖ: segment merkezi · Σₖ: segmentin şekli (kovaryans)",
         size=12, color="C9D6E8", align="c")
    steps = [("Başlat", "k-means ile μ, Σ, π"), ("E adımı", "her sepet için segment olasılığı γ"),
             ("M adımı", "π, μ, Σ'yı γ ile güncelle"), ("Yakınsadı mı?", "log-olabilirlik artışı < 0.001")]
    for i, (h, d_) in enumerate(steps):
        yy = 3.1 + i * 0.93
        b = box(s, 0.6, yy, 3.0, 0.75, fill=BLUE if i in (1, 2) else SOFT)
        label_in(b, h, size=15, color=WHITE if i in (1, 2) else INK)
        text(s, 3.8, yy + 0.2, 2.8, 0.4, d_, size=13, color=INK)
        if i < 3:
            arrow(s, 2.1, yy + 0.76, 2.1, yy + 0.92)
    text(s, 0.6, 6.75 - 0.05, 6.0, 0.3, "Hayır → E adımına dön · Evet → her sepet en olası segmente atanır", size=11, color=MUTED)
    rows = [["Parametre", "Değer", "Anlamı"],
            ["n_components", "4", "segment sayısı (BIC + silhouette ile seçildi)"],
            ["covariance_type", "full", "her segment kendi eğik elipsine sahip"],
            ["reg_covar", "0.01", "kovaryansa eklenir: ayrık değerlerde çöküşü önler"],
            ["init_params", "kmeans", "başlangıç merkezleri k-means'ten"],
            ["n_init", "5", "5 farklı başlangıç, en iyi olabilirlik seçilir"],
            ["max_iter / tol", "300 / 0.001", "EM'in durma koşulu"],
            ["random_state", "42", "tekrarlanabilirlik"]]
    table(s, 6.95, 1.6, 5.8, rows, [1.55, 1.0, 3.25], row_h=0.44, size=12, bold_cols=(0,))
    text(s, 6.95, 5.3, 5.8, 1.55, ["**Neden GMM?** Yumuşak atama (her sepetin segment olasılığı), eliptik segmentler, "
                                   "K seçimi için olabilirlik tabanlı BIC.",
                                   "**İki deneyde de** parametreler aynıdır (config.GMM_PARAMS)."],
         size=13, color=INK, accent=NAVY, after=6)

    # ---------------------------------------------------------------- 17. Split ve protokol
    s = D.slide("Eğitim ve değerlendirme düzeni", "Adil karşılaştırma: aynı veri, aynı bölme, aynı model", "Duyuru 6.3")
    b = box(s, 0.6, 1.65, 3.0, 1.2, fill=NAVY)
    label_in(b, [f"{tr(n_model)} sepet", "tutarı bilinen kayıtlar"], size=18)
    b = box(s, 4.3, 1.4, 3.1, 1.0, fill=BLUE)
    label_in(b, [f"Eğitim  {tr(n_train)}", "%80 · ön işleme + GMM fit"], size=16)
    b = box(s, 4.3, 2.75, 3.1, 1.0, fill=ORANGE)
    label_in(b, [f"Test  {tr(n_test)}", "%20 · yalnızca raporlama"], size=16)
    arrow(s, 3.62, 2.1, 4.28, 1.9)
    arrow(s, 3.62, 2.4, 4.28, 3.2)
    b = box(s, 8.1, 1.1, 2.4, 0.85, fill=SOFT, line=BLUE)
    label_in(b, [f"Alt-eğitim  {tr(n_train - n_valid)}", "ek deneylerde fit"], size=14, color=INK)
    b = box(s, 8.1, 2.1, 2.4, 0.85, fill=SOFT, line=BLUE)
    label_in(b, [f"Doğrulama  {tr(n_valid)}", "yöntem seçimi"], size=14, color=INK)
    arrow(s, 7.42, 1.75, 8.08, 1.5)
    arrow(s, 7.42, 2.0, 8.08, 2.5)
    text(s, 10.75, 1.2, 2.0, 1.7, "Ek deneylerdeki seçimler doğrulama setiyle yapılır; test hiçbir seçimde kullanılmaz.",
         size=12, color=MUTED, italic=True)
    rules_ = ["**Tabakalı bölme:** her kategori eğitim ve testte aynı oranda (stratify = category), random_state = 42",
              "**Sızıntı yok:** tüm ön işleme sklearn Pipeline içinde, yalnızca eğitimde öğrenilir; teste sadece uygulanır",
              f"**Aynı gözlemler:** tutarı bilinmeyen {tr(n_dropped)} kayıt iki deneyde de yok (segmentlenemez, değerlendirilemez)",
              "**Ortak referans uzay:** iki deney farklı özellik kullandığı için ölçütler z-skor (fiyat, adet, tutar) uzayında hesaplanır"]
    text(s, 0.6, 4.15, 6.6, 2.7, rules_, size=13, color=INK, accent=NAVY, bullet=True, after=8)
    code(s, 7.5, 4.15, 5.25, 2.7, [
        "train, test = train_test_split(",
        "    df, test_size=0.20,",
        "    random_state=42,",
        "    stratify=df['category'])",
        "pipe.fit(train)        # yalnızca eğitim",
        "labels = pipe.predict(test)"], title="src/modeling.py", size=13)

    # ---------------------------------------------------------------- 18. Deney I
    s = D.slide("Deney I · ön işleme öncesi", "Ham veride bir segment yalnızca eksik fiyatları topladı", "Duyuru 11.9")
    text(s, 0.6, 1.6, 4.4, 0.35, "Zorunlu minimum düzenlemeler", size=16, bold=True)
    text(s, 0.6, 2.05, 4.4, 2.4, ["**transaction_id** çıkarıldı: her satırda farklı",
                                  "**Metin → tam sayı kodu:** GMM sayı ister",
                                  "**Tarih → gün sayısı**",
                                  "**Eksik → −1:** GMM boş değer kabul etmez"],
         size=14, color=INK, accent=NAVY, bullet=True, after=6)
    stat(s, 0.6, 4.4, 1.38, 1.15, tr(sil1, 3), "Silhouette", color=ORANGE, vsize=22, lsize=11)
    stat(s, 2.1, 4.4, 1.38, 1.15, tr(e1["Davies-Bouldin (referans)"], 2), "Davies-Bouldin", color=ORANGE, vsize=22, lsize=11)
    stat(s, 3.6, 4.4, 1.38, 1.15, tr(e1["η² sepet tutarı"], 2), "η² (tutar)", color=ORANGE, vsize=22, lsize=11)
    text(s, 0.6, 5.7, 4.4, 1.1, f"10 özellik · EM {int(float(exp1_iter(TAB)))} iterasyon · eğitim {e1['eğitim süresi (sn)']:.1f} sn",
         size=12, color=MUTED)
    sp = T("09_experiments", "exp1_segment_vs_missing_price", index_col=0)
    cats = [f"Segment {i}" for i in sp.index]
    chart_bar(s, 5.3, 1.5, 7.45, 3.85, cats, [("Fiyatı dolu", sp.iloc[:, 0].values), ("Fiyatı EKSİK (−1)", sp.iloc[:, 1].values)],
              stacked=True, colors=[GRAY, TH[2][1]], fmt="#,##0;;", legend=True, gap=55,
              cat_title="Deney I'in bulduğu segment", val_title="Test sepeti sayısı")
    guide(s, 5.3, 5.45, 7.45, 1.4, [("Sonuç", f"Segment 0'daki {int(sp.iloc[0, 1])} sepetin hepsi fiyatı eksik kayıt: model müşteri davranışını değil "
                                              f"**veri hatasını** öğrendi (eksik fiyat ile NMI = {e1['maks. bağlam NMI']:.2f})")])

    # ---------------------------------------------------------------- Sorun → çözüm özeti
    s = D.slide("Veride çıkan sorunlar ve çözümlerimiz", "Şu sorun çıktı → şöyle çözdük → sonuç", "Duyuru 11.4 · 11.10")
    rec = int(a[0]) - miss_after_item
    sc_ = scl.set_index("yöntem")["Silhouette (test)"]
    ps = [(f"{tr(N['miss_total'])} eksik hücre", "price, item, discount, quantity, total",
           "price = total ÷ quantity · item kataloğu · discount 'Unknown'", f"{tr(rec)} değer hesapla geri kazanıldı · 0 eksik"),
          (f"{tr(n_dropped)} kayıtta tutar yok", "quantity + total birlikte eksik",
           "satır silindi (1 denklem, 2 bilinmeyen)", f"kayıp %{n_dropped / N['rows'] * 100:.1f}, MCAR → yanlılık yok"),
          ("Eksikler −1 kodlu (Deney I)", "model 'eksik fiyat' segmenti öğrendi",
           "deterministik onarım: −1 kodu kalmadı", f"eksiklik NMI {e1['maks. bağlam NMI']:.2f} → {abl.iloc[1]['maks. bağlam NMI (test)']:.3f}"),
          (f"{tr(n_inconsistent)} tutarsız indirim", "discount = True ama tutar indirimsiz",
           "discount model girdisinden çıkarıldı", "tutarsız bilgi modele girmiyor"),
          ("Ölçek farkı", "uzaklığın %98'ini tarih belirliyor",
           "Z-Score normalizasyon + tarih çıkarıldı", f"silhouette {sc_['Ölçeksiz']:.3f} → {sc_['Z-Score']:.3f}"),
          (f"{n_out_box} aykırı değer (410)", "IQR üst kuyruk",
           "silinmedi: 41 × 10 geçerli sepet", f"cironun %{top['ciro payı %']:.0f}'sini taşıyan segment korundu"),
          ("Gereksiz + fazlalık özellik", "kimlik, bağlam, item ≡ (kategori, fiyat)",
           "özellik seçimi: 10 → 3 (price, quantity, total)",
           f"silhouette {abl.iloc[3]['Silhouette (test)']:.3f} → {abl.iloc[4]['Silhouette (test)']:.3f}")]
    heads = [("SORUN", ORANGE, 0.6, 3.55), ("NASIL ÇÖZDÜK?", BLUE, 4.45, 4.25), ("SONUÇ", GOOD, 9.0, 3.75)]
    for h, col, xx, ww in heads:
        text(s, xx, 1.38, ww, 0.3, h, size=12, bold=True, color=col)
    for i, (p_, ev, sol, res_) in enumerate(ps):
        yy = 1.72 + i * 0.75
        box(s, 0.6, yy, 3.55, 0.66, fill="FDEBE1")
        text(s, 0.75, yy + 0.04, 3.3, 0.3, p_, size=13, bold=True, color=INK)
        text(s, 0.75, yy + 0.35, 3.3, 0.28, ev, size=10, color=MUTED)
        arrow(s, 4.17, yy + 0.33, 4.43, yy + 0.33, color=MUTED)
        b = box(s, 4.45, yy, 4.25, 0.66, fill="E6F0FC")
        text(s, 4.6, yy + 0.05, 4.0, 0.56, sol, size=12, color=INK, anchor="m", line=0.95)
        arrow(s, 8.72, yy + 0.33, 8.98, yy + 0.33, color=MUTED)
        box(s, 9.0, yy, 3.75, 0.66, fill="E3F4EC")
        text(s, 9.15, yy + 0.05, 3.5, 0.56, res_, size=12, color=INK, bold=True, anchor="m", line=0.95)

    # ---------------------------------------------------------------- 19. Ön işleme hattı
    s = D.slide("Uygulanan veri ön işleme yöntemleri", "12 adımlık, denetim kayıtlı temizlik hattı", "Duyuru 11.10")
    au = audit.copy()
    for i, r in enumerate(au.itertuples(index=False)):
        rr, cc = divmod(i, 4)
        xx, yy = 0.6 + cc * 3.1, 1.55 + rr * 1.42
        changed = i in (4, 5, 6, 8, 9, 10, 11)
        box(s, xx, yy, 2.9, 1.25, fill=SOFT if not changed else "E6F0FC")
        nm = re.sub(r"^\d+\.\s*", "", r[0])
        circle(s, xx + 0.12, yy + 0.12, 0.42, str(i), fill=BLUE if changed else GRAY, size=12)
        text(s, xx + 0.65, yy + 0.12, 2.15, 0.45, nm, size=13, bold=True, line=0.92)
        text(s, xx + 0.15, yy + 0.6, 2.65, 0.3, r[1], size=10, color=MUTED, line=0.9)
        text(s, xx + 0.15, yy + 0.92, 2.65, 0.3, f"{tr(r[2])} kayıt · {r[3]} kolon · {tr(r[4])} eksik", size=11, color=INK)
    text(s, 0.6, 5.85, 12.13, 0.3, "Deney II modeline giden sklearn Pipeline (her adım yalnızca eğitimde fit edilir):", size=13, bold=True)
    flow = ["AmountPrice\nRepairer", "Catalog\nImputer", "Discount\nImputer", "Feature\nGenerator", "Özellik seçimi\n+ StandardScaler", "Gaussian\nMixture"]
    for i, f_ in enumerate(flow):
        xx = 0.6 + i * 2.05
        b = box(s, xx, 6.22, 1.8, 0.72, fill=NAVY if i == 5 else BLUE)
        label_in(b, f_.split("\n"), size=12)
        if i < 5:
            arrow(s, xx + 1.81, 6.58, xx + 2.04, 6.58)

    # ---------------------------------------------------------------- 20. Neyi neden sildim
    s = D.slide("Veri temizleme · silinen veri", f"Silinen tek veri: tutarı hesaplanamayan {tr(n_dropped)} kayıt",
                "Duyuru 11.10")
    text(s, 0.6, 1.55, 6.3, 0.4, "Tek denklem, üç değişken: total = price × quantity", size=16, bold=True, color=NAVY)
    hdr = ["Durum", "price", "quantity", "total", "Ne yapılabilir?", "Karar"]
    rows = [hdr,
            [f"A · {tr(m['price'])} kayıt", "?", "✓", "✓", "price = total ÷ quantity", "ONARILDI"],
            [f"B · {tr(m['quantity'])} kayıt", "✓", "?", "?", "1 denklem, 2 bilinmeyen", "SİLİNDİ"]]
    fills = {(1, 1): "FDE3D4", (2, 2): "FDE3D4", (2, 3): "FDE3D4", (1, 5): "D9F2E6", (2, 5): "F8D7D7"}
    table(s, 0.6, 2.1, 6.3, rows, [1.45, 0.65, 0.85, 0.65, 2.05, 1.05], row_h=0.55, size=13,
          align=["l", "c", "c", "c", "l", "c"], fills=fills, colors={(1, 5): GOOD, (2, 5): BAD}, bold_cols=(5,))
    text(s, 0.6, 3.95, 6.3, 0.35, "Neden silmek zorundaydım?", size=16, bold=True)
    text(s, 0.6, 4.4, 6.3, 2.5, ["Segmentasyonun ana değişkeni olan **sepet tutarı bilinmiyor**.",
                                 "Doldurmak = 604 sepete **uydurma tutar** vermek (ör. medyan 108.5): GMM sahte bir yoğunluk öğrenirdi.",
                                 f"Kayıp küçük ve rastgele: **%{n_dropped / N['rows'] * 100:.1f}**, MCAR testi anlamsız → yanlılık yok.",
                                 "Bu kayıtlar **iki deneyde de yok** → karşılaştırma adil."],
         size=14, color=INK, accent=NAVY, bullet=True, after=6)
    box(s, 7.3, 1.55, 5.45, 5.3, fill=SOFT)
    text(s, 7.55, 1.7, 5.0, 0.4, "Bilerek SİLİNMEYENLER", size=16, bold=True, color=GOOD)
    keep = [(str(n_out_box), "aykırı değer", "Hepsi 410 = 41 × 10: en pahalı ürünün 10 adedi. Geçerli ve en değerli sepetler."),
            ("92", "kimlik/tarih hariç benzer kayıt", "Aynı müşterinin aynı ürünü tekrar alması: gerçek tekrar alışveriş."),
            (tr(m["discount"]), "indirim eksiği", "Satırı silmek verinin %33'ünü yok ederdi; 'Unknown' ile korundu."),
            ("8", "kolon", "Veri setinden silinmedi, yalnızca model girdisinden çıkarıldı (sonraki slayt).")]
    for i, (v, h, d_) in enumerate(keep):
        yy = 2.25 + i * 1.13
        text(s, 7.55, yy, 1.2, 0.5, v, size=24, bold=True, color=BLUE, align="r")
        text(s, 8.95, yy, 3.65, 0.3, h, size=14, bold=True)
        text(s, 8.95, yy + 0.32, 3.65, 0.75, d_, size=12, color=INK, line=0.95)

    # ---------------------------------------------------------------- 21. Kolonlar
    s = D.slide("Özellik seçimi · çıkarılan kolonlar", "Modele girmeyen 8 kolon ve kanıtları", "Duyuru 11.10")
    rows = [["Kolon", "Neden kullanılmadı?", "Kanıt"],
            ["transaction_id", "kimlik: bilgi taşımaz", "tekillik oranı 1.0"],
            ["customer_id", "sepet davranışından bağımsız", f"Kruskal p = {kw.loc['customer_id', 'p-değeri']:.2f} · NMI {e2['maks. bağlam NMI']:.3f}"],
            ["payment_method", "bağımsız", f"Kruskal p = {kw.loc['payment_method', 'p-değeri']:.2f} · V ≤ 0.05"],
            ["location", "bağımsız", f"Kruskal p = {kw.loc['location', 'p-değeri']:.2f}"],
            ["discount", "tutara yansımamış (tutarsız) + bağımsız", f"{tr(n_inconsistent)} çelişki · p = {kw.loc['discount', 'p-değeri']:.2f}"],
            ["date", "tutarla ilişkisiz; ölçeksiz uzaklığı ele geçiriyor", "uzaklığın %98'i · çeyrek NMI 0.004"],
            ["item", "fazlalık: (kategori, fiyat) ile aynı bilgi", "200 ürün = 200 (kategori, fiyat) çifti"],
            ["category", "fiyat bilgisi zaten price'ta; one-hot sahte segment üretir", "ablasyon adım 3: silhouette −0.014"]]
    table(s, 0.6, 1.6, 8.0, rows, [1.6, 3.55, 2.85], row_h=0.5, size=12, bold_cols=(0,))
    box(s, 8.95, 1.6, 3.8, 1.95, fill=NAVY)
    text(s, 9.15, 1.75, 3.4, 1.7, ["**Kalan model girdisi**", "price · quantity · total_spent", "Z-Score ile ölçeklenmiş 3 özellik"],
         size=15, color=WHITE, accent="F7A072", after=6)
    text(s, 8.95, 3.8, 3.8, 3.0, ["Seçim deneyle doğrulandı: **ileri seçim** ve **stepwise** aynı 3 özelliği (+ katkısı ≈ 0 olan location) seçti.",
                                  f"Tüm 16 özellik grubuyla ({int(fs.iloc[0]['boyut'])} boyut) test silhouette **{fs.iloc[0]['Silhouette (test)']:.3f}**.",
                                  "İşlenmiş veri setinde 24 kolon **duruyor**; çıkarma yalnız GMM girdisi içindir."],
         size=13, color=INK, accent=NAVY, bullet=True, after=8)

    # ---------------------------------------------------------------- 22. Düzeltme yöntemleri
    s = D.slide("Veri temizleme · düzeltilen veri", "Silinmeyen eksikler hesapla geri kazanıldı", "Duyuru 11.10")
    rows = [["Kolon", "Eksik", "Yöntem", "Neden bu yöntem?", "Sonuç"],
            ["price", tr(m["price"]), "price = total ÷ quantity", "kural tüm kayıtlarda geçerli: tahmin değil, hesap", "609 / 609 · hata 0"],
            ["item", tr(m["item"]), "katalog: (kategori, fiyat) → ürün", "eşleme birebir (200 ürün, 0 çelişki)", "1.213 / 1.213"],
            ["discount", tr(m["discount"]), "sabit değer: 'Unknown'", "MCAR ve tutara etkisiz; tahmin etmek uydurma olurdu", "0 eksik, bilgi korundu"],
            ["quantity, total", tr(m["quantity"]), "satır silme", "1 denklem, 2 bilinmeyen (önceki slayt)", f"{tr(n_dropped)} kayıt çıktı"]]
    table(s, 0.6, 1.6, 12.13, rows, [1.35, 0.8, 2.85, 4.4, 2.0], row_h=0.5, size=13, align=["l", "r", "l", "l", "l"],
          bold_cols=(0,), colors={(1, 4): GOOD, (2, 4): GOOD, (3, 4): GOOD})
    code(s, 0.6, 4.35, 6.2, 2.5, [
        "class AmountPriceRepairer:  # durumsuz (stateless)",
        "    def transform(self, X):",
        "        m = X.price.isna() & X.quantity.notna() \\",
        "            & X.total_spent.notna()",
        "        X.loc[m, 'price'] = (X.loc[m, 'total_spent']",
        "                             / X.loc[m, 'quantity'])",
        "        return X"], title="src/preprocessing.py", size=12)
    code(s, 7.05, 4.35, 5.7, 2.5, [
        "class CatalogImputer:  # katalog eğitimde öğrenilir",
        "    def fit(self, X):",
        "        d = X.dropna(subset=['item', 'price'])",
        "        self.key_to_item_ = d.groupby(",
        "            ['category', 'price'])['item'].first()",
        "    def transform(self, X):  # eksik item'ı bul",
        "        ..."], title="src/preprocessing.py", size=12)

    # ---------------------------------------------------------------- 23. Neden medyan değil
    s = D.slide("Veri temizleme · yöntem karşılaştırması", "Medyanla doldurma sahte bir tepe yaratırdı", "Duyuru 11.11")
    pic(s, FIG / SECTION / "price_repair_vs_median.png", 0.6, 1.5, 7.6, 3.25)
    guide(s, 0.6, 4.9, 7.6, 1.95, [("X ekseni", "birim fiyat"), ("Y ekseni", "kayıt sayısı (gri = orijinal, renkli = doldurulan 609 değer)"),
                                   ("Sonuç", "onarım 609 değeri gerçek fiyatlara dağıtıyor; medyan hepsini 23.0'a yığıp sahte bir tepe oluşturuyor")])
    order = ["repair", "iterative", "median", "mean", "group_median", "knn", "mode", "constant"]
    names = {"repair": "Hesapla onarım", "iterative": "Iterative", "median": "Medyan", "mean": "Ortalama",
             "group_median": "Grup medyanı", "knn": "KNN", "mode": "Mod", "constant": "Sabit değer"}
    ii = imp.set_index("yöntem").loc[order]
    chart_bar(s, 8.5, 1.5, 4.25, 4.6, [names[k] for k in order], [("MAE", ii["MAE (eksik 609 fiyat)"].values)],
              horizontal=True, point_colors=[TH[3][0]] + [GRAY] * 7, fmt="0.0", gap=40, size=11, label_size=11,
              val_title="Ortalama mutlak hata (fiyat)")
    text(s, 8.5, 6.2, 4.25, 0.65, "8 doldurma yöntemi, aynı 609 fiyat üzerinde: istatistiksel yöntemlerin hatası ≈ 9.4, onarımın 0.",
         size=12, color=MUTED)

    # ---------------------------------------------------------------- 24. Eksik → 0
    s = D.slide("Her yöntemin etkisi · eksik değer", f"Eksik hücre sayısı {tr(N['miss_total'])}'dan 0'a indi", "Duyuru 11.11")
    steps_ = ["Ham veri", "Fiyat onarımı\n(total ÷ qty)", "Ürün kataloğu", f"{tr(n_dropped)} kayıt silme", "İndirim\n'Unknown'"]
    vals = [int(a[0]), miss_after_price, miss_after_item, miss_after_drop, 0]
    chart_bar(s, 0.6, 1.5, 7.7, 4.15, [x.replace("\n", " ") for x in steps_], [("Eksik hücre", vals)],
              point_colors=[TH[4][1], TH[4][0], TH[4][0], TH[4][0], GOOD], fmt="#,##0", tick_fmt="#,##0", gap=45,
              cat_title="Temizlik adımı (sırayla)", val_title="Kalan eksik hücre")
    guide(s, 0.6, 5.75, 7.7, 1.1, [("X ekseni", "temizlik adımları, uygulanma sırasıyla"), ("Y ekseni", "o adımdan sonra veri setinde kalan eksik hücre sayısı")])
    rows = [["Kolon", "Önce", "Sonra", "Nasıl?"],
            ["item", tr(m["item"]), "0", "katalog"],
            ["price", tr(m["price"]), "0", "total ÷ quantity"],
            ["quantity", tr(m["quantity"]), "0", "satır silme"],
            ["total_spent", tr(m["total_spent"]), "0", "satır silme"],
            ["discount", tr(m["discount"]), "0", "'Unknown'"],
            ["Toplam", tr(N["miss_total"]), "0", ""]]
    fills = {(i, 2): "D9F2E6" for i in range(1, 7)}
    table(s, 8.65, 1.55, 4.1, rows, [1.2, 0.8, 0.7, 1.4], row_h=0.44, size=13, align=["l", "r", "r", "l"],
          fills=fills, colors={(i, 2): GOOD for i in range(1, 7)}, bold_cols=(0, 2))
    stat(s, 8.65, 4.85, 4.1, 2.0, "0", f"eksik hücre · {tr(int(a[0]) - miss_after_item)} değer hesapla geri kazanıldı",
         color=GOOD, vsize=48, lsize=13)

    # ---------------------------------------------------------------- 25. Bütünleştirme
    s = D.slide("Veri bütünleştirme", "Yıldız şema: ürün kataloğu ve takvim ile 11 → 24 özellik", "Duyuru 11.10")
    b = box(s, 4.85, 2.3, 3.6, 2.2, fill=NAVY)
    label_in(b, ["fact_transactions", f"{tr(n_model)} işlem", "customer · item · date · price · quantity · total"], size=17)
    b = box(s, 0.6, 1.9, 3.5, 3.0, fill=SOFT, line=BLUE)
    label_in(b, ["dim_product_catalog", "200 ürün", "item · category · item_no", "department · price"], size=16, color=INK)
    b = box(s, 9.2, 1.9, 3.55, 3.0, fill=SOFT, line=BLUE)
    label_in(b, ["dim_calendar", "1.114 gün", "date · year · quarter · month", "dayofweek · is_weekend"], size=16, color=INK)
    arrow(s, 4.83, 3.4, 4.12, 3.4, color=BLUE, width=2)
    arrow(s, 8.47, 3.4, 9.18, 3.4, color=BLUE, width=2)
    text(s, 4.12, 3.05, 0.71, 0.3, "item", size=12, color=BLUE, align="c", bold=True)
    text(s, 8.47, 3.05, 0.71, 0.3, "date", size=12, color=BLUE, align="c", bold=True)
    mem0, mem1 = audit["bellek (MB)"].iloc[0], audit["bellek (MB)"].iloc[-1]
    for i, (v, l) in enumerate([("0", "çelişki: fiyat, kategori, ürün kodu"), ("11 → 24", "özellik (bütünleştirme + özellik üretme)"),
                                (f"{mem0:.2f} → {mem1:.2f} MB", "bellek (kategori / int8 tipleri, kayıpsız)")]):
        stat(s, 0.6 + i * 4.1, 5.25, 3.9, 1.55, v, l, color=BLUE, vsize=26)

    # ---------------------------------------------------------------- 26. Aykırı değerler
    s = D.slide("Aykırı değer analizi", "Aykırı değerler gerçek: hepsi 41 × 10 = 410 tutarlı sepet", "Duyuru 11.11")
    meth = ["IQR:total_spent", "Z:total_spent", "ModZ:total_spent", "DBSCAN", "KMeans-uzaklık (%1)", "LOF (%1)"]
    mlab = ["IQR (1.5×)", "Z-skor (|z|>3)", "Modified Z", "DBSCAN", "K-Means uzaklığı", "LOF"]
    cnt = outl.loc[meth, "aykırı sayısı"].astype(int).values
    chart_bar(s, 0.6, 1.5, 6.7, 3.9, mlab, [("Aykırı", cnt)], horizontal=True,
              point_colors=[TH[5][0] if v else GRAY for v in cnt], fmt="0", gap=45,
              val_title="İşaretlenen kayıt sayısı")
    guide(s, 0.6, 5.5, 6.7, 1.35, [("X ekseni", f"aykırı bulunan kayıt sayısı (3 sayısal alanı dolu {tr(N['complete_numeric'])} kayıt)"),
                                   ("Y ekseni", "aykırı değer tespit yöntemi")])
    pic(s, FIG / "02_visualization" / "boxplots.png", 7.65, 1.45, 5.1, 2.2, crop=(0.66, 0.08, 1.0, 1.0))
    box(s, 7.65, 3.85, 5.1, 3.0, fill=SOFT)
    text(s, 7.85, 4.0, 4.7, 2.75, ["**Karar: silinmedi.**",
                                   "410 = en pahalı ürün (41) × en çok adet (10): iş kuralına uygun.",
                                   "Z-skor ve Modified Z hiçbirini aykırı saymıyor; IQR çarpık dağılımda üst kuyruğu işaretliyor.",
                                   "Silmek, cironun yarısını taşıyan Pahalı–çok segmentini bozardı.",
                                   f"Sayılar: kutu grafiği tutarı bilinen {tr(N['n_total_known'])} kayıtta {N['iqr_total']}; "
                                   f"yöntem karşılaştırması 3 alanı dolu {tr(N['complete_numeric'])} kayıtta."],
         size=13, color=INK, accent=NAVY, after=6)

    # ---------------------------------------------------------------- 27. Normalizasyon
    s = D.slide("Normalizasyon", "Normalizasyon dağılımın şeklini korur, ölçeği eşitler", "Duyuru 11.11")
    pic(s, FIG / SECTION / "normalization_total.png", 0.6, 1.5, 6.6, 4.25)
    text(s, 0.6, 5.85, 6.6, 1.0, "Dört grafikte de X ekseni sepet tutarının dönüştürülmüş değeri, Y ekseni kayıt sayısı: "
         "histogramların şekli aynı, yalnız eksen aralığı değişiyor.", size=12, color=MUTED)
    sc = scl.set_index("yöntem")
    sc_order = ["Ölçeksiz", "Decimal scaling", "Min-Max", "MAD standardizasyonu", "Z-Score"]
    chart_bar(s, 7.5, 1.5, 5.25, 3.7, ["Ölçeksiz", "Decimal", "Min-Max", "MAD", "Z-Score"],
              [("Silhouette", sc.loc[sc_order, "Silhouette (test)"].values)],
              point_colors=[TH[0][1], GRAY, GRAY, GRAY, TH[0][0]], fmt="0.000", vmin=0, vmax=0.5, gap=45,
              cat_title="Ölçekleme yöntemi", val_title="Silhouette (test)")
    guide(s, 7.5, 5.3, 5.25, 1.55, [("Sonuç", f"ölçeksiz {sc.loc['Ölçeksiz', 'Silhouette (test)']:.3f} → Z-Score {sc.loc['Z-Score', 'Silhouette (test)']:.3f}. "
                                              "Min-Max, Z-Score ve MAD eşdeğer (fark < 0.002); Decimal ölçek farkını gidermiyor.")])

    # ---------------------------------------------------------------- 28. Dönüşüm + ayrıklaştırma
    s = D.slide("Dönüştürme, ayrıklaştırma ve düzleştirme", "Log dönüşümü ve binning denendi: bilgi kaybettirdi",
                "Duyuru 11.11")
    pic(s, FIG / "07_transformation" / "discretization_methods.png", 0.6, 1.5, 5.6, 4.45)
    text(s, 0.6, 6.0, 5.6, 0.85, "X ekseni: sepet tutarı · gri histogram = dağılım · mavi çizgiler = her yöntemin aralık sınırları "
         "(eşit genişlik, eşit frekans, Freedman-Diaconis, k-means, karar ağacı).", size=12, color=MUTED)
    tt = tb_.set_index("yöntem")
    tlabels = ["Ham ölçek (Deney II)", "Log dönüşümü", "Log + fazlalık çıkarma", "Eşit genişlik (5)",
               "Eşit frekans + ortalama", "Eşit frekans + medyan", "Eşit frekans + sınır", "K-means binning"]
    tv = tt["Silhouette (test)"].values
    chart_bar(s, 6.55, 1.5, 6.2, 3.9, tlabels, [("Silhouette", tv)], horizontal=True,
              point_colors=[TH[1][0]] + [GRAY] * (len(tv) - 1), fmt="0.000", vmin=0, vmax=0.5, gap=35, size=11,
              val_title="Silhouette (test)")
    guide(s, 6.55, 5.5, 6.2, 1.35, [("Sonuç", "her dönüşüm ham ölçekten kötü: binning fiyat ve adedi kaba seviyelere indiriyor, "
                                              "GMM bu seviyeleri ayrı yoğunluklar sanıyor. Bu yüzden Deney II'de kullanılmadı.")])

    # ---------------------------------------------------------------- 29. İndirgeme + PCA
    s = D.slide("Veri indirgeme, özellik seçimi ve PCA", "3 özellik yeterli: PCA ek kazanç sağlamıyor", "Duyuru 11.11")
    pv = F["pca_var"] * 100
    chart_bar(s, 0.6, 1.5, 4.3, 3.6, ["PC1", "PC2", "PC3"], [("Açıklanan varyans", pv)],
              point_colors=[TH[2][0], TH[2][0], GRAY], fmt='0.0"%"', tick_fmt='0"%"', vmin=0, vmax=100, gap=50,
              cat_title="Temel bileşen", val_title="Açıklanan varyans (%)")
    guide(s, 0.6, 5.2, 4.3, 1.65, [("Sonuç", f"PC3 yalnızca %{pv[2]:.1f}: tutar ≈ fiyat × adet olduğu için 3. boyut neredeyse fazlalık")])
    fsv = fs.set_index("yöntem")
    rows = [["Özellik seçimi", "Boyut", "Silhouette"]]
    for k in ["Tüm özellikler (seçim yok)", "Filtre (alakasızlık + fazlalık)", "İleri seçim (forward)", "Geri eleme (backward)", "Deney II seçimi"]:
        rows.append([k.replace(" (seçim yok)", "").replace(" (alakasızlık + fazlalık)", ""), str(int(fsv.loc[k, "boyut"])),
                     f"{fsv.loc[k, 'Silhouette (test)']:.3f}"])
    table(s, 5.25, 1.55, 3.95, rows, [2.2, 0.75, 1.0], row_h=0.48, size=12, align=["l", "r", "r"],
          fills={(5, 0): "E6F0FC", (5, 1): "E6F0FC", (5, 2): "E6F0FC"})
    text(s, 5.25, 4.6, 3.95, 0.9, "Daha çok özellik ≠ daha iyi: bağlam özellikleri eklendikçe silhouette negatife düşüyor.",
         size=12, color=MUTED)
    rd = red.set_index("yöntem")
    text(s, 9.55, 1.55, 3.2, 0.35, "Veri indirgeme (Modül 8)", size=15, bold=True)
    text(s, 9.55, 2.0, 3.2, 3.0, ["Örnekleme: SRSWOR, SRSWR, tabakalı, küme",
                                  "Veri küpü: roll-up / drill-down",
                                  "Histogram ve kümeleme tabanlı indirgeme",
                                  "Regresyon ve log-lineer model",
                                  "Haar dalgacık dönüşümü (DWT, elle)",
                                  "Kayıpsız sıkıştırma"], size=13, bullet=True, after=4)
    stat(s, 9.55, 5.2, 3.2, 1.65, f"{rd.loc['Tabakalı (kategori) %25', 'Silhouette (test)']:.3f}",
         f"%25 tabakalı örnekle eğitim (tüm veri: {rd.iloc[0]['Silhouette (test)']:.3f})", color=BLUE, vsize=26, lsize=12)

    # ---------------------------------------------------------------- 30. Ablasyon
    s = D.slide("Her yöntemin model üzerindeki etkisi", "Kümülatif ablasyon: asıl sıçrama özellik seçiminde", "Duyuru 11.11")
    short = ["1 Ham veri\n(Deney I)", "2 + Temizleme", "3 + One-hot\n+ Z-score", "4 + Gereksiz\nçıkarma",
             "5 + Özellik seçimi\n(Deney II)", "6 + PCA"]
    chart_bar(s, 0.6, 1.5, 8.2, 5.35, [x.replace("\n", " ") for x in short],
              [("Silhouette (test)", abl["Silhouette (test)"].values), ("η² sepet tutarı (test)", abl["η² (test)"].values)],
              colors=list(TH[3]), fmt="0.00", vmin=-0.1, vmax=1.0, legend=True, gap=60, overlap=-5, size=11, label_size=10,
              cat_title="Kümülatif ön işleme adımı (her adım öncekilere eklenir)", val_title="Değer (yüksek = iyi)")
    notes = [("Adım 2", f"temizlik −1 kodlarını kaldırdı: eksik fiyat segmenti kayboldu (NMI {abl.iloc[0]['maks. bağlam NMI (test)']:.2f} → {abl.iloc[1]['maks. bağlam NMI (test)']:.3f})"),
             ("Adım 3", f"one-hot + Z-score silhouette'i {abl.iloc[2]['Silhouette (test)']:.3f}'e düşürdü: GMM 0/1 sıçramalarını segment sandı"),
             ("Adım 5", f"yalnız fiyat, adet, tutar: silhouette {abl.iloc[4]['Silhouette (test)']:.3f}, η² {abl.iloc[4]['η² (test)']:.2f}"),
             ("Adım 6", f"PCA {abl.iloc[5]['Silhouette (test)'] - abl.iloc[4]['Silhouette (test)']:+.3f}: anlamlı kazanç yok, kullanılmadı")]
    for i, (h, d_) in enumerate(notes):
        yy = 1.55 + i * 1.33
        box(s, 9.1, yy, 3.65, 1.2, fill=SOFT)
        text(s, 9.28, yy + 0.1, 3.3, 0.3, h, size=14, bold=True, color=NAVY)
        text(s, 9.28, yy + 0.42, 3.3, 0.75, d_, size=12, color=INK, line=0.95)

    # ---------------------------------------------------------------- 31. Deney II
    s = D.slide("Deney II · ön işleme sonrası", "Dört net sepet segmenti: fiyat × adet", "Duyuru 11.12")
    pic(s, FIG / "09_experiments" / "segments_price_quantity.png", 0.6, 1.4, 6.4, 4.05, crop=(0.49, 0.07, 1.0, 1.0))
    guide(s, 0.6, 5.5, 6.4, 1.35, [("X ekseni", "birim fiyat"), ("Y ekseni", "adet (alttan üste 1 → 10)"),
                                   ("Renk", "GMM'in atadığı segment (test seti, küçük jitter)"),
                                   ("Sonuç", "düzlem dört köşeye ayrılıyor; ortadaki iki segmentin tutarı aynı (~107) ama davranışı farklı")],
          size=12)
    for i, r in enumerate(seg.itertuples(index=False)):
        yy = 1.5 + i * 1.08
        box(s, 7.3, yy, 5.45, 0.95, fill=SOFT)
        circle(s, 7.45, yy + 0.27, 0.4, "", fill=SEG_COLORS[int(r[0])])
        text(s, 8.05, yy + 0.1, 2.9, 0.35, r[10], size=15, bold=True)
        text(s, 8.05, yy + 0.5, 2.9, 0.35, f"ort. fiyat {r[3]:.1f} · ort. adet {r[4]:.1f}", size=12, color=MUTED)
        text(s, 10.9, yy + 0.08, 1.75, 0.45, f"{r[5]:.0f}", size=20, bold=True, color=NAVY, align="r")
        text(s, 10.9, yy + 0.53, 1.75, 0.35, "ort. sepet tutarı", size=11, color=MUTED, align="r")
    for i, (v, l) in enumerate([(tr(sil2, 3), "Silhouette"), (tr(e2["Davies-Bouldin (referans)"], 2), "Davies-Bouldin"),
                                (tr(e2["η² sepet tutarı"], 2), "η² (tutar)")]):
        stat(s, 7.3 + i * 1.86, 5.85, 1.73, 1.0, v, l, color=BLUE, vsize=20, lsize=11)

    # ---------------------------------------------------------------- 32. Segment profili
    s = D.slide("Deney II · segmentlerin iş anlamı", f"{top['segment adı']}: sepetlerin %{top['pay %']:.1f}'i, cironun %{top['ciro payı %']:.0f}'si",
                "Duyuru 11.12")
    chart_bar(s, 0.6, 1.5, 7.6, 4.25, list(seg["segment adı"]), [("Sepet payı (%)", seg["pay %"].values), ("Ciro payı (%)", seg["ciro payı %"].values)],
              colors=["A9B4C2", TH[4][0]], fmt="0.0", vmin=0, vmax=60, legend=True, gap=70, overlap=-10,
              cat_title="Sepet segmenti (ort. tutara göre sıralı)", val_title="Pay (%)")
    guide(s, 0.6, 5.85, 7.6, 1.0, [("Sonuç", "sepet sayıları dengeli (%21–28), ciro ise tek segmentte toplanıyor")])
    tips = [("Ucuz ürün – az adet", "en küçük sepetler: sepet büyütme / paket kampanyası"),
            ("Ucuz ürün – çok adet", "toplu alım: hacim indirimi"),
            ("Pahalı ürün – az adet", "seçici alıcı: tamamlayıcı ürün önerisi"),
            ("Pahalı ürün – çok adet", "cironun yarısı: sadakat ve stok önceliği")]
    for i, (h, d_) in enumerate(tips):
        sid = int(seg.loc[seg["segment adı"] == h, "segment"].iloc[0])
        yy = 1.55 + i * 1.33
        box(s, 8.6, yy, 4.15, 1.2, fill=SOFT)
        circle(s, 8.75, yy + 0.15, 0.3, "", fill=SEG_COLORS[sid])
        text(s, 9.2, yy + 0.12, 3.45, 0.35, h, size=14, bold=True)
        text(s, 9.2, yy + 0.5, 3.45, 0.65, d_, size=13, color=INK, line=0.95)

    # ---------------------------------------------------------------- Başarı: başta / sonda
    s = D.slide("Model başarısı · başta ve sonda", f"Doğru segmente yerleşen sepet: %{acc1:.0f} → %{acc2:.0f}", "Duyuru 11.13")
    box(s, 0.6, 1.45, 12.15, 0.62, fill=SOFT)
    text(s, 0.8, 1.5, 11.8, 0.52, "Kümelemede gerçek etiket yok → klasik **accuracy** hesaplanamaz. Karşılığı: silhouette > 0 olan sepet oranı "
         "(sepet kendi segmentine, en yakın diğer segmentten **daha yakın** = doğru yerde).", size=13, color=INK, accent=NAVY, anchor="m")
    kp = [("Doğru yerleşen sepet", f"%{acc1:.1f}", f"%{acc2:.1f}", "↑"),
          ("Silhouette", tr(sil1, 3), tr(sil2, 3), "↑"),
          ("Davies-Bouldin", tr(e1["Davies-Bouldin (referans)"], 2), tr(e2["Davies-Bouldin (referans)"], 2), "↓"),
          ("Tutar varyansının açıklanan payı (η²)", f"%{e1['η² sepet tutarı'] * 100:.0f}", f"%{e2['η² sepet tutarı'] * 100:.0f}", "↑")]
    for i, (lab, v1, v2, d_) in enumerate(kp):
        yy = 2.27 + i * 1.12
        box(s, 0.6, yy, 5.55, 1.0, fill=WHITE, line=LINE)
        text(s, 0.78, yy + 0.08, 5.2, 0.3, f"{lab}  ({d_} iyi)", size=12, bold=True, color=MUTED)
        text(s, 0.78, yy + 0.4, 1.9, 0.5, v1, size=24, bold=True, color=TH[4][1], align="c")
        arrow(s, 2.8, yy + 0.66, 3.7, yy + 0.66, color=MUTED, width=2)
        text(s, 3.85, yy + 0.4, 2.1, 0.5, v2, size=24, bold=True, color=TH[4][0], align="c")
    text(s, 0.78, 6.75, 5.4, 0.25, "kehribar = başta (Deney I, ham veri) · okyanus mavisi = sonda (Deney II)", size=11, color=MUTED)
    short2 = ["1 Ham", "2 Temizlik", "3 One-hot\n+ Z", "4 Gereksiz\nçıkarma", "5 Özellik\nseçimi", "6 PCA"]
    chart_bar(s, 6.45, 2.2, 6.3, 3.55, [x.replace("\n", " ") for x in short2], [("Doğru yerleşen sepet (%)", acc["doğru yerleşen sepet %"].values)],
              point_colors=[TH[4][1], GRAY, BAD, GRAY, TH[4][0], GRAY], fmt='0"%"', tick_fmt='0"%"', vmin=0, vmax=100, gap=45, size=11,
              cat_title="Kümülatif ön işleme adımı", val_title="Doğru yerleşen sepet (%)")
    verdict(s, 6.45, 5.9, 6.3, 0.95, f"Başta sepetlerin %{100 - acc1:.0f}'i yanlış segmentteydi, sonda yalnız %{100 - acc2:.0f}'i. "
            f"One-hot adımında oran %{acc['doğru yerleşen sepet %'].iloc[2]:.0f}'e düştü; **sıçramayı özellik seçimi** yaptı.", size=12)

    # ---------------------------------------------------------------- 33. Karşılaştırma tablosu
    s = D.slide("İki deneyin karşılaştırılması · 1", "Deney I vs Deney II: tüm ölçütlerde iyileşme", "Duyuru 11.13")
    show = [("Silhouette (referans)", "Silhouette", "↑", 3), ("Davies-Bouldin (referans)", "Davies-Bouldin", "↓", 3),
            ("Calinski-Harabasz (referans)", "Calinski-Harabasz", "↑", 0), ("η² sepet tutarı", "η² (tutar varyansı)", "↑", 3),
            ("maks. bağlam NMI", "Maks. bağlam NMI", "↓", 3), ("en küçük segment payı", "En küçük segment payı", "↑", 3),
            ("eğitim süresi (sn)", "Eğitim süresi (sn)", "↓", 2), ("özellik sayısı", "Özellik sayısı", "", 0)]
    full = T("09_experiments", "exp1_vs_exp2_full", index_col=0)
    rows = [["Ölçüt", "İyi yön", "Deney I", "Deney II"]]
    fills, colors = {}, {}
    for i, (k, lab, d_, dec) in enumerate(show, start=1):
        rows.append([lab, d_, tr(e1[k], dec), tr(e2[k], dec)])
        if d_:
            fills[(i, 3)] = "E6F0FC"
    w1, w2 = (float(v) for v in full.loc["WCSS (referans)"].iloc[:2])
    rows.insert(4, ["WCSS (referans uzay)", "↓", tr(w1), tr(w2)])
    fills = {(i, 3): "E6F0FC" for i in range(1, 9)}
    table(s, 0.6, 1.6, 6.5, rows, [2.6, 0.8, 1.5, 1.6], row_h=0.48, size=13, align=["l", "c", "r", "r"],
          fills=fills, colors={(i, 2): TH[2][1] for i in range(1, 10)} | {(i, 3): TH[2][0] for i in range(1, 10)}, bold_cols=(3,))
    text(s, 0.6, 6.5, 6.5, 0.4, "Tüm ölçütler aynı test seti (2.395 sepet) ve aynı referans uzayda hesaplandı.", size=12, color=MUTED)
    cats = ["Silhouette", "η² (tutar)", "En küçük segment", "Maks. bağlam NMI"]
    keys = ["Silhouette (referans)", "η² sepet tutarı", "en küçük segment payı", "maks. bağlam NMI"]
    chart_bar(s, 7.4, 1.5, 5.35, 4.3, cats, [("Deney I", [e1[k] for k in keys]), ("Deney II", [e2[k] for k in keys])],
              colors=[TH[2][1], TH[2][0]], fmt="0.00", vmin=0, vmax=1, legend=True, gap=60, overlap=-10, size=11,
              cat_title="Ölçüt (0–1 ölçekli olanlar)", val_title="Değer")
    guide(s, 7.4, 5.9, 5.35, 0.95, [("Sonuç", "ilk üç ölçütte yüksek iyi, NMI'da düşük iyi: dördünde de Deney II kazanıyor")])

    # ---------------------------------------------------------------- 34. Görsel karşılaştırma
    s = D.slide("İki deneyin karşılaştırılması · 2", "Aynı model, aynı test seti: ham veride segmentler iç içe", "Duyuru 11.13")
    pic(s, FIG / "09_experiments" / "segments_price_quantity.png", 0.6, 1.45, 12.13, 4.4, crop=(0, 0.06, 1.0, 1.0))
    guide(s, 0.6, 5.95, 12.13, 0.9, [("X ekseni", "birim fiyat · **Y ekseni:** adet · renk = atanan segment"),
                                     ("Sonuç", "Deney I'de segmentler fiyat-adet uzayında karışık (−1 kodu ve tarih yönlendiriyor); Deney II'de dört bölge net ayrılıyor")],
          size=12)

    # ---------------------------------------------------------------- 35. Silhouette
    s = D.slide("İki deneyin karşılaştırılması · 3", "Silhouette: Deney II'de negatif değerli sepet neredeyse yok", "Duyuru 11.13")
    pic(s, FIG / "09_experiments" / "silhouette_plots.png", 0.6, 1.45, 8.3, 5.4)
    guide(s, 9.2, 1.55, 3.55, 5.3, [("X ekseni", "silhouette katsayısı: +1 = sepet kendi segmentine çok yakın, 0 = sınırda, negatif = yanlış segmentte"),
                                    ("Y ekseni", "test sepetleri, segmente ve değere göre sıralı; her renkli blok bir segment"),
                                    ("Kesikli çizgi", "ortalama silhouette"),
                                    ("Sonuç", f"Deney I'de segment 0 tamamen negatif (−1 kodlu sepetler); Deney II'de bloklar geniş ve pozitif")],
          size=13)

    # ---------------------------------------------------------------- 36. Veri kalitesi önce/sonra
    s = D.slide("Veri kalitesi karşılaştırması", "Veri kalitesi: ön işleme öncesi ve sonrası (eğitim seti)", "Duyuru 8")
    rows = [["Kriter", "Önce (Deney I)", "Sonra (Deney II)", "Değişikliğin nedeni"]]
    for k, r in dq.iterrows():
        v0, v1 = r.iloc[0], r.iloc[1]
        f0 = f"{v0:.2f}" if "MB" in k else tr(v0)
        f1 = f"{v1:.2f}" if "MB" in k else tr(v1)
        rows.append([k, f0, f1, r.iloc[2]])
    table(s, 0.6, 1.6, 12.13, rows, [2.3, 1.35, 1.45, 7.0], row_h=0.62, size=12, align=["l", "r", "r", "l"],
          bold_cols=(0,), fills={(i, 2): "E6F0FC" for i in range(1, len(rows))})
    text(s, 0.6, 6.7, 12.13, 0.3, "Kayıt sayısının ve özellik sayısının azalması tek başına başarı değildir: etki, model ölçütleriyle birlikte değerlendirildi.",
         size=12, color=MUTED)

    # ---------------------------------------------------------------- 37. Ek deneyler 1: K
    s = D.slide("Gerçekleştirilen ek deneyler · 1", "K = 4: BIC dirseği ve en yüksek silhouette",
                "Duyuru 11.14")
    kk = ksel.copy()
    chart_line(s, 0.6, 1.5, 6.0, 3.9, kk["K"].astype(str), kk["BIC"].values, "BIC", color=TH[1][0], hcolor=TH[1][1],
               cat_title="Segment sayısı (K)", val_title="BIC (düşük = iyi)", fmt="#,##0", highlight=3)
    k2 = kk.dropna(subset=["Silhouette (doğrulama)"])
    chart_line(s, 6.75, 1.5, 6.0, 3.9, k2["K"].astype(str), k2["Silhouette (doğrulama)"].values, "Silhouette", color=TH[0][0], hcolor=TH[0][1],
               cat_title="Segment sayısı (K)", val_title="Silhouette (doğrulama)", fmt="0.000", highlight=2, vmin=0.3, vmax=0.43)
    guide(s, 0.6, 5.5, 6.0, 1.35, [("Sonuç", "BIC K arttıkça düşmeye devam ediyor ama K = 4'ten sonra kazanç küçülüyor (dirsek)")])
    guide(s, 6.75, 5.5, 6.0, 1.35, [("Sonuç", f"doğrulama silhouette'i K = 4'te en yüksek ({k2['Silhouette (doğrulama)'].max():.3f}); "
                                              "kovaryans tipi denemesinde full ≈ tied > diag")])

    # ---------------------------------------------------------------- 38. Ek deneyler 2
    s = D.slide("Gerçekleştirilen ek deneyler · 2", "Stabilite, örnekleme ve müşteri düzeyi segmentasyon", "Duyuru 11.14")
    cards = [("Bootstrap stabilitesi", f"{boot.loc['Deney I', 'ortalama ARI']:.2f} → {boot.loc['Deney II', 'ortalama ARI']:.2f}",
              f"ortalama ARI (std {boot.loc['Deney I', 'std']:.2f} → {boot.loc['Deney II', 'std']:.2f}). Farklı örneklerle eğitilen "
              "Deney II modelleri neredeyse aynı segmentleri buluyor."),
             ("Örneklemle eğitim", f"{rd.loc['Tabakalı (kategori) %25', 'ARI (tüm veri modeliyle)']:.2f} ARI",
              f"verinin %25'i (tabakalı) ile tüm veri modeliyle aynı segmentler; 100 k-means prototipiyle ARI yalnız {rd.iloc[-1]['ARI (tüm veri modeliyle)']:.2f} (prototip, yoğunluk bilgisi taşımaz)."),
             ("Müşteri segmentasyonu", "K = 2",
              "25 müşteri, RFM + segment payları → PCA (2B) → GMM. BIC K = 2 seçti ama ikinci grup tek müşteri (CUST_24): segment değil, aykırı değer."),
             ("Kovaryans tipi", f"{cov.set_index('deney').loc['full'].iloc[1]:.3f}",
              f"full kovaryans doğrulama silhouette'i; diag {cov.set_index('deney').loc['diag'].iloc[1]:.3f}. Eğik elips şekli gerekli.")]
    for i, (h, v, d_) in enumerate(cards):
        r, c = divmod(i, 2)
        xx, yy = 0.6 + c * 6.15, 1.55 + r * 2.7
        box(s, xx, yy, 5.95, 2.5, fill=SOFT)
        text(s, xx + 0.25, yy + 0.18, 5.45, 0.35, h, size=16, bold=True)
        text(s, xx + 0.25, yy + 0.6, 5.45, 0.65, v, size=30, bold=True, color=BLUE)
        text(s, xx + 0.25, yy + 1.35, 5.45, 1.05, d_, size=13, color=INK, line=0.98)

    # ---------------------------------------------------------------- 39. Kaynak kod 1
    s = D.slide("Kaynak kodlarının önemli bölümleri · 1", "Kod yapısı: her modül tek başına çalışır", "Duyuru 11.15")
    code(s, 0.6, 1.5, 5.6, 5.35, [
        "data mining/",
        "├─ main.py               # tüm hattı çalıştırır",
        "├─ requirements.txt",
        "├─ data/raw/             # orijinal CSV",
        "├─ data/processed/       # temiz veri + split",
        "├─ src/",
        "│  ├─ config.py          # yollar, GMM parametreleri",
        "│  ├─ preprocessing.py   # sklearn transformer'lar",
        "│  ├─ modeling.py        # split, pipeline, ölçütler",
        "│  ├─ experiments.py     # Deney I, II, ek deneyler",
        "│  └─ ... 8 analiz modülü",
        "└─ outputs/              # grafik, tablo, rapor"], title="proje yapısı", size=12)
    libs = [("pandas", "veri okuma, temizlik, gruplama"), ("numpy", "uzaklık formülleri, matris işlemleri"),
            ("scipy", "istatistiksel testler (Shapiro, Kruskal, ki-kare)"),
            ("scikit-learn", "GaussianMixture, Pipeline, ölçekleyiciler, ölçütler"),
            ("matplotlib", "tüm grafikler (ileri görseller dahil)"), ("python-pptx", "bu sunum (sayılar tablolardan okunur)")]
    text(s, 6.55, 1.55, 6.2, 0.35, "Kullanılan kütüphaneler ve görevleri", size=16, bold=True)
    for i, (lib, d_) in enumerate(libs):
        yy = 2.05 + i * 0.6
        b = box(s, 6.55, yy, 1.75, 0.46, fill=NAVY, radius=0.3)
        label_in(b, lib, size=12, font=MONO)
        text(s, 8.5, yy + 0.08, 4.25, 0.35, d_, size=13)
    box(s, 6.55, 5.75, 6.2, 1.1, fill=SOFT)
    text(s, 6.75, 5.85, 5.8, 0.9, ["**Tasarım ilkesi:** her ön işleme adımı fit / transform ayrımı olan bir sklearn transformer'dır; "
                                   "böylece test verisinden hiçbir bilgi öğrenilmez."], size=13, color=INK, accent=NAVY)

    # ---------------------------------------------------------------- 40. Kaynak kod 2
    s = D.slide("Kaynak kodlarının önemli bölümleri · 2", "Deney II hattı ve değerlendirme", "Duyuru 11.15")
    code(s, 0.6, 1.5, 6.3, 5.35, [
        "def build_exp2(config=None):",
        "    steps = [",
        "        ('impute_price', AmountPriceRepairer()),",
        "        ('catalog', CatalogImputer()),",
        "        ('discount', DiscountImputer('unknown')),",
        "        ('features', FeatureGenerator()),",
        "        ('select_encode_scale', ColumnTransformer(",
        "            [('num', StandardScaler(),",
        "              ['price', 'quantity', 'total_spent'])],",
        "            remainder='drop')),   # özellik seçimi",
        "        ('gmm', GaussianMixture(**GMM_PARAMS)),",
        "    ]",
        "    return Pipeline(steps)"], title="src/modeling.py", size=12)
    code(s, 7.15, 1.5, 5.6, 3.3, [
        "pipe.fit(train)                  # yalnız eğitim",
        "labels = pipe.predict(test)",
        "Z = ref.transform(test)          # ortak uzay",
        "silhouette_score(Z, labels)",
        "davies_bouldin_score(Z, labels)",
        "calinski_harabasz_score(Z, labels)",
        "eta_squared(test.total_spent, labels)"], title="src/modeling.py · evaluate()", size=12)
    box(s, 7.15, 5.0, 5.6, 1.85, fill=SOFT)
    text(s, 7.35, 5.12, 5.2, 1.65, ["Deney I aynı fonksiyonla değerlendirilir; tek fark hattın başı:",
                                    "**Pipeline([MinimalEncoder(), GaussianMixture(**GMM_PARAMS)])**"],
         size=13, color=INK, accent=NAVY, after=6)

    # ---------------------------------------------------------------- 41. Sonuçlar
    s = D.slide(dark=True)
    text(s, 0.7, 0.55, 11, 0.35, "SONUÇLAR VE DEĞERLENDİRME", size=13, color="F7A072", bold=True)
    text(s, 0.7, 0.9, 11.5, 0.8, "Ön işleme, GMM'nin neyi öğrendiğini değiştirdi", size=34, color=WHITE, bold=True, font=HEAD)
    res = [(f"%{acc1:.0f} → %{acc2:.0f}", f"Doğru segmente yerleşen sepet oranı (silhouette {sil1:.3f} → {sil2:.3f}): model veri hatası (−1 kodu) yerine gerçek sepet davranışını öğrendi."),
           (f"{tr(N['miss_total'])} → 0", f"Eksik hücre sıfırlandı: {tr(int(a[0]) - miss_after_item)} değer hesapla geri kazanıldı, yalnız {tr(n_dropped)} kayıt silindi."),
           (f"%{top['pay %']:.0f} → %{top['ciro payı %']:.0f}", "Pahalı ürün – çok adet sepetleri sepetlerin dörtte biri, cironun yarısı."),
           ("Her yöntem iyi değil", "Log, binning, one-hot ve tek başına normalizasyon sonucu kötüleştirdi: yöntem veri yapısına göre seçilmeli.")]
    for i, (v, d_) in enumerate(res):
        yy = 2.0 + i * 1.12
        text(s, 0.7, yy, 4.0, 0.8, v, size=30, bold=True, color="5AA2F0" if i < 3 else "F7A072", anchor="m")
        text(s, 4.9, yy + 0.05, 7.8, 0.8, d_, size=16, color=WHITE, anchor="m")
    box(s, 0.7, 6.55, 12.0, 0.6, fill="1D3254")
    text(s, 0.9, 6.6, 11.6, 0.5, "Sınırlılık: veri sentetik; müşteri, ödeme ve lokasyon bağımsız üretilmiş. Bu yüzden müşteri düzeyinde gerçek segment yok, "
         "sepet düzeyi segmentasyon anlamlı.", size=13, color="C9D6E8", anchor="m")

    # ---------------------------------------------------------------- 42. Kaynakça
    s = D.slide("Kaynakça", "Kaynakça", "Duyuru 11.17")
    refs = ["ahmedmohamed2003 (2025). Retail Store Sales: Dirty for Data Cleaning [Veri seti]. Kaggle. kaggle.com/datasets/ahmedmohamed2003/retail-store-sales-dirty-for-data-cleaning",
            "Han, J., Pei, J., Tong, H. (2022). Data Mining: Concepts and Techniques (4. baskı). Morgan Kaufmann.",
            "Bishop, C. M. (2006). Pattern Recognition and Machine Learning, Bölüm 9: Mixture Models and EM. Springer.",
            "Dempster, A. P., Laird, N. M., Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. JRSS-B, 39(1), 1–38.",
            "Schwarz, G. (1978). Estimating the dimension of a model. Annals of Statistics, 6(2), 461–464.",
            "Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. J. Comput. Appl. Math., 20, 53–65.",
            "Davies, D. L., Bouldin, D. W. (1979). A cluster separation measure. IEEE TPAMI, 1(2), 224–227.",
            "Caliński, T., Harabasz, J. (1974). A dendrite method for cluster analysis. Communications in Statistics, 3(1), 1–27.",
            "Gower, J. C. (1971). A general coefficient of similarity and some of its properties. Biometrics, 27(4), 857–871.",
            "Rubin, D. B. (1976). Inference and missing data. Biometrika, 63(3), 581–592.",
            "Kerber, R. (1992). ChiMerge: Discretization of numeric attributes. AAAI-92, 123–128.",
            "Breunig, M. M. ve ark. (2000). LOF: identifying density-based local outliers. ACM SIGMOD, 93–104.",
            "Hubert, L., Arabie, P. (1985). Comparing partitions. Journal of Classification, 2, 193–218.",
            "Pedregosa, F. ve ark. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825–2830."]
    text(s, 0.6, 1.5, 12.13, 5.4, [f"[{i + 1}]  {r}" for i, r in enumerate(refs)], size=12, color=INK, after=5)

    return D.save(OUT_FILE), D.n


def exp1_iter(tab):
    full = pd.read_csv(tab / "09_experiments" / "exp1_vs_exp2_full.csv", index_col=0, encoding="utf-8-sig")
    return full.loc["EM iterasyonu"].iloc[0]


def run():
    path, n = build()
    print(f"  Sunum: {path}  ({n} slayt)")
