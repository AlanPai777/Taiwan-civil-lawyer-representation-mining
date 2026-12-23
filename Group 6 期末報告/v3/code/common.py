"""v3 共用模組（複製 v2 common.py，只改路徑：輸出寫到 v3，資料切分由 v3 的 01 重建）。

以下為 v2 原說明。v2 共用模組：路徑、資料讀取（守住 2023–2025 不可提前讀）、字型自動搜尋、繪圖設定、PDF 版面、CSV 讀寫、一致性檢查。

輸入：../../data/cases_M.parquet（v1 正式母體，唯讀）
輸出：無（被其他程式匯入）；直接執行時做自我測試，產出一頁中文測試 PDF 與測試圖
執行：python3 common.py [輸出資料夾]　（不給資料夾時寫到系統暫存資料夾）

PDF 版面沿用 v1 code/12_E0_E1_report.py 的樣式（標題、內文、藍底結論框、表格、頁尾）。
字型不寫死路徑：依序搜尋 Windows（含 WSL 的 /mnt/c/Windows/Fonts）、macOS、Linux 常見字型資料夾，
取第一個 reportlab 能載入、且含中文字的 TrueType 字型；都找不到就報錯。
中文字型常缺 ≥ ≤ − ⇒ ≈ ℓ 等符號，缺字改用 matplotlib 內附的 DejaVu Sans 補（PDF 逐字替換、圖用字型 fallback）。
"""
from pathlib import Path
import os, sys, tempfile
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # Group 6 期末報告/v3
V1 = ROOT.parent                                       # Group 6 期末報告（v1，唯讀）
V2 = V1 / "v2"                                         # v2（唯讀：資料切分與對照用結果）
CASES_M = V1 / "data" / "cases_M.parquet"
SEGMENTS = ROOT / "data" / "segments.parquet"          # v3 由 01_build_segments.py 重建（seed 20261216），並檢查和 v2 完全相同
MAIN, EXT = "2017–2022", "2023–2025"                  # cases_M.period 的值（en dash）
QUADS = ["00", "01", "10", "11"]                       # 第一碼被告、第二碼原告
QNAME = {"00": "雙方皆無", "01": "僅原告有", "10": "僅被告有", "11": "雙方皆有"}

# ---------- 資料 ----------
def load_cases(columns=None, include_test=False):
    """讀 v1 的 cases_M。預設只回傳主分析期（2017–2022）。

    include_test=True 只能在 WP5 凍結文件提交之後、由 60_final_test.py 使用。
    """
    cols = None if columns is None else sorted(set(columns) | {"period"})
    df = pd.read_parquet(CASES_M, columns=cols)
    if not include_test:
        df = df[df.period == MAIN].reset_index(drop=True)
    return df


def load_segments(plan="B"):
    """回傳 case_id → 資料段（find／select／test）。plan：B（主要）或 A（敏感度）。"""
    s = pd.read_parquet(SEGMENTS, columns=["case_id", f"seg_{plan}"])
    return s.rename(columns={f"seg_{plan}": "segment"})


# ---------- 4A 比較（邏輯照 v1 code/80_4A.py 的 contrast，欄名改英文） ----------
MIN_STRATUM = 30
STRATA = ["cause_group", "amount_bin", "procedure"]
# (名稱, 固定的對造狀態, 有律師組, 對照組, 主結果, 穩健性結果)
CONTRASTS = [("q01−q00", "被告無律師", "01", "00", "plaintiff_win", "plaintiff_atleast"),
             ("q11−q10", "被告有律師", "11", "10", "plaintiff_win", "plaintiff_atleast"),
             ("q10−q00", "原告無律師", "10", "00", "defendant_win", "defendant_atleast"),
             ("q11−q01", "原告有律師", "11", "01", "defendant_win", "defendant_atleast")]
OUTCOME_NAME = {"plaintiff_win": "原告全勝", "defendant_win": "被告全勝", "mixed": "勝敗互見",
                "plaintiff_atleast": "原告至少部分勝訴", "defendant_atleast": "被告至少部分勝訴"}


def outcome_flags(J):
    """J 為 Mj（in_Mj）。加上 0/1 結果欄位。"""
    J = J.copy()
    J["plaintiff_win"] = J.result.eq("原告勝訴").astype(int); J["defendant_win"] = J.result.eq("原告敗訴").astype(int)
    J["mixed"] = J.result.eq("勝敗互見").astype(int)
    J["plaintiff_atleast"] = J.result.isin(["原告勝訴", "勝敗互見"]).astype(int)
    J["defendant_atleast"] = J.result.isin(["原告敗訴", "勝敗互見"]).astype(int)
    return J


def contrast(d, a, c, y, strata=STRATA, mn=MIN_STRATUM):
    """有律師組 a 與對照組 c 的結果比例差。分層時只用兩組各 ≥ mn 件的層，以有律師組件數加權（同 v1）。"""
    da, dc = d[d.quadrant == a], d[d.quadrant == c]
    r = {"n_a": len(da), "n_c": len(dc), "p_a": da[y].mean(), "p_c": dc[y].mean()}
    r["raw_diff"] = r["p_a"] - r["p_c"]
    if not strata:
        return r
    g = d[d.quadrant.isin([a, c])].groupby(list(strata) + ["quadrant"], observed=True)[y].agg(["sum", "count"]).unstack("quadrant")
    if ("count", a) not in g or ("count", c) not in g:
        return r
    na, nc = g[("count", a)].fillna(0), g[("count", c)].fillna(0)
    ok = (na >= mn) & (nc >= mn)
    pa, pc = g[("sum", a)] / na, g[("sum", c)] / nc; diff = (pa - pc)[ok]; w = na[ok]
    r["n_strata"] = int(ok.sum()); r["coverage_pct"] = w.sum() / len(da) * 100
    r["adj_diff"] = (diff * w).sum() / w.sum()
    r["raw_diff_in_strata"] = (g[("sum", a)][ok].sum() / w.sum()) - (g[("sum", c)][ok].sum() / nc[ok].sum())
    r["same_sign_as_adj_pct"] = (w[np.sign(diff) == np.sign(r["adj_diff"])].sum() / w.sum()) * 100
    r["simpson_reversal"] = bool(np.sign(r["raw_diff"]) != np.sign(r["adj_diff"]) and abs(r["adj_diff"]) >= .01)
    return r


def strat_est(d, a, c, y, key, mn=MIN_STRATUM):
    """同 contrast 的調整後差距，另附標準誤（層內二項變異加權合併）。key 為一個分層欄位名稱。"""
    sub = d[d.quadrant.isin([a, c])]
    g = sub.groupby([key, "quadrant"], observed=True)[y].agg(["sum", "count"]).unstack("quadrant")
    na, nc = g[("count", a)].fillna(0), g[("count", c)].fillna(0)
    ok = (na >= mn) & (nc >= mn)
    pa, pc = (g[("sum", a)] / na)[ok], (g[("sum", c)] / nc)[ok]; w = na[ok] / na[ok].sum()
    est = float((w * (pa - pc)).sum())
    se = float(np.sqrt((w ** 2 * (pa * (1 - pa) / na[ok] + pc * (1 - pc) / nc[ok])).sum()))
    return {"adj_diff": est, "se": se, "ci_lo": est - 1.96 * se, "ci_hi": est + 1.96 * se, "n_strata": int(ok.sum()),
            "coverage_pct": na[ok].sum() / (sub.quadrant == a).sum() * 100, "n_a": int((sub.quadrant == a).sum()), "n_c": int((sub.quadrant == c).sum())}


def read_csv(path, **kw):
    kw.setdefault("encoding", "utf-8-sig")
    return pd.read_csv(path, **kw)


def write_csv(df, path, **kw):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    kw.setdefault("index", False)
    df.to_csv(path, encoding="utf-8-sig", **kw)
    return df


# ---------- 一致性檢查（照 v1 02_check_dataset.py：全部通過才印 ALL PASS） ----------
class Checks:
    def __init__(self):
        self.items = []

    def ok(self, name, cond):
        self.items.append((name, bool(cond)))

    def report(self):
        for name, r in self.items:
            print(("PASS  " if r else "FAIL  ") + name)
        passed = all(r for _, r in self.items)
        print("ALL PASS" if passed else "SOME FAILED")
        return passed


# ---------- 字型自動搜尋 ----------
# 偏好順序：繁中優先，再簡中與泛 Unicode。只列檔名，不寫路徑；資料夾由 _font_dirs() 依系統找。
PREFERRED = ["msjh.ttc", "mingliu.ttc", "kaiu.ttf", "Arial Unicode.ttf", "STHeiti Medium.ttc", "STHeiti Light.ttc",
             "NotoSansTC-Regular.ttf", "NotoSansCJKtc-Regular.ttf", "msyh.ttc", "simsun.ttc", "simhei.ttf",
             "wqy-microhei.ttc", "wqy-zenhei.ttc", "DroidSansFallbackFull.ttf", "DroidSansFallback.ttf"]
FONT_EXT = {".ttf", ".ttc"}


def _font_dirs():
    home = Path.home()
    dirs = [Path("/mnt/c/Windows/Fonts"), Path("C:/Windows/Fonts")]
    if os.environ.get("WINDIR"):
        dirs.append(Path(os.environ["WINDIR"]) / "Fonts")
    if os.environ.get("LOCALAPPDATA"):
        dirs.append(Path(os.environ["LOCALAPPDATA"]) / "Microsoft/Windows/Fonts")
    dirs += [Path("/System/Library/Fonts/Supplemental"), Path("/System/Library/Fonts"), Path("/Library/Fonts"),
             home / "Library/Fonts", Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
             home / ".local/share/fonts", home / ".fonts"]
    seen, out = set(), []
    for d in dirs:
        try:
            if d.is_dir() and d.resolve() not in seen:
                seen.add(d.resolve()); out.append(d)
        except OSError:
            pass
    return out


def _all_font_files():
    files = []
    for d in _font_dirs():
        try:
            files += [p for p in d.rglob("*") if p.suffix.lower() in FONT_EXT]
        except OSError:
            pass
    return files


def _usable(path):
    """reportlab 能載入（TrueType 外框，非 CFF）且有「中」「律」兩字。"""
    from reportlab.pdfbase.ttfonts import TTFont
    try:
        f = TTFont("_probe", str(path), subfontIndex=0)
        cmap = f.face.charToGlyph
        return ord("中") in cmap and ord("律") in cmap
    except Exception:
        return False


_FONT = None


def find_cjk_font():
    """回傳第一個可用中文字型的路徑。可用環境變數 G6_FONT 指定（選用）。"""
    global _FONT
    if _FONT:
        return _FONT
    env = os.environ.get("G6_FONT")
    if env and Path(env).is_file() and _usable(env):
        _FONT = Path(env); return _FONT
    files = _all_font_files()
    by_name = {}
    for p in files:
        by_name.setdefault(p.name.lower(), p)
    for name in PREFERRED:
        p = by_name.get(name.lower())
        if p and _usable(p):
            _FONT = p; return _FONT
    hint = ("cjk", "cn", "tc", "sc", "hei", "song", "ming", "kai", "gothic", "jhenghei", "yahei", "unicode", "fallback")
    for p in sorted(files, key=lambda p: not any(h in p.name.lower() for h in hint)):
        if _usable(p):
            _FONT = p; return _FONT
    raise RuntimeError("找不到可用的中文字型（需要 TrueType 外框的 .ttf/.ttc）。\n"
                       "已搜尋：" + "、".join(str(d) for d in _font_dirs()) + "\n"
                       "請安裝中文字型（例如 Ubuntu：sudo apt install fonts-wqy-microhei），"
                       "或以環境變數 G6_FONT 指定字型檔。")


def symbol_font():
    """缺字備援：matplotlib 套件內附的 DejaVu Sans（有 matplotlib 就一定有）。"""
    import matplotlib
    return Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"


# ---------- 繪圖（照 v1 的 rcParams 與配色） ----------
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY = "#888888"
QCOLOR = {"00": "#9aa5b1", "01": C1, "10": C2, "11": C3}


def setup_plot():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    font = find_cjk_font()
    fm.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": [fm.FontProperties(fname=str(font)).get_name(), "DejaVu Sans"], "font.size": 10,
                         "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                         "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
    return plt


# ---------- PDF（照 v1 版面） ----------
class Report:
    """用法：
        R = Report("E1–E5 v2 報告", "四象限配對探勘　｜　2026-12-16　｜　資料：…", out_pdf, fig_dir)
        R.box("<b>結論</b>：…"); R.H("一、名詞"); R.T([[表頭…], [列…]], [欄寬mm…]); R.IMG("fig1.png"); R.build()
    """

    def __init__(self, title, subtitle, out_pdf, fig_dir=None, footer=None):
        from reportlab.lib import colors
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        if "U" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("U", str(find_cjk_font()), subfontIndex=0))
            pdfmetrics.registerFont(TTFont("UF", str(symbol_font())))
        self.has_u = pdfmetrics.getFont("U").face.charToGlyph
        self.has_f = pdfmetrics.getFont("UF").face.charToGlyph
        self.colors, self.PS = colors, ParagraphStyle
        self.out_pdf = Path(out_pdf); self.fig_dir = Path(fig_dir) if fig_dir else self.out_pdf.parent
        self.title, self.footer = title, footer or title
        BLUE = colors.HexColor("#1b5fae")
        self.BODY = self.st("b", 10.2, spaceAfter=4)
        self.BUL = self.st("l", 10.2, leftIndent=13, bulletIndent=2, spaceAfter=2)
        self.H1 = self.st("h1", 14.5, spaceBefore=12, spaceAfter=5, textColor=BLUE, keepWithNext=1)
        self.H2 = self.st("h2", 11.5, spaceBefore=8, spaceAfter=3, keepWithNext=1)
        self.BOX = self.st("x", 10.2, backColor=colors.HexColor("#eef4fc"), borderPadding=7, leftIndent=7, rightIndent=7,
                           spaceBefore=4, spaceAfter=10)
        self.S = []
        self.P(title, self.st("t", 20, alignment=1, spaceAfter=4))
        self.P(subtitle, self.st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=10))

    def st(self, n, s, **k):
        k.setdefault("leading", s * 1.65)
        return self.PS(n, fontName="U", fontSize=s, wordWrap="CJK", **k)

    def fix(self, t):
        """主字型缺、備援字型有的字元，包成 <font name="UF">。"""
        out, run = [], []
        for ch in str(t):
            if ord(ch) > 127 and ord(ch) not in self.has_u and ord(ch) in self.has_f:
                run.append(ch); continue
            if run:
                out.append('<font name="UF">' + "".join(run) + "</font>"); run = []
            out.append(ch)
        if run:
            out.append('<font name="UF">' + "".join(run) + "</font>")
        return "".join(out)

    def P(self, t, s=None):
        from reportlab.platypus import Paragraph
        self.S.append(Paragraph(self.fix(t), s or self.BODY))

    def box(self, t):
        self.P(t, self.BOX)

    def H(self, t):
        self.P(t, self.H1)

    def h(self, t):
        self.P(t, self.H2)

    def B(self, *xs):
        from reportlab.platypus import Paragraph
        for x in xs:
            self.S.append(Paragraph(self.fix(x), self.BUL, bulletText="•"))

    def T(self, rows, w, fs=8.8):
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, Table, TableStyle, Spacer
        c = self.colors; cs = self.st("c", fs, leading=fs * 1.5)
        t = Table([[Paragraph(self.fix(x), cs) for x in r] for r in rows], colWidths=[x * mm for x in w], repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, c.HexColor("#bbbbbb")),
                               ("BACKGROUND", (0, 0), (-1, 0), c.HexColor("#eef4fc")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]))
        self.S.extend([t, Spacer(1, 6)])

    def DEC(self, code, title, decision, why, data_basis, robust=None):
        """決策方塊（照 v1 03_decisions_pdf.py）：決定／理由／資料依據（／穩健性版本）。"""
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, Table, TableStyle, Spacer, KeepTogether
        c = self.colors
        cs = self.st("c", 9.3, leading=14.5); ks = self.st("k", 9.3, leading=14.5, textColor=c.HexColor("#1b5fae"))
        rows = [["決定", decision], ["理由", why], ["資料依據", data_basis]] + ([["穩健性版本", robust]] if robust else [])
        t = Table([[Paragraph(a, ks), Paragraph(self.fix(b), cs)] for a, b in rows], colWidths=[22 * mm, 150 * mm])
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, c.HexColor("#cccccc")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (0, -1), c.HexColor("#f6f9fd"))]))
        self.S.append(KeepTogether([Paragraph(self.fix(f"{code}　{title}"), self.H2), t, Spacer(1, 6)]))

    def IMG(self, f, w=172):
        from reportlab.lib.units import mm
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import Image, Spacer
        p = self.fig_dir / f
        iw, ih = ImageReader(str(p)).getSize()
        self.S.extend([Image(str(p), width=w * mm, height=w * mm * ih / iw), Spacer(1, 6)])

    def build(self):
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate
        c = self.colors; footer = self.footer

        def foot(cv, d):
            cv.setFont("U", 8.5); cv.setFillColor(c.HexColor("#777777"))
            cv.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page)); cv.drawString(18 * mm, 11 * mm, footer)
        self.out_pdf.parent.mkdir(parents=True, exist_ok=True)
        SimpleDocTemplate(str(self.out_pdf), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                          bottomMargin=19 * mm, title=self.title).build(self.S, onFirstPage=foot, onLaterPages=foot)
        return self.out_pdf


n = lambda x: f"{int(x):,}"                     # 千分位（同 v1）


# ---------- 自我測試 ----------
if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="v2_common_"))
    out.mkdir(parents=True, exist_ok=True)
    ck = Checks()
    font = find_cjk_font(); print("字型：", font)
    ck.ok("找到中文字型", font.is_file())

    M = load_cases(["quadrant", "end_year"])
    ck.ok("預設只讀主分析期", set(M.period) == {MAIN} and M.end_year.between(2017, 2022).all())
    ck.ok("主分析期件數＝713,878", len(M) == 713_878)
    share = M.quadrant.value_counts(normalize=True).reindex(QUADS) * 100

    plt = setup_plot()
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.bar([f"{q}\n{QNAME[q]}" for q in QUADS], share.values, color=[QCOLOR[q] for q in QUADS], width=.6)
    for i, v in enumerate(share.values):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_ylabel("占主分析期案件 %"); ax.set_ylim(0, 95); ax.grid(axis="x", visible=False)
    ax.set_title("測試圖　主分析期四象限比例（第一碼被告、第二碼原告；符號 ≥ ≤ − ⇒）", loc="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(out / "test_figure.png", dpi=200); plt.close()
    ck.ok("測試圖已產出", (out / "test_figure.png").stat().st_size > 0)

    R = Report("v2 共用模組測試", f"字型：{font.name}　｜　資料：Group 6 期末報告/data/cases_M.parquet", out / "test_report.pdf",
               fig_dir=out, footer="v2 common.py 自我測試")
    R.box(f"<b>結論</b>：中文字型可用；主分析期 {n(len(M))} 件，雙方皆無律師占 {share['00']:.1f}%。")
    R.H("一、表格測試")
    R.T([["象限", "意思", "件數", "比例"]] +
        [[q, QNAME[q], n((M.quadrant == q).sum()), f"{share[q]:.1f}%"] for q in QUADS], [20, 40, 40, 30])
    R.H("二、圖片測試"); R.IMG("test_figure.png", 160)
    R.h("2.1 條列測試"); R.B("原告＝挑戰者、被告＝守方、律師＝教練。", "全形標點、數字 1,073,085 與符號 ≥ ≤ − × ⇒ ≈ ℓ ① 都應正常顯示。")
    R.T([["符號", "n(z) ≥ 300", "Lift ≤ 1/1.5", "q01 − q00", "Z ⇒ L", "e(z,ℓ)"]], [20, 30, 30, 30, 25, 25])
    R.build()
    ck.ok("測試 PDF 已產出", (out / "test_report.pdf").stat().st_size > 0)
    print("輸出：", out)
    ck.report()


# ---------- v3：和 v2 的輸出逐欄比對（4A、4B 等不讀規則名單的程式，預期完全相同） ----------
def same_as_v2(folder, ck, atol=1e-9, skip=(), only=None):
    """比對 v3/<folder> 與 v2/<folder> 中同名的 CSV：欄名、列數、文字欄完全相同，數字欄差距 ≤ atol。回傳比對的檔名清單。"""
    a_dir, b_dir = ROOT / folder, V2 / folder
    names = sorted(p.name for p in a_dir.glob("*.csv") if (b_dir / p.name).exists() and p.name not in skip and (only is None or p.name in only))
    for nm in names:
        a = pd.read_csv(a_dir / nm, encoding="utf-8-sig"); b = pd.read_csv(b_dir / nm, encoding="utf-8-sig")
        same = list(a.columns) == list(b.columns) and len(a) == len(b)
        if same:
            for c in a.columns:
                if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                    x, y = a[c].to_numpy(float), b[c].to_numpy(float)
                    same &= bool(np.all((np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= atol)))
                else:
                    same &= a[c].astype(str).equals(b[c].astype(str))
        ck.ok(f"{folder}/{nm} ＝ v2", same)
    return names
