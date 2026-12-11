"""決策紀錄 PDF。表格數字讀自 ../data 與 ../mappings。"""
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, KeepTogether
ROOT = Path(__file__).resolve().parent.parent; D, MP = ROOT / "data", ROOT / "mappings"
M = pd.read_parquet(D / "cases_M.parquet")
pdfmetrics.registerFont(TTFont("U", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"))
BLUE = colors.HexColor("#1b5fae")
def st(n, s, **k):
    k.setdefault("leading", s*1.65); return ParagraphStyle(n, fontName="U", fontSize=s, wordWrap="CJK", **k)
BODY = st("b", 10.2, spaceAfter=4); BUL = st("l", 10.2, leftIndent=13, bulletIndent=2, spaceAfter=2)
H1 = st("h1", 14.5, spaceBefore=12, spaceAfter=5, textColor=BLUE, keepWithNext=1); H2 = st("h2", 11.5, spaceBefore=8, spaceAfter=3, keepWithNext=1)
BOX = st("x", 10.2, backColor=colors.HexColor("#eef4fc"), borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=4, spaceAfter=10)
S = []
P = lambda t, s=BODY: S.append(Paragraph(t, s)); H = lambda t: S.append(Paragraph(t, H1)); h = lambda t: S.append(Paragraph(t, H2))
def B(*xs):
    for x in xs: S.append(Paragraph(x, BUL, bulletText="•"))
def T(rows, w, fs=9):
    cs = st("c", fs, leading=fs*1.5)
    t = Table([[Paragraph(f"{c:,}" if isinstance(c, (int,)) and not isinstance(c, bool) else str(c), cs) for c in r] for r in rows], colWidths=[x*mm for x in w], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0,0), (-1,-1), .5, colors.HexColor("#bbbbbb")), ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#eef4fc")),
                           ("VALIGN", (0,0), (-1,-1), "TOP"), ("TOPPADDING", (0,0), (-1,-1), 2.5), ("BOTTOMPADDING", (0,0), (-1,-1), 2.5)]))
    S.extend([t, Spacer(1, 6)])
def DEC(code, title, decision, why, data_basis, robust=None):
    cs = st("c", 9.3, leading=14.5); ks = st("k", 9.3, leading=14.5, textColor=BLUE)
    rows = [["決定", decision], ["理由", why], ["資料依據", data_basis]] + ([["穩健性版本", robust]] if robust else [])
    t = Table([[Paragraph(a, ks), Paragraph(b, cs)] for a, b in rows], colWidths=[22*mm, 150*mm])
    t.setStyle(TableStyle([("GRID", (0,0), (-1,-1), .5, colors.HexColor("#cccccc")), ("VALIGN", (0,0), (-1,-1), "TOP"),
                           ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#f6f9fd"))]))
    S.append(KeepTogether([Paragraph(f"{code}　{title}", H2), t, Spacer(1, 6)]))
def per(col, order=None):
    t = M.groupby([col, "period"]).size().unstack(fill_value=0); t["合計"] = t.sum(axis=1)
    if order: t = t.reindex(order)
    else: t = t.sort_values("合計", ascending=False)
    return [[col if False else "類別", "2017–2022", "2023–2025", "合計"]] + [[i, int(r["2017–2022"]), int(r["2023–2025"]), int(r["合計"])] for i, r in t.iterrows()]
n = lambda x: f"{int(x):,}"

S.append(Paragraph("分析資料決策紀錄 v1", st("t", 20, alignment=1, spaceAfter=4)))
S.append(Paragraph("民事第一審律師代理研究　｜　2026-12-11　｜　資料：Group 6 期末報告/data", st("s", 10, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=10)))
P("本文件記錄正式分析資料的所有設定。以下設定為本研究採用的正式規格；之後的探勘、比較與報告一律以此為準。若日後修改，須升版並記錄差異。", BOX)
r = pd.read_csv(D / "reconciliation.csv")
mj = M[M.in_Mj]
T([["項目", "件數", "2017–2022", "2023–2025"],
   ["基礎母體 M0", n(r.loc[r.步驟 == "= M0", "剩餘件數"].iloc[0]), "", ""],
   ["主要分析母體 M", n(len(M)), n((M.period == "2017–2022").sum()), n((M.period == "2023–2025").sum())],
   ["實體勝敗子樣本 Mj", n(len(mj)), n((mj.period == "2017–2022").sum()), n((mj.period == "2023–2025").sum())]], [60, 37, 37, 37])

H("一、母體")
DEC("D1", "母體的劃分",
    "M0：第一審、2017–2025 年終結。M：再排除除權判決、選舉訴訟、國家賠償（官方字別表「國賠－訴訟」）、純改分審理庭；純移送管轄保留。11 件內容實質衝突的重複案件改用最晚上傳的版本，加註記 dup_resolved_latest，不再排除。",
    "依《研究母體設計》三層架構。衝突案件主表已保存最晚上傳的版本；最晚上傳的通常是更正後的版本，而且件數極少，排除反而要多一條特殊規則。",
    f"衝突案件落在 M 內的有 {int(M.dup_resolved_latest.sum())} 件。其餘 2 件一件是國賠、一件終結年在研究期間外，本來就不屬 M。")
T([["步驟", "母體", "排除", "剩餘"]] + [[x.步驟, x.母體 if isinstance(x.母體, str) else "", n(x.排除件數), n(x.剩餘件數)] for x in r.itertuples()], [92, 16, 30, 32], fs=8.6)

H("二、結果標籤")
DEC("D2", "實體勝敗子樣本 Mj",
    "Mj＝終結情形中<b>恰好有一種實體結果</b>（勝訴、敗訴、勝敗互見）的案件；允許同時伴隨撤回、和解、裁定駁回等其他標籤。兩種以上實體結果並存的案件不納入。",
    "伴隨撤回等標籤的案件，多是一部分請求撤回、其餘由法院判決，法院對剩下的請求仍有明確的實體判斷，排除會損失資訊且可能造成偏誤。兩種實體結果並存（如勝訴＋敗訴）語意矛盾，無法判定。",
    f"M 中恰一種實體結果 {n(len(mj))} 件，其中伴隨其他標籤 {n(mj.result_with_other_labels.sum())} 件（最常見是勝訴＋撤回）；矛盾者僅 {n(M.n_substantive_labels.ge(2).sum())} 件；無實體結果 {n(M.n_substantive_labels.eq(0).sum())} 件。",
    "只保留純粹單一實體標籤的案件（result_with_other_labels = False）。")
DEC("D3", "勝敗分類",
    "result 分三類：原告勝訴、原告敗訴、勝敗互見。勝敗互見是獨立類別，不併入勝或敗。需要二元比較時：主版本只算「全勝」（原告全勝＝原告勝訴；被告全勝＝原告敗訴）；穩健性版本算「至少部分勝訴」（勝敗互見同時算入雙方）。",
    "勝敗互見約占兩成，硬併入任一方都會扭曲結果；先前探索也顯示，原告端結論會隨這個定義改變，因此兩種都要報告。",
    "Mj 內原告勝訴、原告敗訴、勝敗互見的件數見下表。", "至少部分勝訴。")
T(per("result", ["原告勝訴", "勝敗互見", "原告敗訴"]), [60, 37, 37, 37])
DEC("D4", "全案終結方式（M 用）",
    "每件案件一個 termination_mode：有任何實體結果 → 實體判決；否則依序判斷：有和解或調解成立 → 和解或調解；有撤回 → 撤回；有裁定駁回 → 裁定駁回；有移送管轄 → 移送管轄；其餘 → 其他。",
    "M 層級需要一個互斥的終結方式欄位。沒有實體結果的案件裡，當事人自行結束（和解、撤回）優先於法院程序處理（駁回、移送），因為前者代表當事人實際的處分。多標籤的完整資訊仍保留在 outcome_sequence。",
    "多數案件只有一個標籤，排序只影響少數組合（如裁定駁回＋撤回 226 件）。")
T(per("termination_mode", ["實體判決", "裁定駁回", "移送管轄", "撤回", "和解或調解", "其他"]), [60, 37, 37, 37])
DEC("D5", "反訴",
    "反訴案件保留在 M 與 Mj，加註記 has_counterclaim；result 指全案終結情形（本訴），反訴結果另存 counterclaim_outcome。",
    "反訴只占 0.6%，但律師配置差異很大，直接排除會讓「雙方有律師」少掉一批特殊案件；保留並標記較透明。",
    f"M 中反訴 {n(M.has_counterclaim.sum())} 件；反訴案件雙方皆有律師約 58%，非反訴案件約 8.5%。", "排除反訴案件。")

H("三、特徵")
DEC("D6", "案由分類（21 類）",
    "以清大平台 27 類為基礎：① 損害賠償(侵權行為) 與 損害賠償(其他) 合併為「損害賠償」；② 損害賠償(債務不履行) 併入「契約及違約」；③ M 內不足 1,000 件的類別（婚姻及親屬 98 件、再審及聲請程序 45 件、國家賠償 32 件、除權判決 18 件）併入「其他」；這些多是案由文字與字別不一致的少數案件，例如以一般字別提起的國家賠償、案由為「撤銷除權判決」或「離婚」的案件。原始案由與清大分類欄位都保留。",
    "侵權行為與其他兩類的分界依賴「(交通)」註記，該註記 2021 年才開始使用，造成分類比例在 2022 年突變，若分開會使兩期不可比。債務不履行屬契約責任，件數太少不宜單獨成類。",
    "侵權行為在損害賠償中的比例：2017–2021 約 31–36%，2022 年 48%，2023–2025 約 57–58%。合併後的損害賠償兩期都是第二大類。")
T(per("cause_group"), [60, 37, 37, 37], fs=8.4)
DEC("D7", "訴訟標的金額級距（7 類）",
    "10 萬以下、10 萬–50 萬、50 萬–150 萬、150 萬–500 萬、500 萬–1000 萬、1000 萬以上、無金額；區間左開右閉，兩期間同一邊界。超過 100 億元的 228 件保留在最高級距，加註記 amount_suspect。",
    "10 萬、50 萬、150 萬分別對應小額程序、簡易程序、上訴第三審的金額界線，具法律意義；500 萬、1000 萬區分大額案件。取消先前候選方案中的 1 萬分界，因為它沒有法律意義且件數很少。極端值只影響最高級距，不影響分類。",
    "金額中位數約 16 萬；缺失 1.4%（多為不以財產價值計算），自成「無金額」類，不當作 0。")
T(per("amount_bin", ["10萬以下", "10萬–50萬", "50萬–150萬", "150萬–500萬", "500萬–1000萬", "1000萬以上", "無金額"]), [60, 37, 37, 37])
DEC("D8", "程序與專業類別",
    "procedure（3 類）：依官方字別表事件類別分為小額、簡易、通常。specialty（8 類）：依字別字首分為勞動、保險、營建、金融、醫療、消費、其他專業（智財、海商、國貿、公害）、一般。更審、繼續審判、調解效力及仲裁訴訟以註記保留，不另成類。",
    "程序決定審理方式，與是否請律師直接相關；專業字別反映專庭審理。註記類別件數太少（各數百件），不適合當探勘特徵。",
    "小額、簡易、通常各約四成、四成、兩成五；九成五為一般案件。")
T(per("procedure", ["小額", "簡易", "通常"]) , [60, 37, 37, 37])
T(per("specialty"), [60, 37, 37, 37])
DEC("D9", "探勘用的特徵與 transactions",
    "每件案件一筆 transaction，items 共 7 個：案由、金額、程序、專業、法院類型、法院（22 所地方法院）各一個「特徵=值」，加上唯一的代理象限（代理=00／01／10／11，第一碼被告、第二碼原告）。結果（result、termination_mode）另存為欄位，不放進 items。年度與期間只用來分層，不進入探勘。",
    "依四象限配對規範：主要搜尋是「案件條件 ⇒ 代理象限」，結果另行使用，避免以結果挑選條件。年度若進入探勘，會把時間趨勢誤當成案件情境。",
    "每筆恰 7 個 items，transactions 與 M 一一對應。")
T(per("quadrant", ["00", "01", "10", "11"]), [60, 37, 37, 37])
H("四、不使用的資料")
B("原告身分、被告身分：只適用選舉罷免事件。", "「(交通)」案由註記：2021 年才開始使用，不能跨期比較。", "年度：只用於分層與跨期檢查。")
H("五、下一步")
P("資料與分類已固定。下一步依四象限配對規範執行 E0（基準分布）與 E1（門檻敏感度），再依結果決定搜尋方法與門檻。")

def foot(c, d):
    c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0]-18*mm, 11*mm, str(d.page)); c.drawString(18*mm, 11*mm, "分析資料決策紀錄 v1")
SimpleDocTemplate(str(ROOT / "docs/決策紀錄_v1.pdf"), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=19*mm, title="分析資料決策紀錄 v1").build(S, onFirstPage=foot, onLaterPages=foot)
