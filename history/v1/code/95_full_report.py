"""完整報告初稿：同一份內容輸出 Word（可編修）與 PDF（閱讀用）。
數字讀自 ../data、../experiments、../stage4A、../stage4B；前處理（A1–A5）數字引自 data_preprocessing/README.md。
需先執行 94_crop_figures.py 產生 report/figures/。"""
from pathlib import Path
import re, ast, json
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "report"; FIG = OUT / "figures"
E = ROOT / "experiments"; A4D = ROOT / "stage4A"; B4D = ROOT / "stage4B"
rd = lambda p, **k: pd.read_csv(p, encoding="utf-8-sig", **k)
n = lambda x: f"{int(round(float(x))):,}"
pp = lambda x, d=1: f"{float(x) * 100:+.{d}f}"          # 比例差 → 百分點（帶正負號）

# ---------------- 數字 ----------------
rec = rd(ROOT / "data/reconciliation.csv").set_index("步驟")
qp = rd(E / "E0/E0_象限_期間.csv", dtype={"period": str}).set_index("period")
qm, qe = qp.loc["2017–2022"], qp.loc["2023–2025"]
NM = int(rec.loc["= M", "剩餘件數"]); NMJ = int(rec.loc["= Mj", "剩餘件數"]); NM0 = int(rec.loc["= M0", "剩餘件數"])
cost = rd(E / "E0/E0_列舉成本.csv").set_index("資料")
e1 = rd(E / "E1/E1_門檻敏感度.csv", dtype={"代理": str, "門檻": str})
e1_trad = e1[e1.門檻.str.startswith("714")].set_index("代理")
e2 = rd(E / "E2/E2_涵蓋比較.csv", dtype={"代理": str}).set_index(["設定", "代理"])
e2x = rd(E / "E2/E2_交叉核對.csv")
e3 = rd(E / "E3/E3_研究價值.csv", dtype={"target": str})
val = e3.groupby("target").有研究價值.sum()
only_c = e3[e3.來源 == "只有方案 C 找得到"].set_index("target")
parent_share = (only_c.由父條件解釋.sum() / only_c.合計.sum())
z0 = rd(E / "E3/E3_零共現.csv"); z0b = rd(E / "E3/E3_零共現_父條件也無法解釋.csv")
sel = rd(E / "E4/E4_精選規則.csv", dtype={"target": str}); nsel = sel.target.value_counts()
cov = rd(E / "E5/E5_涵蓋聯集.csv", dtype={"代理": str})
cov01 = cov[(cov.代理 == "01") & (cov.類型 == "強化型・集中")].iloc[0]; cov10 = cov[(cov.代理 == "10") & (cov.類型 == "強化型・集中")].iloc[0]
ys = rd(E / "E5/E5_逐年穩定.csv", dtype={"target": str})
n_every, n_one, n_multi = ys.每年同方向.sum(), ys.僅一年例外.sum(), ys.多年不一致.sum(); n_formal = n_every + n_one
T = pd.read_parquet(ROOT / "results/四象限配對主表.parquet"); n_cond = len(T); n_comp4 = int((T.可比較組數 == 4).sum()) if "可比較組數" in T else 0
e6 = rd(E / "E6/E6_抽樣比較.csv"); stress = rd(E / "E6/E6_壓力測試.csv")
r10 = e6[(e6.設計 == "簡單隨機") & (e6.抽樣比例 == 0.1)].iloc[0]; ru = e6[e6.設計 == "象限分層・不加權"].iloc[0]
a1 = rd(A4D / "4A_1_主比較.csv"); a1 = a1[a1.結果.isin(["原告全勝", "被告全勝"])].set_index(["期間", "比較"])
a3 = rd(A4D / "4A_3_穩健性.csv"); a5 = rd(A4D / "4A_5_難案假設.csv")
g = lambda per, c, col: float(a1.loc[(per, c), col])
hard = a5[(a5.比較 == "q01−q00")].set_index(["門檻", "難度"])
pc = rd(B4D / "4B_1_案由配置類型.csv"); ov = rd(B4D / "4B_2b_金額整體.csv"); dep = rd(B4D / "4B_3_兩造相依.csv")
ct = rd(B4D / "4B_4_法院標準化.csv"); dec = rd(B4D / "4B_5_時間變化分解.csv").set_index("指標"); qs = rd(B4D / "4B_6_質性抽樣清單與編碼表.csv")
mh = ast.literal_eval(open(B4D / "4B_MH_OR.txt").read())
oe = ct[ct.期間 == "2017–2022"]["O/E_有律師"]
pany = 100 - qm["00%"]

# ---------------- 內容模型 ----------------
DOC = []
H1 = lambda t: DOC.append(("h1", t)); H2 = lambda t: DOC.append(("h2", t)); P = lambda t: DOC.append(("p", t))
BOX = lambda t: DOC.append(("box", t)); WARN = lambda t: DOC.append(("warn", t))
def BL(*xs): DOC.append(("bul", list(xs)))
def TB(rows, w, fs=8.6): DOC.append(("tab", rows, w, fs))
FN = [0]
def FG(key, cap, w=165):
    FN[0] += 1; DOC.append(("fig", key, f"圖 {FN[0]}　{cap}", w)); return FN[0]
TN = [0]
def TC(cap):
    TN[0] += 1; DOC.append(("cap", f"表 {TN[0]}　{cap}")); return TN[0]

# ===== 摘要 =====
DOC.append(("title", "誰有律師？", "臺灣地方法院民事第一審的律師代理配置與終結結果（2017–2025）",
            "資料採掘期末專題　Group 6　｜　完整報告初稿　｜　2026-12-11"))
WARN("<b>初稿說明</b>：本稿的數字都由程式從分析結果讀出，但尚未經獨立驗證；文獻回顧尚待補充（第九章）。所有結果都是關聯，不代表因果。")
H1("摘要")
P(f"本研究以司法院開放資料中 2017–2025 年終結的地方法院民事第一審案件為對象，主要分析母體共 {n(NM)} 件。"
  f"我們把每件案件依原告、被告是否有律師分成四類（四象限），先用頻繁項目集探勘找出「哪些案件條件下，特別常或特別少出現只有一方有律師」，再比較同類案件中有無律師的終結結果，最後描述律師資源的配置樣態。")
P(f"主要發現有四點。第一，律師代理高度不均：2017–2022 年 {qm['00%']:.1f}% 的案件雙方都沒有律師；欠款類案件幾乎沒有律師，"
  f"財產與物權類多為只有原告有律師，醫療、保險等專業類別則多為只有被告有律師。訴訟標的金額是最強的梯度，10 萬以下只有 {ov.有任一律師.iloc[0]*100:.1f}% 有律師，1000 萬以上 {ov.有任一律師.iloc[-1]*100:.0f}%。"
  f"第二，傳統的最小支持度門檻會遺漏大部分有研究價值的低頻樣態；我們改以條件件數門檻搭配父條件比較，得到 {n_formal} 條逐年穩健的規則。"
  f"第三，控制案由、金額與程序後，被告有律師的案件，被告全勝比例高出約 {pp(g('2017–2022','q11−q01','調整後差距'),0)[1:]}–{pp(g('2023–2025','q10−q00','調整後差距'),0)[1:]} 個百分點，兩期一致；"
  f"原告端的差距則大多來自案件類型不同，控制後很小且隨勝負定義改變方向。第四，地區與年度差異大多可由案件組成解釋。")
P("這些結果描述的是律師代理「在哪裡」與「和什麼結果一起出現」，不能說明請律師會造成勝訴，也不能直接回答法律是否人人平等；機制需要閱讀判決等質性證據。")

# ===== 一、緒論 =====
H1("一、研究背景與研究問題")
H2("1.1 背景")
P("民事訴訟不強制委任律師，當事人可以自己出庭。律師是一種需要付費、而且分布不均的專業資源。如果有律師的一方較常得到有利結果，律師資源的分配就可能影響司法結果的分配。"
  "本專題原以「法律真的人人平等？」為題，想用公開的法院資料觀察這個問題。")
H2("1.2 研究問題")
TB([["問題", "內容", "對應章節"],
     ["RQ1 配置", "哪些案件條件下，特別常或特別少出現「只有原告有律師」或「只有被告有律師」？", "第四章（E0–E6）、第六章"],
     ["RQ2 結果", "在同類案件中，固定對方的代理狀態，一方有無律師的終結結果差多少？", "第五章"],
     ["RQ3 機制線索", "律師配置的樣態可能反映哪些需求或障礙？哪些需要質性證據？", "第六章"]], [26, 106, 40])
H2("1.3 題目")
P("原題「法律真的人人平等？」保留作為研究動機。由於資料只能回答律師代理與結果的關聯，正式題目收斂為「<b>誰有律師？臺灣地方法院民事第一審的律師代理配置與終結結果（2017–2025）</b>」。")
H2("1.4 本研究不做的事")
BL("不推論因果：資料無法排除「有理由的人才請律師」等自我選擇。",
   "不判斷個案公平與否：原告勝訴只代表請求被准許，不代表正義的一方獲勝。",
   "不分析當事人身分：一般民事案件沒有可用的身分欄位（簡報原先規劃的「原告／被告身分」無法執行）。")

# ===== 二、資料與前處理 =====
H1("二、資料與前處理")
H2("2.1 資料來源")
P("資料來自司法院資料開放平台的「終結案件資料」，下載 73 個壓縮檔（民國 106–109 年按年、110 年 1 月至 115 年 9 月按月），只取地方法院與簡易庭的民事訴訟事件。"
  "每一列是一件終結案件，以「法院＋案號年＋字別＋號碼」識別；欄位依官方「司法統計系統資料欄位說明」，共 43 欄。")
H2("2.2 前處理流程（A、B 組）")
TC("前處理步驟（數字引自 data_preprocessing/README.md）")
TB([["步驟", "做什麼", "為什麼", "結果"],
    ["A1 檔案盤點", "列出每個壓縮檔與內含文字檔", "確認沒有缺月", "73 個壓縮檔，全部期別齊全"],
    ["A2 資料解析", "依官方格式切成 43 欄；舊檔以 Big5-HKSCS 讀取", "舊檔含一般 Big5 沒有的罕用字", "1,337,083 筆紀錄，每筆都剛好 43 欄"],
    ["A3 案件識別與去重", "同一案號合併為一列，記錄重複類型", "同一案件可能有多份裁判書", "1,316,341 件；內容實質不同的僅 11 件"],
    ["A4 品質檢查", "律師欄、日期、金額等合法性", "避免錯誤值進入分析", "律師欄只有 0/1、日期全部合法、金額無 0 或負值"],
    ["A5 抽樣驗證", "抽 168 筆交由另一對話獨立核對", "確認解析程式沒有系統性錯誤", "168 筆 0 個欄位不一致；全量重新計數一致"],
    ["B1 一審篩選", "依官方案號字別表判斷審級", "研究對象是第一審", "非第一審 96,130 件排除"],
    ["B2 律師代理", "原告、被告是否有律師（0/1）", "四象限的基礎", "無缺值"],
    ["B3 終結情形", "最多 4 個標籤對照官方附表", "一件可能有多個結果", "見 2.4 節"],
    ["B4 金額", "訴訟標的金額與級距", "金額影響程序與代理", "見 2.4 節"],
    ["B5 案由", "原始案由歸類", "原始案由上萬種，無法直接分析", "見 2.4 節"],
    ["B6 不適用欄位", "標記只適用特定事件的欄位", "例如當事人身分只適用選舉事件", "不進入分析"]], [24, 52, 44, 52], fs=8.2)
H2("2.3 研究母體")
P("依小組的《研究母體設計》，母體分三層：M₀ 是研究期間內的第一審案件；M 是主要分析母體，排除性質不同的特殊事件；Mj 是實體勝敗子樣本，只保留有實體判決結果的案件。")
TC("母體對帳（逐案計算）")
rows = [["步驟", "排除件數", "剩餘件數"]]
for s, r in rec.iterrows():
    rows.append([s, "" if s.startswith("=") or r.排除件數 == 0 else n(r.排除件數), n(r.剩餘件數)])
TB(rows, [96, 36, 40])
P(f"M 共 {n(NM)} 件（2017–2022 年 {n(rec.loc['= M','2017–2022'])} 件為主分析期，2023–2025 年 {n(rec.loc['= M','2023–2025'])} 件為延伸期）；Mj 共 {n(NMJ)} 件。"
  "純移送管轄案件保留在 M（研究誰有律師時仍有意義），但不進入 Mj（沒有實體結果）。11 件內容實質衝突的重複案件採最新版本。")
H2("2.4 分類決策")
TC("主要分類決策（詳見 docs/決策紀錄_v1.pdf）")
TB([["項目", "決定", "理由"],
    ["實體勝敗（Mj）", "恰好一種實體結果（勝訴、敗訴、勝敗互見），可伴隨撤回等程序標籤", "只有 30 件結果互相矛盾；「部分撤回、其餘判決」約 2.6 萬件不應丟棄"],
    ["勝負定義", "三類：原告勝訴、原告敗訴、勝敗互見；二元比較主版本用「全勝」，另附「至少部分勝訴」", "勝敗互見約占兩成，硬併入任一方都會失真"],
    ["終結方式", "6 類，每案一個；和解、撤回優先於駁回、移送", "供描述與排除使用"],
    ["反訴", "保留並標記", "只占 0.6%，但律師配置特殊"],
    ["案由", "21 類（以清大平台分類為基礎），兩種損害賠償合併", "「(交通)」註記 2022 年前後不一致，分開會使兩期不可比"],
    ["金額", "7 級：10 萬、50 萬、150 萬、500 萬、1000 萬為界，另有「無金額」", "前三條界線對應小額、簡易、上訴第三審門檻"],
    ["程序與專業", "小額、簡易、通常；專業 8 類", "依官方字別"],
    ["探勘特徵", "案由、金額、程序、專業、法院類型、法院", "結果不放入探勘項目；年度只用來分層"]], [28, 80, 64], fs=8.2)
H2("2.5 資料限制")
BL("資料只有案件特徵，沒有當事人身分、所得、律師供給、法律扶助等資訊。",
   "律師代理是終結時的紀錄，無法得知何時委任。",
   "各法院登錄習慣可能不同（例如基隆小額案件代理率從 2017 年 0.1% 升到 2025 年 4.4%），法院間比較需保守。",
   "小組文件指出公開資料的撤回、和解件數少於官方統計，原因未證實；本研究不把這些結果當作主要比較對象。")

# ===== 三、方法 =====
H1("三、研究方法")
H2("3.1 四象限")
TB([["代碼", "名稱", "2017–2022", "2023–2025"],
    ["00", "雙方皆無律師", f"{qm['00%']:.1f}%", f"{qe['00%']:.1f}%"], ["01", "僅原告有律師", f"{qm['01%']:.1f}%", f"{qe['01%']:.1f}%"],
    ["10", "僅被告有律師", f"{qm['10%']:.1f}%", f"{qe['10%']:.1f}%"], ["11", "雙方皆有律師", f"{qm['11%']:.1f}%", f"{qe['11%']:.1f}%"]], [20, 52, 50, 50])
P("代碼第一碼是被告、第二碼是原告。研究重點是「只有一方有律師」的 01 和 10，因為這是雙方法律資源最不對等的情況。")
H2("3.2 研究流程")
TB([["階段", "做什麼", "目的"],
    ["E0 基準分布", "四象限的整體、年度與單一特徵分布", "建立比較基準，決定特徵與期間"],
    ["E1 門檻敏感度", "比較不同支持度與條件件數門檻", "決定門檻與條件長度"],
    ["E2 搜尋方法", "比較三種候選搜尋方案的結果、成本與涵蓋", "選擇正式方法"],
    ["E3 低頻配對", "分辨低頻規則是新資訊還是父條件的延伸", "找出有研究價值的規則"],
    ["E4 指標篩選", "比較排序指標的偏向，合併近似重複", "產生精選規則"],
    ["E5 配對品質", "逐案重算、逐年穩定、涵蓋與法律情境", "產出四象限配對主表"],
    ["E6 抽樣判斷", "壓力測試與實際試抽樣", "決定是否需要抽樣"],
    ["4A 司法結果", "固定對方代理狀態，比較有無律師的結果", "回答 RQ2"],
    ["4B 資源配置", "配置類型、金額、兩造相依、地區、時間", "回答 RQ3 並準備質性研究"]], [30, 84, 58])
H2("3.3 指標")
TB([["指標", "定義", "白話"],
    ["期望件數 e", "n(條件) × n(代理類別) ÷ N", "若條件與代理無關，預期會有幾件"],
    ["Lift", "實際件數 o ÷ e", "比預期多幾倍；1.5 以上為明顯集中，2/3 以下為明顯缺乏"],
    ["相對父條件 Lift", "(o＋0.5) ÷ (以少一項的父條件比例算出的期望＋0.5)", "多加這個條件，有沒有帶來新資訊"],
    ["保守強度", "兩期相對父條件 Lift 取對數絕對值的較小者", "兩期都明顯才排名靠前"],
    ["Ds", "(僅原告 − 僅被告) ÷ (僅原告＋僅被告)", "只有一方有律師時偏向哪一方"],
    ["OR（兩造相依）", "(n11 × n00) ÷ (n10 × n01)", "一方有律師時，另一方也有的傾向"]], [32, 70, 70])
P("本研究使用完整母體，計數沒有抽樣誤差，所以不以 p 值判斷顯著；改以效果量、最小件數與跨期重現來判斷結果是否可靠。所有門檻都在看結果前設定。")
H2("3.4 正式設定")
TB([["項目", "設定", "依據"],
    ["搜尋方案", "方案 C：以 FP-Growth 找條件（條件件數 ≥ 300），再計算四象限", "E1、E2"],
    ["條件長度", "最多 3 項（敏感度 4 項）", "E1：第 4 項幾乎沒有新資訊"],
    ["明顯", "Lift ≥ 1.5 或 ≤ 2/3", "預先設定"],
    ["新資訊", "相對父條件 Lift ≥ 1.5 或 ≤ 2/3，且父條件期望 ≥ 10", "E3、E4"],
    ["零共現", "o＝0 且父條件期望 ≥ 5", "E3"],
    ["排序", "保守強度", "E4"],
    ["近似重複", "案件 Jaccard ≥ 0.9 合併", "E4"],
    ["抽樣", "不抽樣", "E6"]], [28, 100, 44])

# ===== 四、探勘結果 =====
H1("四、律師代理配置的探勘結果（E0–E6）")
H2("4.1 基準分布（E0）")
FG("f_quad_year", "四象限比例的年度變化")
P(f"兩期間的整體分布相近，但「僅原告有律師」從 2021 年起逐年上升（{qm['01%']:.1f}% → {qe['01%']:.1f}%）。因此跨期比較時，每期都以自己的整體比例為基準。")
FG("f_single", "單一條件中，僅原告有（左）與僅被告有（右）最集中的條件（2017–2022）")
P("單一條件已呈現清楚樣態：只有原告有律師的案件集中在分割共有物、抵押權、所有權等財產案件；只有被告有律師的案件集中在醫療、消費、保險、金融等專業類別；信用卡及消費款幾乎沒有律師。")
H2("4.2 門檻與搜尋方法（E1、E2）")
P(f"傳統 FP-Growth 的最小支持度 0.1%（共現至少 714 件）只保留約 {e1_trad.loc['01','參考集合涵蓋率_集中%']:.0f}%（01）與 {e1_trad.loc['10','參考集合涵蓋率_集中%']:.0f}%（10）的明顯集中條件，"
  "而且會刪掉全部「件數不少，卻幾乎沒有某種代理」的條件。所以我們改以條件件數為門檻，再完整計算四象限。")
FG("f_stability", "條件件數與前後半期一致率（2017–2022 切成兩半）")
P("件數不到 100 的條件，「僅被告」約三成會在後半期方向反轉；300 件以上時一致率達 81–95%。因此正式門檻定為條件件數 ≥ 300，條件最多 3 項。")
c_ok = int(e2x.通過.astype(str).eq("True").sum())
P(f"E2 比較三種搜尋方案。相同門檻下，各方案與完整列舉的候選和件數完全相同（{c_ok}/{len(e2x)} 項核對通過）；每種方法只需 1–4 秒。"
  f"差別在找得到哪些條件：傳統門檻找到的明顯缺乏條件只有 {n(e2.loc[('A｜MinSup 0.1%（傳統）','01'),'明顯缺乏'])}／{n(e2.loc[('A｜MinSup 0.1%（傳統）','10'),'明顯缺乏'])} 個（01／10），"
  f"方案 C 有 {n(e2.loc[('C｜mmin=300（正式）','01'),'明顯缺乏'])}／{n(e2.loc[('C｜mmin=300（正式）','10'),'明顯缺乏'])} 個。")
FG("f_e2cross", "主分析期與延伸期的 Lift 比較（方案 C）")
H2("4.3 低頻與零共現（E3）")
P(f"方案 C 多找到的規則中，約 {parent_share*100:.0f}% 可以由少一項的父條件解釋。例如「信用卡＆某法院」少有律師，主要是因為信用卡案件本來就少有律師。"
  f"同時符合非冗餘、全體明顯、相對父條件明顯、延伸期同方向四項的「有研究價值」規則：僅原告 {val['01']} 條、僅被告 {val['10']} 條，其中多數是傳統門檻找不到的。")
FG("f_e3value", "規則分類：傳統門檻與方案 C 各自找到的規則")
P(f"{len(z0)} 個「預期至少 5 件、實際 0 件」的零共現條件，改以父條件比例重算後只剩 {len(z0b)} 個（信用卡＆基隆，僅原告有）。"
  "有研究價值的規則分兩型：「強化型」與整體同方向而更明顯；「反差型」在少有律師的類別中律師相對常見，例如信用卡案件中金額 50–150 萬者，僅原告有律師的比例是信用卡整體的近 6 倍。")
H2("4.4 指標選擇與精選規則（E4）")
FG("f_e4bias", "各排序指標前 50 名的偏向")
P("常用指標各有偏向：Lift 偏好極少件數的缺乏條件；Confidence 偏好整體比例較高的「僅原告」；Support、H-confidence 偏好十幾萬件的大條件。"
  "保守強度的前 50 名沒有跨期反轉，兩類代理各半，單一案由最多占 22%，因此作為正式排序。")
P(f"H-confidence 在本資料中所有規則都屬規模懸殊的模式（cross-support），只作診斷用。以案件 Jaccard ≥ 0.9 合併近似重複後，精選規則共 {len(sel)} 條（僅原告 {nsel.get('01',0)}、僅被告 {nsel.get('10',0)}）。")
H2("4.5 配對品質（E5）")
FG("f_yearly", "四條最強集中規則的逐年 Lift")
P(f"精選規則共用 {n_cond} 個條件。逐案重算的四象限件數與 E2 完全一致。逐年與父條件比較：{n_every} 條每年同方向、{n_one} 條只有一年例外、{n_multi} 條兩年以上不一致（多涉及特定法院）。"
  f"正式結果採前兩類共 <b>{n_formal} 條</b>，其餘留在主表並註記。")
P(f"強化型・集中的規則涵蓋 {cov01['占全部01%']:.1f}% 的僅原告案件與 {cov10['占全部10%']:.1f}% 的僅被告案件。正式主表見 results/四象限配對主表.csv。")
H2("4.6 是否需要抽樣（E6）")
s_max = stress.iloc[-1]
P(f"把搜尋範圍放到最大，全量計算仍只需數秒、記憶體約 0.7 GB。實際試抽樣：簡單隨機抽 10% 時，Recall {r10.Recall*100:.1f}%、Precision {r10.Precision*100:.1f}%，平均 {r10.方向顛倒數:.0f} 條規則方向顛倒；"
  f"四象限等量抽樣但不加權時 Recall 只有 {ru.Recall*100:.1f}%。全量計算沒有瓶頸，抽樣只會損失結果，所以<b>不抽樣</b>。")

FG("f_sampling", "抽樣設計與全量結果的比較")

# ===== 五、4A =====
H1("五、司法結果比較（4A）")
H2("5.1 方法")
P("在 Mj 中，固定對方的代理狀態，比較一方有無律師的結果比例，共四組：q01−q00、q11−q10（看原告全勝）、q10−q00、q11−q01（看被告全勝）。"
  "以「案由 × 金額 × 程序」分層，兩組各至少 30 件的層才比較，再依有律師組的件數加權，得到「調整後差距」。")
FG("f_4a", "四組比較的原始與調整後差距")
TC("四組比較（單位：百分點；正值＝有律師組較高）")
rows = [["比較", "看什麼", "2017–2022 原始", "2017–2022 調整後", "2023–2025 調整後"]]
for c, what in [("q10−q00", "原告沒律師時，被告有無律師 → 被告全勝"), ("q11−q01", "原告有律師時，被告有無律師 → 被告全勝"),
                ("q01−q00", "被告沒律師時，原告有無律師 → 原告全勝"), ("q11−q10", "被告有律師時，原告有無律師 → 原告全勝")]:
    rows.append([c, what, pp(g("2017–2022", c, "原始差距")), pp(g("2017–2022", c, "調整後差距")), pp(g("2023–2025", c, "調整後差距"))])
TB(rows, [20, 70, 26, 28, 28])
H2("5.2 結果")
part = a3[(a3.期間 == "2017–2022") & (a3.版本 == "主版本") & (a3.勝負定義 == "至少部分勝訴") & (a3.比較 == "q01−q00")].調整後差距.iloc[0]
BL(f"<b>被告端差距大而穩定</b>：被告有律師時，被告全勝比例高出約 20–29 個百分點；換勝負定義、排除反訴、加入法院分層等穩健性檢查，差距都在 +19.6 到 +36.5 之間。",
   f"<b>原告端差距多來自案件類型</b>：q01−q00 原始 {pp(g('2017–2022','q01−q00','原始差距'))}，控制後 {pp(g('2017–2022','q01−q00','調整後差距'))}；改用「至少部分勝訴」則為 {pp(part)}。方向隨定義改變。",
   "<b>沒有 Simpson's Paradox 方向反轉</b>，但原告端差距在分層後大幅縮小，主要由案由造成（只分案由就消除大部分差距）。")
FG("f_4a_strata", "不同分層方式下的差距")
H2("5.3 難案假設的檢驗")
P("小組的思路架構假設：請律師的多是勝負不明朗的案件，這能解釋原告有律師時勝率較低。我們用主分析期雙方無律師案件的原告全勝率，把「案由 × 金額」分為一面倒與較不明朗，並在看結果前把門檻定為 80/20。")
TB([["門檻", "一面倒", "較不明朗", "判讀"],
    ["80/20（預設）", pp(hard.loc[("80/20（預設）", "一面倒"), "調整後差距"]), pp(hard.loc[("80/20（預設）", "較不明朗"), "調整後差距"]), "較不明朗未縮小，不支持"],
    ["70/30（敏感度）", pp(hard.loc[[i for i in hard.index if i[0].startswith("70") and i[1] == "一面倒"][0], "調整後差距"]),
     pp(hard.loc[[i for i in hard.index if i[0].startswith("70") and i[1] == "較不明朗"][0], "調整後差距"]), "看似支持，但屬事後換門檻"]], [34, 30, 30, 78])
P("較不明朗的案件確實較常有律師，但主要推論在預設門檻下不成立，結論對門檻敏感，因此不作為主要發現。")

# ===== 六、4B =====
H1("六、法律資源配置（4B）")
FG("f_4b_map", "各案由的律師配置：密集度 × 單方方向（圓圈大小＝件數）")
types = pc.groupby("type").cause_group.apply(lambda s: "、".join(s))
TC("案由配置類型（2017–2022）")
TB([["類型", "案由"]] + [[t, v] for t, v in types.items()], [44, 128])
P(f"{int(pc.兩期同型.sum())}/{len(pc)} 個案由兩期類型相同。專業類別中，醫療的單方代理以被告為主（Ds −0.66），消費、保險、金融也偏被告。")
FG("f_4b_amount", "各金額級距的代理形態（2017–2022）")
P("每個案由內，代理率都隨金額上升；150 萬以上的案件以雙方皆有為主。可能的機制包括律師費相對於標的的比例、程序差異與案件複雜度，三者在資料中無法分開。")
d0, d1 = dep.iloc[0], dep.iloc[1]
P(f"<b>兩造相依</b>：原告有律師時，被告有律師的比例是 {d0['原告有律師時被告有律師%']:.0f}%，原告沒律師時只有 {d0['原告沒律師時被告有律師%']:.1f}%；"
  f"控制案由 × 金額 × 程序後 OR 仍為 {mh['2017–2022']:.1f}（延伸期 {mh['2023–2025']:.1f}）。")
FG("f_4b_courts", "控制案件組成後各法院的代理率（實際 ÷ 預期）", 150)
P(f"控制案件組成後，各法院只在 {oe.min():.2f}–{oe.max():.2f} 倍之間，兩期排序相關 {ct['兩期O/E相關'].iloc[0]:.2f}。離島與基隆偏低，臺東、花蓮偏高；可能反映律師供給、法律扶助或登錄習慣，資料無法區分。")
P(f"<b>時間變化</b>：至少一方有律師的比例上升 {dec.loc['至少一方有','總變化(百分點)']:.1f} 個百分點，其中 {dec.loc['至少一方有','案件組成改變']:.1f} 來自案件組成改變（小額欠款案件占比下降），"
  f"同類案件內只增加 {dec.loc['至少一方有','同類案件內變化']:.1f}（另有交互項 {dec.loc['至少一方有','交互與只出現一期的類別']:.1f}）。")
H2("6.1 機制假設與質性研究準備")
TB([["樣態", "可能機制（待驗證）", "需要的證據"],
    ["欠款類少有律師", "標的小、爭議少；原告多為機構", "判決中的原告類型、被告是否到庭"],
    ["物權財產類偏原告", "起訴方需整理產權與分割方案", "共有人數、是否有鑑定"],
    ["醫療、保險偏被告", "被告為醫院或保險公司，常態委任", "被告類型、是否為重複當事人"],
    ["高額雙方皆有", "爭點複雜；對方請律師後跟進", "委任時點、爭點數"],
    ["地區差異", "律師供給、法律扶助、登錄習慣", "各地律師數、法扶資料"]], [36, 66, 70])
P(f"我們從 8 種樣態各抽 10 件（共 {len(qs)} 件），附可在司法院裁判書系統查詢的案號，並預留編碼欄位（stage4B/4B_6_質性抽樣清單與編碼表.csv）。")

# ===== 七、討論 =====
H1("七、討論")
H2("7.1 綜合發現")
BL("<b>律師是稀缺且集中的資源</b>：約八成案件雙方都沒有律師；律師集中在高額、財產物權與專業類案件。",
   "<b>單方代理有清楚的方向</b>：財產物權類偏原告，醫療、保險等專業類偏被告，而且兩期穩定。",
   "<b>被告端的結果差距穩定</b>，原告端則主要反映案件組成；兩端不對稱。",
   "<b>地區與年度差異多半是組成效果</b>：直接比較原始代理率容易誤判。")
H2("7.2 可以說與不能說")
TB([["可以說", "不能說"],
    ["律師代理分布高度不均，且隨案由、金額有系統性差異", "法律不平等、司法偏袒有律師的一方"],
    ["被告有律師與被告全勝比例較高有穩定關聯", "請律師能提高勝訴率"],
    ["原告端差距在控制案件類型後很小", "原告請律師反而不利"],
    ["醫療、保險類的單方代理多為被告", "醫院、保險公司以資源壓制個人（資料沒有身分）"]], [86, 86])
H2("7.3 方法上的貢獻")
P("本研究顯示，在類別分布高度偏斜的司法資料上，傳統最小支持度門檻會系統性遺漏低頻但重要的樣態；以條件件數門檻搭配父條件比較與跨期驗證，可以在不抽樣的情況下得到穩健、可解釋的規則。")

# ===== 八、限制、文獻、後續 =====
H1("八、研究限制")
BL("<b>因果</b>：自我選擇（有理由才請律師）、案件難度、被告是否到庭等都無法控制。",
   "<b>資料內容</b>：沒有當事人身分、所得、律師品質與委任時點。",
   "<b>資料涵蓋</b>：公開資料的撤回、和解偏少，結論只適用於公開資料中的案件。",
   "<b>登錄差異</b>：法院之間可能有登錄習慣差異。",
   "<b>多重探索</b>：從大量條件中挑選最極端者容易高估；我們以跨期與逐年穩定降低這個風險，但無法完全排除。",
   "<b>驗證</b>：本稿數字尚未經獨立重算。")
H1("九、文獻回顧（待補）")
WARN("本節尚未撰寫。我們沒有逐一查證過的文獻，因此不列任何引用，請組員查找原文後補上。")
BL("民事訴訟中律師代理與訴訟結果的實證研究（國內外）。",
   "重複玩家（repeat player）與一次性當事人的理論與實證。",
   "法律扶助與司法近用（access to justice）。",
   "臺灣小額、簡易程序與律師代理的相關研究。",
   "關聯規則探勘中的低支持度問題、Lift 與 H-confidence、cross-support 模式。",
   "Simpson's Paradox 與分層分析在社會科學資料的應用。")
H1("十、後續工作")
TB([["工作", "內容", "建議負責"],
    ["獨立驗證", "依 docs/獨立驗證規格.md 另開對話重算主要數字", "E 組"],
    ["判決閱讀與編碼", "依 4B_6 清單閱讀 80 件判決並編碼", "具法律背景的組員"],
    ["Simpson's Paradox 正式識別", "依 4A 分層資料撰寫", "E 組"],
    ["文獻回顧", "依第九章方向查找", "F 組"],
    ["簡報更新", "移除當事人身分；更新資料來源與流程說明", "F 組"]], [36, 90, 46])
H1("附錄：檔案對照")
TB([["內容", "位置（Group 6 期末報告/）"],
    ["正式分析資料", "data/cases_M.parquet、data/transactions.jsonl.gz"], ["母體對帳與排除清單", "data/reconciliation.csv、data/excluded_cases.csv"],
    ["分類對照", "mappings/"], ["決策紀錄", "docs/決策紀錄_v1.pdf"], ["E0–E6 各實驗報告", "experiments/E0_E1_報告.pdf 至 E6_報告.pdf"],
    ["四象限配對主表與規則評估表", "results/"], ["4A、4B 報告與結果", "stage4A/、stage4B/"], ["程式（依編號執行）", "code/"], ["獨立驗證規格", "docs/獨立驗證規格.md"]], [70, 102])

# ---------------- PDF ----------------
def build_pdf(path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image, PageBreak, KeepTogether
    import matplotlib.pyplot as plt
    pdfmetrics.registerFont(TTFont("U", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf")); BLUE = colors.HexColor("#1b5fae")
    def st(nm, s, **k): k.setdefault("leading", s * 1.65); return ParagraphStyle(nm, fontName="U", fontSize=s, wordWrap="CJK", **k)
    S_ = {"p": st("b", 10.3, spaceAfter=5), "h1": st("h1", 15, spaceBefore=14, spaceAfter=6, textColor=BLUE, keepWithNext=1),
          "h2": st("h2", 11.8, spaceBefore=9, spaceAfter=3, keepWithNext=1), "bul": st("l", 10.3, leftIndent=13, bulletIndent=2, spaceAfter=2),
          "box": st("x", 10.3, backColor=colors.HexColor("#eef4fc"), borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=4, spaceAfter=10),
          "warn": st("w", 10.2, backColor=colors.HexColor("#fff4e5"), borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=4, spaceAfter=10),
          "cap": st("c", 9.2, textColor=colors.HexColor("#444444"), spaceBefore=2, spaceAfter=3, keepWithNext=1),
          "fcap": st("fc", 9.2, textColor=colors.HexColor("#444444"), alignment=1, spaceAfter=8)}
    out = []
    for b in DOC:
        k = b[0]
        if k == "title":
            out += [Spacer(1, 50 * mm), Paragraph(b[1], st("t", 28, alignment=1, spaceAfter=10)), Paragraph(b[2], st("t2", 14, alignment=1, spaceAfter=18)),
                    Paragraph(b[3], st("t3", 10.5, alignment=1, textColor=colors.HexColor("#555555")))]
        elif k == "h1":
            if b[1] == "摘要": out.append(PageBreak())
            out.append(Paragraph(b[1], S_["h1"]))
        elif k in ("h2", "p", "box", "warn", "cap"): out.append(Paragraph(b[1], S_[k]))
        elif k == "bul": out += [Paragraph(x, S_["bul"], bulletText="•") for x in b[1]]
        elif k == "tab":
            rows, w, fs = b[1], b[2], b[3]; cs = st("tc", fs, leading=fs * 1.5)
            t = Table([[Paragraph(str(c), cs) for c in r] for r in rows], colWidths=[x * mm for x in w], repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#bbbbbb")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef4fc")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]))
            out += [t, Spacer(1, 7)]
        elif k == "fig":
            f = FIG / f"{b[1]}.png"; a = plt.imread(f); w = b[3]
            out.append(KeepTogether([Image(str(f), width=w * mm, height=w * mm * a.shape[0] / a.shape[1]), Paragraph(b[2], S_["fcap"])]))
    def foot(c, d):
        if d.page == 1: return
        c.setFont("U", 8.5); c.setFillColor(colors.HexColor("#777777")); c.drawRightString(A4[0] - 18 * mm, 11 * mm, str(d.page))
        c.drawString(18 * mm, 11 * mm, "誰有律師？完整報告初稿（未經獨立驗證）")
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=19 * mm, title="誰有律師？完整報告初稿").build(out, onFirstPage=foot, onLaterPages=foot)

# ---------------- Word ----------------
def build_docx(path):
    from docx import Document
    from docx.shared import Pt, Mm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    FONT = "PingFang TC"
    d = Document(); sec = d.sections[0]; sec.page_height, sec.page_width = Mm(297), Mm(210)
    for m in ("left_margin", "right_margin"): setattr(sec, m, Mm(20))
    sec.top_margin = sec.bottom_margin = Mm(18)
    def setfont(run, size=None, bold=None, color=None):
        run.font.name = FONT; run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        if size: run.font.size = Pt(size)
        if bold is not None: run.bold = bold
        if color: run.font.color.rgb = RGBColor.from_string(color)
    for sn in ("Normal", "Heading 1", "Heading 2", "Title"):
        s = d.styles[sn]; s.font.name = FONT; s.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    d.styles["Normal"].font.size = Pt(10.5)
    def rich(par, text, size=None, color=None):
        for i, part in enumerate(re.split(r"</?b>", text)):
            if part: setfont(par.add_run(part), size, bold=(i % 2 == 1), color=color)
    def shade(par, fill):
        pPr = par._p.get_or_add_pPr(); shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), fill); pPr.append(shd)
    for b in DOC:
        k = b[0]
        if k == "title":
            for _ in range(6): d.add_paragraph()
            for txt, sz in [(b[1], 28), (b[2], 15), (b[3], 10.5)]:
                p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; setfont(p.add_run(txt), sz, bold=(sz == 28))
            d.add_page_break()
        elif k == "h1": p = d.add_heading(level=1); setfont(p.add_run(b[1]), 15, color="1B5FAE")
        elif k == "h2": p = d.add_heading(level=2); setfont(p.add_run(b[1]), 12, color="222222")
        elif k == "p": rich(d.add_paragraph(), b[1])
        elif k in ("box", "warn"): p = d.add_paragraph(); rich(p, b[1]); shade(p, "EEF4FC" if k == "box" else "FFF4E5")
        elif k == "cap": p = d.add_paragraph(); rich(p, b[1], 9.5, "444444")
        elif k == "bul":
            for x in b[1]: rich(d.add_paragraph(style="List Bullet"), x)
        elif k == "tab":
            rows, w, fs = b[1], b[2], b[3]; t = d.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
            for i, r in enumerate(rows):
                for j, c in enumerate(r):
                    cell = t.cell(i, j); cell.width = Mm(w[j] * 170 / sum(w)); par = cell.paragraphs[0]; rich(par, str(c), fs + .4)
                    if i == 0: shade(par, "EEF4FC")
            d.add_paragraph()
        elif k == "fig":
            d.add_picture(str(FIG / f"{b[1]}.png"), width=Mm(min(b[3], 165))); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; rich(p, b[2], 9.5, "444444")
    d.save(str(path))

build_pdf(OUT / "完整報告_初稿.pdf"); build_docx(OUT / "完整報告_初稿.docx")
print("圖", FN[0], "表", TN[0], "M", NM, "Mj", NMJ, "精選", len(sel), "正式", n_formal, "條件", n_cond)
