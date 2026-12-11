"""共用設定：各步驟共用的路徑、官方欄位清單和小工具。

  - 路徑：ROOT（final_project/）、RAW、INTERIM、REFERENCE、DELIV（deliverables/）、MASTER（主表）。
  - FIELDS：地院民事訴訟事件檔（控制碼 0）的 43 個官方欄位，順序依司法院《司法統計系統資料欄位說明》
    一、地院民事訴訟事件檔（一）資料說明。欄名是 raw_<名稱>，永遠存原始字串，不轉型。
  - decode_bytes：先用 UTF-8 解碼（113 年起），失敗再用 Big5-HKSCS（106–112 年）。
  - save_csv：同時寫出 UTF-8 版（deliverables/…）和 Excel 用的 UTF-8-SIG 版（deliverables/excel/…）。
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # project root (this file: tools/shared/common.py)
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
REFERENCE = ROOT / "data" / "reference"
CIVIL_TXT = INTERIM / "civil_txt"

# Deliverables only (no code, no intermediate files). Sub-folders:
#   mappings/    the five 對照與檢查檔 required by the work spec
#   summaries/   data summaries for team decisions
#   review/      lists the team must look at (duplicates, case words, coverage)
#   validation/  independent check records
#   excel/       UTF-8-SIG copies of every CSV above (same sub-paths), for opening in Excel
DELIV = ROOT / "deliverables"
MASTER = DELIV / "cases_master.parquet"


PERIODS = ["main", "extension"]  # main = 2017–2022, extension = 2023–2025 (by 全案終結日期)


def by_period(df, col):
    """Count cases per value of col, one column per period, sorted by total."""
    t = df.groupby([col, "period"]).size().unstack(fill_value=0).reindex(columns=PERIODS, fill_value=0)
    t["total"] = t.sum(axis=1)
    return t.sort_values("total", ascending=False).reset_index()


def save_csv(df, rel, index=False):
    """Write df to deliverables/<rel> (UTF-8) and deliverables/excel/<rel> (UTF-8-SIG)."""
    for base, enc in ((DELIV, "utf-8"), (DELIV / "excel", "utf-8-sig")):
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=index, encoding=enc)

# (official number, column name, official Chinese name)
FIELDS = [
    (1, "raw_ctrl", "控制碼"),
    (2, "raw_court_name", "法院別"),
    (3, "raw_case_year", "案號-年"),
    (4, "raw_case_word", "案號-字別"),
    (5, "raw_case_no", "案號-號"),
    (6, "raw_cause", "案由"),
    (7, "raw_judge1", "法官名1"),
    (8, "raw_judge2", "法官名2"),
    (9, "raw_judge3", "法官名3"),
    (10, "raw_orig_court", "原審(前審或確定)法院"),
    (11, "raw_orig_case_year", "原審(前審或確定)案號-年"),
    (12, "raw_orig_case_word", "原審(前審或確定)案號-字別"),
    (13, "raw_orig_case_no", "原審(前審或確定)案號-號"),
    (14, "raw_plaintiff_lawyer", "原告/上訴人是否有律師訴訟代理"),
    (15, "raw_defendant_lawyer", "被告/被上訴人是否有律師訴訟代理"),
    (16, "raw_end_y", "全案終結日期-年"),
    (17, "raw_end_m", "全案終結日期-月"),
    (18, "raw_end_d", "全案終結日期-日"),
    (19, "raw_outcome1", "全案終結情形1"),
    (20, "raw_outcome2", "全案終結情形2"),
    (21, "raw_outcome3", "全案終結情形3"),
    (22, "raw_outcome4", "全案終結情形4"),
    (23, "raw_appealable", "得上訴"),
    (24, "raw_not_appealable", "不得上訴"),
    (25, "raw_can_kangao", "得抗告"),
    (26, "raw_cannot_kangao", "不得抗告"),
    (27, "raw_counterclaim", "被告是否反訴"),
    (28, "raw_counterclaim_outcome", "反訴終結情形"),
    (29, "raw_subject_type", "訴訟標的類別"),
    (30, "raw_subject_amount", "訴訟標的金額"),
    (31, "raw_cedaw", "裁判內容出現「消除對婦女一切形式歧視公約」"),
    (32, "raw_crc", "裁判內容出現「兒童權利公約」"),
    (33, "raw_two_covenants", "裁判內容出現「兩人權公約」"),
    (34, "raw_crpd", "裁判內容出現「身心障礙者權利公約」"),
    (35, "raw_sc_agency_type", "被請求機關之機關類別（國賠適用）"),
    (36, "raw_sc_comp_type", "賠償類別（國賠適用）"),
    (37, "raw_sc_court_duty", "賠償機關如為法院時之義務歸屬（國賠適用）"),
    (38, "raw_election_office", "公職類別（選罷適用）"),
    (39, "raw_election_type", "選舉類別（選罷適用）"),
    (40, "raw_plaintiff_identity", "原告身分（選罷適用）"),
    (41, "raw_defendant_identity", "被告身分（選罷適用）"),
    (42, "raw_appellant_type", "上訴或抗告人別（上訴或抗告適用）"),
    (43, "raw_jid", "裁判書ID"),
]
RAW_COLS = [c for _, c, _ in FIELDS]
N_FIELDS = len(FIELDS)  # 43; a valid line splits into 44 tokens (trailing '!')


def decode_bytes(raw: bytes):
    """UTF-8 first (113 年起); otherwise Big5-HKSCS (106–112 年). Returns (text, encoding, n_replaced)."""
    try:
        return raw.decode("utf-8"), "utf-8", 0
    except UnicodeDecodeError:
        text = raw.decode("big5hkscs", errors="replace")
        return text, "big5hkscs", text.count("�")
