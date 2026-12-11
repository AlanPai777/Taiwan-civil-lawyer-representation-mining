"""B3 規則：依官方附表 1（地方法院民事訴訟事件終結情形表）處理終結情形標籤。

  norm_label：統一寫法（全形轉半形、統一破折號、去掉「(前審)」和法條註記），只用來比對，原始值不改。
  APPENDIX1：附表 1 每個標籤屬於哪幾段（一審、二審、更審、再審、抗告、第三人撤銷訴訟）。
  FIRST_ONLY：只出現在一審段的標籤；HIGHER_ONLY：只出現在一審以外各段的標籤。
附表 1 存在 data/reference/appendix1_district_civil_outcomes.csv。
"""

import csv
import re
import unicodedata

import sys
from pathlib import Path

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir()]  # tools/*/

from common import REFERENCE

_LAW_NOTE = re.compile(r"\((?:[^()]*?(?:法|條)[^()]*?)\)")


def norm_label(s):
    """Normalize a 終結情形 label for comparison only (the raw value is always kept).
    NFKC (full-width -> half-width), unify dashes, drop '(前審)' and legal-citation notes such as
    '(民訴法第504條)'. Keeps other parentheses, e.g. '裁定終結(家事法33或36條)' loses only the note."""
    if s is None:
        return ""
    t = unicodedata.normalize("NFKC", s).strip()
    t = t.replace("－", "-").replace("—", "-").replace("–", "-")
    t = t.replace("(前審)", "")
    t = _LAW_NOTE.sub("", t)
    return t.strip()


def load_appendix1():
    """{normalized label: set(sections)} from data/reference/appendix1_district_civil_outcomes.csv"""
    out = {}
    with open(REFERENCE / "appendix1_district_civil_outcomes.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sec = r["section"].split("（")[0]
            out.setdefault(norm_label(r["label"]), set()).add(sec)
    return out


APPENDIX1 = load_appendix1()
FIRST_ONLY = {lab for lab, secs in APPENDIX1.items() if secs == {"一審"}}
HIGHER_ONLY = {lab for lab, secs in APPENDIX1.items() if "一審" not in secs}
