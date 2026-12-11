"""B1 規則：把「案號字別」拆開，再用官方字別表判斷是不是第一審。

一個原始字別的組成：  [司][地名][原][審] 基本字別 [更N]   （前綴順序不固定，見 strip_prefixes）
  - 字尾的「更N」「更(N)」「更」＝發回更審，拆到 remand_round（沒寫次數記 -1）。
  - 地名前綴依每個法院代碼從資料學習（北簡→北、竹北小→竹北）。「重」只有在三重簡易庭（SJEV）、
    而且整個字別不在官方表時才當地名：重簡→重＋簡；重訴在官方表裡，所以不拆（重＝重大）。
  - 司＝司法事務官、原＝原住民族專庭、審＝審查庭，記成旗標。

判斷層級（依序）：
  1. 查官方字別表 data/reference/case_word_tables/official_civil_case_words.csv
     （司法院「地方法院民事事件開放查詢字別表」2023 為主，101 年「案號字別及案件種類對照表」補充）。
     查的是「基本字別＋更」（例如 訴更一 查「訴更」），查不到再查基本字別。
       民事訴訟、國賠－訴訟、公職人員選舉、民事一審簡易、民事第一審小額 → 可確認一審
       民事二審、民事二審更審、民事第二審小額、民事第二審更審小額          → 非一審（二審）
       民事再審、第三人撤銷訴訟、民事抗告                                   → 非一審（附表1 另列的程序）
       民事一審調解、民事二審調解                                           → 待確認（調解不是訴訟）
  2. 兩份官方表都沒有：符合附表1 的非一審規則（含上／更／再／抗／撤）→ 非一審；否則 → 待確認。
  3. 「除」（除權判決）、「選」（選舉訴訟）依官方表是第一審，但性質特殊，另外標 special_procedure，
     由小組決定要不要納入分析。
"""

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_TABLE = ROOT / "data" / "reference" / "case_word_tables" / "official_civil_case_words.csv"

# 字尾的「更」，有或沒有次數都算（訴更一、訴更(一)、訴更）。只有「更」沒有次數時 remand_round = -1。
REMAND_RE = re.compile(r"更(?P<n>[一二三四五六七八九十]+|\d+|[（(][一二三四五六七八九十\d]+[)）])?$")
CN_NUM = {c: i for i, c in enumerate("一二三四五六七八九十", start=1)}

# 看起來像「X簡」「X小」前面的 1–2 個字，但其實是案件種類字、不是地名
TYPE_TOKENS = {"勞", "建", "國", "保險", "醫", "消", "金", "原", "再", "聲", "審", "司", "智", "海商",
               "重", "簡", "小", "抗", "上", "附民", "移", "調", "續", "除", "選", "訴"}

# 件數太少、學不到的兩字地名，手動補上
PLACE_ALIASES = {"PCEV": ["板橋"]}

GROUP_LEVEL = {
    "民事訴訟": ("可確認一審", "一審"), "國賠－訴訟": ("可確認一審", "一審"),
    "公職人員選舉": ("可確認一審", "一審"), "民事一審簡易": ("可確認一審", "一審"),
    "民事第一審小額": ("可確認一審", "一審"),
    "民事二審": ("非一審", "二審"), "民事二審更審": ("非一審", "二審"),
    "民事第二審小額": ("非一審", "二審"), "民事第二審更審小額": ("非一審", "二審"),
    "民事再審": ("非一審", "再審"), "第三人撤銷訴訟": ("非一審", "第三人撤銷訴訟"),
    "民事抗告": ("非一審", "抗告"),
    "民事一審調解": ("待確認", "調解"), "民事二審調解": ("待確認", "調解"),
}

# 依官方表是第一審、但性質特殊的程序（小組決定要不要納入）
SPECIAL_PROCEDURES = {"除": "除權判決", "除更": "除權判決", "選": "選舉訴訟", "選更": "選舉訴訟"}


def load_official_table(path=OFFICIAL_TABLE):
    """{字別: (案件種類, 說明, 來源)}；同一個字別出現兩次時用第一次（2023 表優先）。"""
    table = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            table.setdefault(r["word"], (r["case_group"], r["description"], r["source"]))
    return table


OFFICIAL = load_official_table()


def remand_round(word):
    m = REMAND_RE.search(word)
    if not m or m.start() == 0:  # 整個字別就是「更」時，不算字尾
        return word, 0
    if m["n"] is None:
        return word[:m.start()], -1
    n = m["n"].strip("（()）")
    if n.isdigit():
        r = int(n)
    elif n == "十":
        r = 10
    elif len(n) == 1:
        r = CN_NUM[n]
    else:  # 例如 十一
        r = 10 + CN_NUM.get(n[-1], 0) if n.startswith("十") else CN_NUM.get(n[0], 0) * 10 + CN_NUM.get(n[-1], 0)
    return word[:m.start()], r


def strip_prefixes(word, places):
    """回傳 (基本字別, 旗標)。places：這個法院代碼可用的地名前綴（長的排前面）。"""
    flags = {"judicial_officer": False, "place": "", "indigenous": False, "pre_review": False}
    changed = True
    while changed and word:
        changed = False
        if word.startswith("司") and len(word) > 1:
            flags["judicial_officer"], word, changed = True, word[1:], True
            continue
        if not flags["place"]:
            for p in places:
                # 地名同時也是案件種類字（例如三重的「重」）時，如果整個字別本身就在官方表
                # （重訴、重勞訴、重國），就不拆：這裡的「重」是「重大」。
                if p in TYPE_TOKENS and word in OFFICIAL:
                    continue
                if word.startswith(p) and len(word) > len(p):
                    flags["place"], word, changed = p, word[len(p):], True
                    break
            if changed:
                continue
        if word.startswith("原") and len(word) > 1:
            flags["indigenous"], word, changed = True, word[1:], True
            continue
        if word.startswith("審") and len(word) > 1:
            flags["pre_review"], word, changed = True, word[1:], True
    return word, flags


def procedure_by_rule(base):
    """附表1（地方法院民事訴訟事件終結情形表）的字別規則：基本字別屬於哪一段。"""
    if "再" in base:          # 「再簡上」「再小上」「再簡抗」「再小抗」都屬再審
        return "再審"
    if "撤" in base:
        return "第三人撤銷訴訟"
    if "上" in base:
        return "二審"
    if "更" in base:
        return "更審"
    if "抗" in base:
        return "抗告"
    return "一審"


def classify(base, rnd):
    """回傳 (類別, 依據, 官方案件種類, 層級, 特殊程序)。"""
    keys = ([base + "更"] if rnd != 0 else []) + [base]
    for key in keys:
        if key in OFFICIAL:
            group, desc, source = OFFICIAL[key]
            cls, level = GROUP_LEVEL.get(group, ("待確認", "其他"))
            basis = f"{source}：「{key}」列在「{group}」（{desc}）"
            return cls, basis, group, level, SPECIAL_PROCEDURES.get(key, "")
    sec = procedure_by_rule(base)
    if sec != "一審":
        return "非一審", f"官方表未列；依附表1 規則屬「{sec}」", "", sec, ""
    return "待確認", "官方表未列，也不符合附表1 的非一審規則", "", "", ""


def _is_place(p, court):
    """候選前綴裡不能有任何案件種類字才算地名。例外：「重」在簡易庭（..EV）是三重。"""
    tokens = TYPE_TOKENS - {"重"} if court.endswith("EV") else TYPE_TOKENS
    return all(ch not in tokens for ch in p) and p not in tokens


def learn_places(word_counts_by_court, min_count=20):
    """{法院代碼: {字別: 件數}} → {法院代碼: [地名前綴，長的排前面]}
    規則：「P簡」「P小」合計至少 min_count 件、P 是 1–2 個字、而且不是案件種類字，P 就是地名。"""
    out = {}
    for court, wc in word_counts_by_court.items():
        cand = {}
        for w, n in wc.items():
            for suffix in ("簡", "小"):
                if w.endswith(suffix) and 1 <= len(w) - 1 <= 2:
                    p = w[:-1]
                    if _is_place(p, court):
                        cand[p] = cand.get(p, 0) + n
        learned = {p for p, n in cand.items() if n >= min_count} | set(PLACE_ALIASES.get(court, []))
        out[court] = sorted(learned, key=len, reverse=True)
    return out


def parse_word(word, places):
    base0, rnd = remand_round(word)
    base, flags = strip_prefixes(base0, places)
    cls, basis, group, level, special = classify(base, rnd)
    if flags["pre_review"]:
        basis += "；字別含「審」前綴（官方表沒有這個前綴，依去掉前綴後的字別判斷）"
    return {"base_word": base, "remand_round": rnd, "procedure_rule": procedure_by_rule(base),
            "official_case_group": group, "case_level": level, "special_procedure": special,
            "class_by_rule": cls, "basis": basis, **flags}
