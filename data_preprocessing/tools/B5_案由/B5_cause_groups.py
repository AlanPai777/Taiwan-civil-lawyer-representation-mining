"""B5 案由：案由（官方欄 6）。

原始案由保留；新增：
  cause_norm             統一寫法（NFKC 全形轉半形、去掉空白）
  cause_maybe_truncated  案由欄最多 40 bytes，太長的 Big5 案由可能被切掉
  cause_group_draft      候選分類＝清大裁判書實證研究平台的 27 類「案由（訴訟種類）」，
                         依司法院統計處「地方法院民事第一審終結事件訴訟種類」訂的
  cause_group_source     清大對照：這個案由在清大平台上就是這一類
                           （data/reference/nthu_platform/nthu_cause_category_samples.csv，
                            由 B5_fetch_nthu_cause_categories.py 取得）
                         關鍵字補充：清大平台沒出現過，用下面的 NTHU_FALLBACK_RULES 分類
                           （拿清大的對照來測，依件數算和清大一致 99.93%）
  cause_group_own_draft  我們先前自訂的 18 類（OWN_RULES），只保留作對照
所有分類都是草案，要小組確認。

由 tools/B_合併輸出/ 的程式呼叫。
"""

import csv
import re
import unicodedata

import pandas as pd

from common import PERIODS, REFERENCE, save_csv

NTHU_SAMPLES = REFERENCE / "nthu_platform" / "nthu_cause_category_samples.csv"

# Ordered (first match wins), mirroring the precedence seen on the NTHU platform, e.g.
# 國家賠償(交通) -> 國家賠償; 給付保險金(交通) -> 侵權行為; 除權判決（票據）-> 票據; 清償電信費 -> 借貸.
NTHU_FALLBACK_RULES = [
    ("國家賠償", r"國家賠償"),
    ("損害賠償(侵權行為)", r"交通|侵權"),
    ("損害賠償(債務不履行)", r"債務不履行"),
    ("損害賠償(其他)", r"損害賠償|賠償損害|賠償金|請求賠償"),
    ("票據", r"票款|本票|支票|票據"),
    ("除權判決", r"除權"),
    ("信用卡及消費款", r"信用卡|簽帳卡|現金卡|消費款"),
    ("公寓大廈管理費", r"管理費"),
    ("婚姻及親屬", r"離婚|扶養|贍養|婚姻"),
    ("公司事件", r"股東|公司"),
    ("委任", r"委任"),
    ("借貸", r"借款|借貸|貸款|清償債務|清償"),
    ("公用事業費用", r"電信|電話費|電費|水費|瓦斯|停車"),
    ("僱傭及勞動", r"工資|薪資|資遣|退休金|僱傭|職業災害|加班|勞工|勞動"),
    ("繼承", r"遺產|繼承"),
    ("分割共有物", r"共有物"),
    ("抵押權", r"抵押"),
    ("再審及聲請程序", r"^聲請|^再審|支付命令再審"),
    ("強制執行事件", r"債務人異議|分配表|拍賣|強制執行"),
    ("租賃", r"租金|租賃|押租"),
    ("所有權及占有", r"遷讓房屋|拆屋|還地|返還土地|返還房屋|所有權|地上物|地上權|占有|不動產"),
    ("承攬", r"工程|承攬"),
    ("保險事件", r"保險"),
    ("買賣", r"價金|貨款|買賣"),
    ("不當得利", r"不當得利"),
    ("契約及違約", r"契約|違約"),
]

OWN_RULES = [  # earlier 18-group draft, kept for comparison only
    ("交通事故損害賠償", r"交通"),
    ("國家賠償", r"國家賠償"),
    ("強制執行異議之訴", r"異議之訴"),
    ("勞動", r"工資|薪資|資遣|退休金|僱傭|職業災害|加班|勞工|勞動"),
    ("繼承遺產", r"遺產|繼承|遺囑|特留分"),
    ("不動產物權", r"分割共有物|拆屋|還地|土地|所有權移轉|塗銷|抵押權|通行權|地上物|地上權|不動產|袋地|界址"),
    ("租賃", r"租金|遷讓房屋|租賃|押租|租佃|返還房屋"),
    ("票據", r"票款|本票|支票|票據"),
    ("金融消費借貸", r"借款|借貸|信用卡|簽帳卡|現金卡|消費款|清償債務|貸款"),
    ("電信與其他服務費", r"電信|電話費|電費|服務費|停車|管理費|水費|瓦斯"),
    ("承攬工程", r"工程款|承攬|工程"),
    ("買賣", r"價金|貨款|買賣"),
    ("保險", r"保險"),
    ("醫療", r"醫療|醫院"),
    ("不當得利", r"不當得利"),
    ("契約履行與違約", r"履行契約|履行協議|違約金|契約|協議|代墊|投資款|會款|款項|報酬"),
    ("侵權損害賠償(一般)", r"損害賠償|侵權"),
]


def norm_cause(s):
    return unicodedata.normalize("NFKC", s).replace(" ", "").replace("　", "")


def first_match(cause, rules):
    for group, pat in rules:
        if re.search(pat, cause):
            return group, pat
    return "其他", ""


def load_nthu_samples():
    """{cause_norm: NTHU category}; if a cause were seen under two categories, keep the larger count."""
    best = {}
    with open(NTHU_SAMPLES, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c, n = norm_cause(r["raw_cause"]), int(r["count_in_those_courts"])
            if c not in best or n > best[c][1]:
                best[c] = (r["nthu_category"], n)
    return {c: cat for c, (cat, _) in best.items()}


def nthu_group(cause, samples):
    """(group, source, rule)"""
    if cause in samples:
        return samples[cause], "清大對照", ""
    g, pat = first_match(cause, NTHU_FALLBACK_RULES)
    return g, "關鍵字補充", pat


def add_columns(cases):
    raw = cases.raw_cause.fillna("")
    cases["cause_norm"] = raw.map(norm_cause)
    blen = raw.map(lambda s: len(s.encode("big5hkscs", errors="replace")))
    cases["cause_maybe_truncated"] = (blen >= 39) | raw.str.contains("�", regex=False)
    samples = load_nthu_samples()
    uniq = cases.cause_norm.unique()
    g = {c: nthu_group(c, samples) for c in uniq}
    cases["cause_group_draft"] = cases.cause_norm.map(lambda c: g[c][0])
    cases["cause_group_source"] = cases.cause_norm.map(lambda c: g[c][1])
    own = {c: first_match(c, OWN_RULES)[0] for c in uniq}
    cases["cause_group_own_draft"] = cases.cause_norm.map(own)
    return cases


def write_summary(cm, ready):
    samples = load_nthu_samples()
    causes = ready.groupby("cause_norm").agg(n=("case_key", "size"),
                                             n_maybe_truncated=("cause_maybe_truncated", "sum"),
                                             raw_variants=("raw_cause", lambda s: " | ".join(sorted(set(s))[:5])))
    causes = causes.reset_index()
    g = causes.cause_norm.map(lambda c: nthu_group(c, samples))
    causes["candidate_group"] = [x[0] for x in g]
    causes["group_source"] = [x[1] for x in g]
    causes["matched_fallback_rule"] = [x[2] for x in g]
    causes["own_draft_group"] = causes.cause_norm.map(lambda c: first_match(c, OWN_RULES)[0])
    per = ready.groupby(["cause_norm", "period"]).size().unstack(fill_value=0).reindex(columns=PERIODS, fill_value=0)
    causes = causes.merge(per.reset_index(), on="cause_norm")
    causes["status"] = "草案"
    save_csv(causes.sort_values("n", ascending=False), "mappings/case_type_mapping.csv")

    rules = ([{"rule_set": "清大類別補充規則（只用在清大沒對照的案由）", "order": i + 1, "group": gname, "regex": p}
              for i, (gname, p) in enumerate(NTHU_FALLBACK_RULES)]
             + [{"rule_set": "清大類別補充規則（只用在清大沒對照的案由）", "order": len(NTHU_FALLBACK_RULES) + 1,
                 "group": "其他", "regex": "(no rule matched)"}]
             + [{"rule_set": "我們先前的 18 類草案（僅供對照）", "order": i + 1, "group": gname, "regex": p}
                for i, (gname, p) in enumerate(OWN_RULES)])
    save_csv(pd.DataFrame(rules), "summaries/B5_cause_group_rules.csv")

    dist = (ready.groupby(["cause_group_draft", "cause_group_source", "period"]).size()
            .unstack(fill_value=0).reindex(columns=PERIODS, fill_value=0).reset_index())
    dist["total"] = dist[PERIODS].sum(axis=1)
    save_csv(dist.sort_values("total", ascending=False), "summaries/B5_cause_group_distribution.csv")
    save_csv(pd.crosstab(ready.cause_group_own_draft, ready.cause_group_draft).reset_index(),
             "summaries/B5_own_draft_vs_nthu_category.csv")
    save_csv(causes[causes.candidate_group == "其他"].sort_values("n", ascending=False),
             "review/B5_cause_unclassified.csv")
