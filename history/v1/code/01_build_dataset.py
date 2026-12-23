"""正式分析資料：母體 M0/M/Mj、特徵、結果標籤、transactions。
輸入：../../data_preprocessing/deliverables/cases_master.parquet（只讀）
輸出：../data/、../mappings/
執行：python3 01_build_dataset.py（需 pandas、pyarrow）"""
from pathlib import Path
import gzip, json
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D, MP = ROOT / "data", ROOT / "mappings"
cm = pd.read_parquet(ROOT.parent / "data_preprocessing/deliverables/cases_master.parquet")
assert cm.case_key.is_unique
def csv(df, path): df.to_csv(path, index=False, encoding="utf-8-sig")

# ============ 1. 母體 ============
# 決定 D1：實質衝突的重複案件改用最晚上傳版本（主表已存此版本），不再排除，加註記。
m0_rules = {
    "非第一審": cm.first_instance_class.eq("非一審"),
    "審級待確認": cm.first_instance_class.eq("待確認"),
    "終結年不在2017–2025": ~cm.period.isin(["main", "extension"]),
}
m_rules = {
    "除權判決": cm.special_procedure.eq("除權判決"),
    "選舉訴訟": cm.special_procedure.eq("選舉訴訟"),
    "國家賠償": cm.official_case_group.eq("國賠－訴訟"),
    "純改分審理庭": cm.outcome_set.eq("改分審理庭"),
}
left = pd.Series(True, index=cm.index); reason = pd.Series("", index=cm.index); layer = pd.Series("", index=cm.index)
rec = [("主表全部案件", "", 0, len(cm))]
for rules, name in [(m0_rules, "M0"), (m_rules, "M")]:
    for r, mask in rules.items():
        drop = left & mask.fillna(False)
        reason[drop] = r; layer[drop] = "不屬M0" if name == "M0" else "屬M0、不屬M"
        left &= ~drop
        rec.append((f"排除：{r}", name, int(drop.sum()), int(left.sum())))
    rec.append((f"= {name}", name, 0, int(left.sum())))
d = cm[left].copy()

# ============ 2. 結果標籤 ============
SUB = {"勝訴": "原告勝訴", "敗訴": "原告敗訴", "勝敗互見": "勝敗互見"}
labs = d.outcome_seq.str.split(">").map(lambda L: [x for x in L if x])
sub = labs.map(lambda L: sorted({x for x in L if x in SUB}))
others = labs.map(lambda L: sorted({x for x in L if x not in SUB}))
n_sub = sub.map(len)
# 決定 D2：Mj＝恰有一種實體結果（可伴隨撤回、和解等其他標籤）；兩種以上實體結果互相矛盾，不納入。
in_mj = n_sub.eq(1)
result = sub.map(lambda L: SUB[L[0]] if len(L) == 1 else None)
# 決定 D3：全案終結方式（M 用），每案一個。
def mode(L, S):
    if S: return "實體判決"
    s = set(L)
    if s & {"和解", "調解成立"}: return "和解或調解"
    if "撤回" in s: return "撤回"
    if "裁定駁回" in s: return "裁定駁回"
    if "移送管轄" in s: return "移送管轄"
    return "其他"
term = [mode(L, S) for L, S in zip(labs, sub)]

# ============ 3. 特徵 ============
# 決定 D4：案由。
cause_map = {"損害賠償(侵權行為)": "損害賠償", "損害賠償(其他)": "損害賠償", "損害賠償(債務不履行)": "契約及違約",
             "婚姻及親屬": "其他", "再審及聲請程序": "其他", "國家賠償": "其他", "除權判決": "其他"}
cause = d.cause_group_draft.map(lambda x: cause_map.get(x, x))
# 決定 D5：金額級距（左開右閉；兩期間同一邊界）。
edges = [0, 1e5, 5e5, 1.5e6, 5e6, 1e7, np.inf]
labels = ["10萬以下", "10萬–50萬", "50萬–150萬", "150萬–500萬", "500萬–1000萬", "1000萬以上"]
amt_bin = pd.cut(d.amount_num, edges, labels=labels).astype(object).where(d.amount_num.notna(), "無金額")
# 決定 D6：程序與專業類別（依官方字別）。
proc = d.official_case_group.map({"民事第一審小額": "小額", "民事一審簡易": "簡易", "民事訴訟": "通常"})
assert proc.notna().all()
def specialty(w):
    for pre, lab in [("勞", "勞動"), ("重勞", "勞動"), ("保險", "保險"), ("建", "營建"), ("金", "金融"),
                     ("醫", "醫療"), ("消", "消費"), ("智", "其他專業"), ("海商", "其他專業"), ("國貿", "其他專業"), ("公", "其他專業")]:
        if w.startswith(pre): return lab
    return "一般"
spec = d.base_word.map(specialty)
CONT = ["續", "續小", "續簡", "重續", "勞續"]
MEDI = ["調訴", "調簡", "調小", "他調訴", "他調簡", "他調小", "仲訴", "仲簡"]
court = d.case_key.str.split("|").str[0]
quad = d.defendant_lawyer.astype(int).astype(str) + d.plaintiff_lawyer.astype(int).astype(str)
assert set(quad) <= {"00", "01", "10", "11"}
QNAME = {"00": "雙方皆無", "01": "僅原告有", "10": "僅被告有", "11": "雙方皆有"}

out = pd.DataFrame({
    "case_id": d.case_key, "period": d.period.map({"main": "2017–2022", "extension": "2023–2025"}),
    "end_year": d.end_year.astype(int), "end_date": d.end_date.dt.date,
    "court": court, "court_type": d.court_type, "case_word": d.case_key.str.split("|").str[2],
    "procedure": proc, "specialty": spec,
    "plaintiff_lawyer": d.plaintiff_lawyer.astype(int), "defendant_lawyer": d.defendant_lawyer.astype(int),
    "quadrant": quad, "quadrant_name": quad.map(QNAME),
    "cause_raw": d.raw_cause, "cause_group": cause, "cause_group_nthu": d.cause_group_draft,
    "amount": d.amount_num, "amount_bin": amt_bin, "amount_suspect": d.amount_num.gt(1e10),
    "outcome_sequence": d.outcome_seq, "n_substantive_labels": n_sub.values,
    "termination_mode": term, "in_Mj": in_mj.values, "result": result.values,
    "result_with_other_labels": (in_mj & others.map(len).gt(0)).values,
    "is_pure_transfer": d.outcome_set.eq("移送管轄"),
    "has_counterclaim": d.counterclaim.astype(int).eq(1), "counterclaim_outcome": d.raw_counterclaim_outcome.replace("", None),
    "is_remand": d.remand_round.ne(0), "is_continued_trial": d.base_word.isin(CONT), "is_mediation_arbitration": d.base_word.isin(MEDI),
    "dup_resolved_latest": d.conflict_kind.eq("substantive"),
}).reset_index(drop=True)
assert out.case_id.is_unique and not out.is_pure_transfer[out.in_Mj].any()
out.to_parquet(D / "cases_M.parquet", index=False)
out.sample(300, random_state=7).sort_values("case_id").to_csv(D / "sample_300.csv", index=False, encoding="utf-8-sig")

# 對帳表（剩餘件數依期間拆開；M0 以前的步驟期間欄留空，因期間外案件尚未排除）
r = pd.DataFrame(rec, columns=["步驟", "母體", "排除件數", "剩餘件數"])
r["2017–2022"] = pd.NA; r["2023–2025"] = pd.NA
mp = left & cm.period.eq("main"); ep = left & cm.period.eq("extension")
r.loc[r.步驟 == "= M", ["2017–2022", "2023–2025"]] = [int(mp.sum()), int(ep.sum())]
mj = [("排除：無實體結果（裁定駁回、純移送、撤回、和解等）", int(out.n_substantive_labels.eq(0).sum())),
      ("排除：兩種以上實體結果互相矛盾", int(out.n_substantive_labels.ge(2).sum()))]
rest = len(out)
for a, b in mj:
    rest -= b; r.loc[len(r)] = [a, "Mj", b, rest, pd.NA, pd.NA]
r.loc[len(r)] = ["= Mj", "Mj", 0, int(out.in_Mj.sum()), int((out.in_Mj & out.period.eq("2017–2022")).sum()), int((out.in_Mj & out.period.eq("2023–2025")).sum())]
assert rest == out.in_Mj.sum()
csv(r, D / "reconciliation.csv")

# 排除清單
ex = pd.DataFrame({"case_id": cm.case_key, "layer": layer, "reason": reason})[~left]
csv(ex, D / "excluded_cases.csv")
assert len(ex) + len(out) == len(cm)

# ============ 4. transactions ============
# 每案一行；items 為探勘用的「特徵=值」與唯一代理象限；結果另存，不放進 items。
FEAT = [("案由", "cause_group"), ("金額", "amount_bin"), ("程序", "procedure"), ("專業", "specialty"),
        ("法院類型", "court_type"), ("法院", "court")]
with gzip.open(D / "transactions.jsonl.gz", "wt", encoding="utf-8") as f:
    for row in out.itertuples(index=False):
        items = [f"{k}={getattr(row, c)}" for k, c in FEAT] + [f"代理={row.quadrant}"]
        f.write(json.dumps({"case_id": row.case_id, "period": row.period, "items": items,
                            "in_Mj": bool(row.in_Mj), "result": row.result, "termination_mode": row.termination_mode},
                           ensure_ascii=False) + "\n")

# ============ 5. 對照表 ============
def by_period(df, keys):
    t = df.groupby(keys + ["period"]).size().unstack("period", fill_value=0)
    t["合計"] = t.sum(axis=1); return t.reset_index()
x = out.assign(cause_draft=out.cause_group_nthu)
csv(by_period(x, ["cause_draft", "cause_group"]).sort_values("合計", ascending=False), MP / "cause_group_mapping.csv")
cn = out.groupby(["cause_raw", "cause_group"]).size().rename("件數").reset_index().sort_values("件數", ascending=False)
csv(cn, MP / "cause_raw_to_group.csv")
csv(by_period(out, ["amount_bin"]), MP / "amount_bins.csv")
w = d.base_word.rename("base_word").reset_index(drop=True)
csv(by_period(out.assign(base_word=w), ["base_word", "procedure", "specialty"]).sort_values("合計", ascending=False), MP / "procedure_mapping.csv")
om = by_period(out.assign(res=out.result.fillna("（不屬Mj）")), ["outcome_sequence", "termination_mode", "in_Mj", "res"]).sort_values("合計", ascending=False)
csv(om, MP / "outcome_mapping.csv")
csv(by_period(out, ["quadrant", "quadrant_name"]), MP / "quadrant_counts.csv")

print(r.to_string(index=False))
for c in ["termination_mode", "result", "cause_group", "amount_bin", "procedure", "specialty", "court_type", "quadrant"]:
    print("\n##", c); print(by_period(out, [c]).to_string(index=False))
print("\n法院數", out.court.nunique(), "| 衝突改用最新版", int(out.dup_resolved_latest.sum()), "| 金額可疑", int(out.amount_suspect.sum()),
      "| 反訴", int(out.has_counterclaim.sum()), "| Mj含其他標籤", int(out.result_with_other_labels.sum()))
