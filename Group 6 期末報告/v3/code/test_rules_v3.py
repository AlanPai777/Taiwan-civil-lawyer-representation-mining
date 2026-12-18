"""v3 新增函式的單元測試：條件式 Fisher 精確檢定（單尾）、Holm、BH，以及 classify_E3 的檢定開關。

輸入：無（只用小型人工資料）
輸出：無（pytest 結果）
執行：cd "Group 6 期末報告/v3/code" && python3 -m pytest -q -p no:cacheprovider test_rules_v3.py
"""
import numpy as np, pandas as pd
import pytest
from scipy.stats import fisher_exact
from rules import fisher_one_sided, holm, bh, build_master, classify_E3, Q


# ---------- Fisher 單尾 p 值＝scipy fisher_exact ----------
@pytest.mark.parametrize("a,nz,pq,pn", [(30, 100, 200, 1000), (10, 100, 200, 1000), (0, 50, 5, 400), (50, 50, 60, 500), (12, 300, 25, 356939)])
@pytest.mark.parametrize("greater", [True, False])
def test_fisher_matches_scipy(a, nz, pq, pn, greater):
    table = [[a, nz - a], [pq - a, (pn - nz) - (pq - a)]]          # 列：符合 z／符合 P 但不符合 z；欄：屬 q／不屬 q
    want = fisher_exact(table, alternative="greater" if greater else "less")[1]
    assert fisher_one_sided(a, nz, pq, pn, greater) == pytest.approx(want, rel=1e-9, abs=1e-300)


def test_fisher_direction():
    assert fisher_one_sided(40, 100, 200, 1000, True) < 0.001       # 明顯集中：右尾很小
    assert fisher_one_sided(40, 100, 200, 1000, False) > 0.999      # 同一張表的左尾接近 1


# ---------- Holm、BH ＝手算 ----------
def test_holm_by_hand():
    # 排序後 0.01、0.03、0.04，m＝3：0.03、0.06、0.04 → 累積最大值 0.03、0.06、0.06
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_bh_by_hand():
    # 0.01×3/1＝0.03、0.03×3/2＝0.045、0.04×3/3＝0.04 → 由後往前取最小值 0.03、0.04、0.04
    np.testing.assert_allclose(bh([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])


def test_nan_not_counted_and_capped():
    h = holm([0.02, np.nan, 0.5]); b_ = bh([0.02, np.nan, 0.5])
    assert np.isnan(h[1]) and np.isnan(b_[1])
    np.testing.assert_allclose(h[[0, 2]], [0.04, 0.5])            # m＝2，不是 3
    assert (np.nan_to_num(holm([0.9, 0.8, 0.7]), nan=0) <= 1).all()


def test_holm_at_least_as_strict_as_bh():
    rng = np.random.default_rng(0); p = rng.uniform(0, 0.01, 50)
    assert (holm(p) >= bh(p) - 1e-12).all()


# ---------- classify_E3：檢定開關 ----------
def _toy():
    """兩個特徵 A、B。條件 A=1&B=1 在兩段都明顯集中於 01，且件數夠多，檢定一定通過。"""
    rows = []
    for a in "12":
        for bb in "12":
            strong = a == "1" and bb == "1"
            n = 2000; n01 = 900 if strong else 100
            rows.append({"A": a, "B": bb, "n00": n - n01 - 100, "n01": n01, "n10": 50, "n11": 50})
    base = pd.DataFrame(rows); out = []
    for feats in [["A"], ["B"], ["A", "B"]]:
        g = base.groupby(feats)[[f"n{q}" for q in Q]].sum().reset_index()
        g["condition"] = g[feats].apply(lambda r: " & ".join(f"{f}={r[f]}" for f in feats), axis=1)
        g["k"] = len(feats); g["features"] = "+".join(feats); out.append(g[["condition", "k", "features"] + [f"n{q}" for q in Q]])
    c = pd.concat(out, ignore_index=True); c["n_z"] = c[[f"n{q}" for q in Q]].sum(axis=1)
    N = int(base[[f"n{q}" for q in Q]].sum().sum()); nq = {q: int(base[f"n{q}"].sum()) for q in Q}
    return c, N, nq


def test_classify_E3_switch():
    c, N, nq = _toy(); b = {q: nq[q] / N for q in Q}
    P = build_master(c, c, b, b, mmin=300, kmax=2)
    D0 = classify_E3(P, N, b, b, mmin=300, test=False)
    D1 = classify_E3(P, N, b, b, mmin=300, test=True, N2=N, nq2=nq)
    assert "sel_holm_pass" not in D0 and D0.sel_p.isna().all()          # 關閉時不做檢定
    assert set(D1.value_class[D1.value_class == "有研究價值"].index) <= set(D0.value_class[D0.value_class == "有研究價值"].index)
    r = D1[(D1.condition == "A=1 & B=1") & (D1.target == "01")].iloc[0]
    assert r.sel_in_family and r.sel_holm_pass and r.value_class == "有研究價值"
    with pytest.raises(ValueError):
        classify_E3(P, N, b, b, mmin=300, test=True)                       # 缺 N2、nq2 要報錯


def test_failed_test_gets_own_class():
    """把 Holm 的 α 設成 0，所有候選都不通過：同方向者應分到「未通過檢定」，不是「有研究價值」。"""
    c, N, nq = _toy(); b = {q: nq[q] / N for q in Q}
    P = build_master(c, c, b, b, mmin=300, kmax=2)
    D = classify_E3(P, N, b, b, mmin=300, test=True, N2=N, nq2=nq, alpha=0.0)
    assert (D.value_class != "有研究價值").all()
    assert (D.value_class == "明顯且有新資訊（挑規律段未通過檢定）").any()


def test_select_E4_empty_input_keeps_columns():
    """沒有任何規則通過時（置換檢定常見），select_E4 回傳有欄位的空表，不會當掉。"""
    import rules
    D = pd.DataFrame({"z_id": ["z1"], "condition": ["案由=借貸"], "target": ["01"], "k": [1], "n_z": [500], "o": [100], "e": [50.0],
                      "lift_vs_parent": [2.0], "sel_lift_vs_parent": [2.0], "sel_enough": [True], "value_class": ["其他"],
                      "value_type": ["強化"], "e_parent": [50.0]})
    R, V, s = rules.select_E4(D, {"案由=借貸": 500})
    assert len(R) == 0 and "target" in R.columns and "類型" in R.columns
    assert s.n_rep.iloc[-1] == 0
