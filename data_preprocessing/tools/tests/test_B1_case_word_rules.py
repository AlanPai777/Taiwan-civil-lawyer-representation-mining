"""B1 字別規則的自動測試：已知的邊界案例（每一個在 README.md 的 B1 節都有說明）。

例如：訴更一 是一審、簡上更一 是二審、三重簡易庭的 重簡 要拆成「重＋簡」但 重訴 不拆、
簡上附民移簡 依官方表是二審、除 是一審但屬特殊程序。

執行方式（在 final_project/ 底下）：uv run --with pytest pytest -q -p no:cacheprovider tools/tests/
"""

import sys
from pathlib import Path

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir()]  # tools/*/

import B1_case_word_rules as cw  # noqa: E402

DV = []                       # district courts have no place prefix (except e.g. 基, 苗, 竹)
SJEV = ["重"]                 # 三重簡易庭
TPEV = ["北"]
CPEV = ["竹北", "竹東"]


def cls(word, places):
    return cw.parse_word(word, places)


def test_remand_first_instance_stays_first():
    r = cls("訴更一", DV)
    assert (r["base_word"], r["remand_round"], r["class_by_rule"]) == ("訴", 1, "可確認一審")
    assert cls("重訴更(二)", DV)["remand_round"] == 2
    assert cls("北簡更一", TPEV)["class_by_rule"] == "可確認一審"


def test_bare_remand_suffix():
    r = cls("訴更", DV)
    assert (r["base_word"], r["remand_round"], r["class_by_rule"]) == ("訴", -1, "可確認一審")


def test_remand_of_appeal_stays_appeal():
    r = cls("簡上更一", DV)
    assert (r["base_word"], r["procedure_rule"], r["class_by_rule"]) == ("簡上", "二審", "非一審")


def test_appendix1_exceptions():
    assert cls("再簡上", DV)["procedure_rule"] == "再審"
    assert cls("再小上", DV)["procedure_rule"] == "再審"
    assert cls("再簡抗", DV)["procedure_rule"] == "再審"
    assert cls("簡上", DV)["procedure_rule"] == "二審"
    assert cls("抗", DV)["procedure_rule"] == "抗告"


def test_jianshang_fumin_is_second_instance():
    # 官方開放查詢字別表：簡上附民移簡 列在「民事二審」
    r = cls("簡上附民移簡", DV)
    assert (r["official_case_group"], r["class_by_rule"]) == ("民事二審", "非一審")
    assert cls("原簡上附民移簡", DV)["class_by_rule"] == "非一審"


def test_zhong_place_vs_major_case():
    r = cls("重簡", SJEV)
    assert (r["place"], r["base_word"], r["class_by_rule"]) == ("重", "簡", "可確認一審")
    r = cls("重訴", DV)
    assert (r["place"], r["base_word"]) == ("", "重訴")
    assert cls("重建簡", SJEV)["base_word"] == "建簡"


def test_reviewer_findings():
    # 重訴 at 三重簡易庭 is a 重大 case, not 三重 + 訴
    r = cls("重訴", SJEV)
    assert (r["place"], r["base_word"]) == ("", "重訴")
    assert cls("重勞訴", SJEV)["base_word"] == "重勞訴"
    # 板橋 is a two-character place alias for PCEV
    r = cls("板橋訴", ["板橋", "板"])
    assert (r["place"], r["base_word"], r["class_by_rule"]) == ("板橋", "訴", "可確認一審")
    assert cw.learn_places({"PCEV": {"板小": 100}})["PCEV"] == ["板橋", "板"]
    assert cls("北國貿簡", TPEV)["class_by_rule"] == "可確認一審"


def test_two_char_place_and_prefix_order():
    assert cls("竹北小", CPEV)["base_word"] == "小"
    r = cls("桃原保險小", ["桃"])
    assert (r["place"], r["indigenous"], r["base_word"]) == ("桃", True, "保險小")
    r = cls("審訴", DV)
    assert (r["pre_review"], r["base_word"], r["class_by_rule"]) == (True, "訴", "可確認一審")


def test_special_procedures_and_official_groups():
    # 除：101 年對照表列在「民事訴訟」（除權判決事件），是一審但標成特殊程序
    r = cls("除", DV)
    assert (r["official_case_group"], r["class_by_rule"], r["special_procedure"]) == ("民事訴訟", "可確認一審", "除權判決")
    assert cls("選", DV)["special_procedure"] == "選舉訴訟"
    # 續易：官方列在「民事二審」；續：第一審繼續審判
    assert cls("續易", DV)["class_by_rule"] == "非一審"
    assert cls("續", DV)["class_by_rule"] == "可確認一審"
    # 抗告類：開放查詢表沒有，101 年對照表列在「民事抗告」
    assert cls("簡抗", DV)["official_case_group"] == "民事抗告"
    # 兩份官方表都沒有的字別：符合附表1 非一審規則 → 非一審；否則 → 待確認
    assert cls("跟護抗", DV)["class_by_rule"] == "非一審"
    assert cls("勞專調訴", DV)["class_by_rule"] == "待確認"


def test_learn_places():
    wc = {"SJEV": {"重小": 100, "重簡": 100, "重建簡": 50},
          "TPDV": {"重訴": 100, "訴": 500},
          "CPEV": {"竹北小": 50, "竹東簡": 30, "竹北勞簡": 40}}
    p = cw.learn_places(wc)
    assert p["SJEV"] == ["重"]
    assert p["TPDV"] == []
    assert set(p["CPEV"]) == {"竹北", "竹東"}
