"""B5 參考資料：從清大裁判書實證研究平台取得「地院民事訴訟」的案由分類對照（只需要執行一次）。

平台網址：https://hssai-verdictstudy.phys.nthu.edu.tw/
平台把每個原始案由分到 27 類「案由（訴訟種類）」之一，依司法院統計處
「地方法院民事第一審終結事件訴訟種類」分類，但沒有公開它用的關鍵字。
它的公開統計 API 會給出每一類在 22 個地方法院各自最常見的原始案由（每個法院前 5 名＋其他）。
把 27 類都查一次，就得到一份涵蓋最常見案由的「原始案由 → 清大類別」對照，給 B5 參考。
使用的 API：
  https://hssai-verdictstudy.phys.nthu.edu.tw/api/stats34/api/d-civ-lit/options
  https://hssai-verdictstudy.phys.nthu.edu.tw/api/stats34/api/d-civ-lit/data?suit_type=<類別>&page=1&page_size=1

禮貌使用：共 1＋27 次請求，每次間隔 1 秒。回應原封不動保存，並記下取得日期。

輸出：
  data/reference/nthu_platform/<取得日期>/options_d-civ-lit.json、data_<類別>.json
  data/reference/nthu_platform/nthu_cause_category_samples.csv
    （原始案由、清大類別、在幾個法院是前幾名、這些法院的件數合計）

執行方式（在 final_project/ 底下）：uv run python tools/B5_案由/B5_fetch_nthu_cause_categories.py
"""

import csv
import json
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # this file: tools/<step folder>/<script>.py
OUT = ROOT / "data" / "reference" / "nthu_platform"
API = "https://hssai-verdictstudy.phys.nthu.edu.tw/api/stats34/api/d-civ-lit"
UA = {"User-Agent": "Mozilla/5.0 (course research; low-volume)"}


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main():
    day = OUT / date.today().isoformat()
    day.mkdir(parents=True, exist_ok=True)
    options = get(f"{API}/options")
    (day / "options_d-civ-lit.json").write_text(json.dumps(options, ensure_ascii=False, indent=1), encoding="utf-8")
    cats = [o["val"] for o in options["suitTypes"]]
    print(f"{len(cats)} NTHU categories")

    agg = defaultdict(lambda: {"courts": set(), "count": 0})
    for cat in cats:
        time.sleep(1)
        q = urllib.parse.urlencode({"suit_type": cat, "page": 1, "page_size": 1})
        d = get(f"{API}/data?{q}")
        (day / f"data_{cat.replace('/', '_')}.json").write_text(json.dumps(d["charts"]["lawyerRateMap"], ensure_ascii=False, indent=1), encoding="utf-8")
        for court in d["charts"]["lawyerRateMap"]:
            for top in court.get("topCats", []):
                if top["name"] == "其他":
                    continue
                a = agg[(top["name"], cat)]
                a["courts"].add(court["court"])
                a["count"] += top["count"]
        print(f"  {cat}: {d['filteredRows']} rows")

    rows = [{"raw_cause": c, "nthu_category": cat, "n_courts_top": len(v["courts"]),
             "count_in_those_courts": v["count"], "fetched": date.today().isoformat()}
            for (c, cat), v in agg.items()]
    rows.sort(key=lambda r: -r["count_in_those_courts"])
    with open(OUT / "nthu_cause_category_samples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} (raw cause, category) pairs -> {OUT / 'nthu_cause_category_samples.csv'}")


if __name__ == "__main__":
    main()
