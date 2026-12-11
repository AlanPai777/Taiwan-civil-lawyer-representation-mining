"""A2 解析：把每個民事訴訟文字檔解析成「一筆紀錄一列」（控制碼 0 的行）。

規則（README.md 的 A2 節有附例子）：
  - 只用換行字元切行（再去掉行尾的 CR）。不用 Python 的 str.splitlines()，因為它也會在
    某些特殊字元（例如 U+2028）上切開，萬一欄位裡有這種字元就會被切壞。
  - 以「0!」開頭的行開始一筆紀錄，只有一個「#」的行結束這筆紀錄。
  - 紀錄裡以「1!」開頭的行是國賠附加資料。超過 165 bytes 會斷行，下一行以「3!」開頭表示接續；
    去掉「3!」後接回上一行。接續行的第一組如果和上一行最後一組相同，標記 attachment_repeat_suspect
    （保留，不刪）。
  - 「0!」行用「!」切開必須剛好 44 段（43 個欄位＋行尾空白）；不是的話保留原文、標記欄位數錯誤，
    不猜欄位位置。

輸出：
  data/interim/a2_records.parquet      一筆紀錄一列：raw_ 開頭的原始字串欄位＋追溯用欄位
  data/interim/a2_attachments.parquet  國賠附加資料，每一組（人數、金額、回復原狀人數）一列
  data/interim/a2_file_log.csv         每個原始檔一列：編碼、各種行數、異常數
  data/interim/a2_anomalies.csv        每一行不符合結構規則的內容

執行方式（在 final_project/ 底下）：uv run --with pandas --with pyarrow python tools/A2_資料解析/A2_parse_records.py
"""

import csv
import re

import pandas as pd

import sys
from pathlib import Path

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir()]  # tools/*/

from common import CIVIL_TXT, INTERIM, N_FIELDS, RAW_COLS, decode_bytes

NAME_RE = re.compile(r"^(?P<upload>\d{5})\.(?P<code>[A-Z]+)\.民事訴訟\.txt$")


def parse_file(path, rel, period, records, attachments, anomalies):
    text, enc, n_repl = decode_bytes(path.read_bytes())
    m = NAME_RE.match(path.name)
    upload_ym, file_court = (m["upload"], m["code"]) if m else ("", "")
    log = {"member_path": rel, "package_period": period, "upload_ym": upload_ym,
           "file_court_code": file_court, "encoding": enc, "n_replacement_chars": n_repl,
           "n_lines": 0, "n_ctrl0_lines": 0, "n_hash_lines": 0, "n_ctrl1_lines": 0,
           "n_continuation_lines": 0, "n_events": 0, "n_empty_events": 0,
           "n_unterminated_events": 0, "n_field_count_errors": 0, "n_stray_lines": 0}

    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # file ends with a newline
    cur = None  # current open event

    def close(event, terminated):
        if not terminated:
            log["n_unterminated_events"] += 1
            anomalies.append({"member_path": rel, "line_no": event["line_no"],
                              "issue": "event_not_terminated", "text": event["raw_line"][:300]})
        event["terminated"] = terminated
        records.append(event)
        log["n_events"] += 1

    for i, line in enumerate(lines, start=1):
        log["n_lines"] += 1
        if line.endswith("\r"):
            line = line[:-1]
        if line.startswith("0!"):
            log["n_ctrl0_lines"] += 1
            if cur is not None:  # previous event had no '#'
                close(cur, terminated=False)
            tokens = line.split("!")
            ok = len(tokens) == N_FIELDS + 1 and tokens[-1] == ""
            if not ok:
                log["n_field_count_errors"] += 1
                anomalies.append({"member_path": rel, "line_no": i, "issue": f"field_count_{len(tokens)}",
                                  "text": line[:300]})
            cur = {"record_id": f"{rel}#L{i}", "member_path": rel, "line_no": i,
                   "package_period": period, "upload_ym": upload_ym, "file_court_code": file_court,
                   "encoding": enc, "line_has_replacement": "�" in line,
                   "field_count_ok": ok, "n_tokens": len(tokens), "raw_line": line,
                   "n_attachment_rows": 0, "attachment_continuation": False,
                   "attachment_repeat_suspect": False, "attachment_raw": ""}
            for j, col in enumerate(RAW_COLS):
                cur[col] = tokens[j] if ok else None
        elif line == "#":
            log["n_hash_lines"] += 1
            if cur is None:
                log["n_empty_events"] += 1
                anomalies.append({"member_path": rel, "line_no": i, "issue": "empty_event", "text": ""})
            else:
                close(cur, terminated=True)
                cur = None
        elif line.strip() == "":
            anomalies.append({"member_path": rel, "line_no": i, "issue": "blank_line", "text": ""})
        elif cur is None:
            log["n_stray_lines"] += 1
            anomalies.append({"member_path": rel, "line_no": i, "issue": "line_outside_event",
                              "text": line[:300]})
        elif line.startswith("1!"):
            log["n_ctrl1_lines"] += 1
            cur["n_attachment_rows"] += 1
            cur["attachment_raw"] += ("\n" if cur["attachment_raw"] else "") + line
        else:
            # Attachment rows are wrapped at 165 bytes; the next physical line starts with the
            # continuation code '3!'. Strip that code and glue the rest onto the open row.
            log["n_continuation_lines"] += 1
            issue = "attachment_continuation"
            if cur["n_attachment_rows"] == 0:
                issue = "continuation_without_ctrl1"
            elif not line.startswith("3!"):
                issue = "continuation_unknown_code"
            body = line[2:] if line.startswith("3!") else line
            # rows end with '!' after the last set, so split gives [..., a, b, c, ''] -> take a,b,c
            prev_last = "!".join(cur["attachment_raw"].split("!")[-4:-1]) + "!"
            if body.startswith(prev_last):
                cur["attachment_repeat_suspect"] = True  # first set repeats the previous row's last set
                issue += "+repeat_suspect"
            anomalies.append({"member_path": rel, "line_no": i, "issue": issue, "text": line[:300]})
            cur["attachment_continuation"] = True
            cur["attachment_raw"] += body
    if cur is not None:
        close(cur, terminated=False)

    for ev in records[len(records) - log["n_events"]:]:
        if ev["attachment_raw"]:
            for row_idx, row in enumerate(ev["attachment_raw"].split("\n")):
                toks = row.split("!")[1:]  # drop control code
                if toks and toks[-1] == "":
                    toks = toks[:-1]
                if len(toks) % 3 != 0:
                    anomalies.append({"member_path": rel, "line_no": ev["line_no"],
                                      "issue": f"attachment_tokens_not_multiple_of_3_{len(toks)}",
                                      "text": row[:300]})
                for s in range(0, len(toks), 3):
                    trip = toks[s:s + 3]
                    attachments.append({"record_id": ev["record_id"], "row_index": row_idx,
                                        "set_index": s // 3,
                                        "n_money_comp": trip[0] if len(trip) > 0 else None,
                                        "money_comp_amount": trip[1] if len(trip) > 1 else None,
                                        "n_restitution": trip[2] if len(trip) > 2 else None,
                                        "incomplete_set": len(trip) < 3})
    return log


def main():
    files = sorted(CIVIL_TXT.rglob("*.txt"))
    records, attachments, anomalies, logs = [], [], [], []
    for p in files:
        rel = str(p.relative_to(CIVIL_TXT))
        period = p.relative_to(CIVIL_TXT).parts[0]
        logs.append(parse_file(p, rel, period, records, attachments, anomalies))

    df = pd.DataFrame(records)
    df.to_parquet(INTERIM / "a2_records.parquet", index=False)
    pd.DataFrame(attachments).to_parquet(INTERIM / "a2_attachments.parquet", index=False)
    pd.DataFrame(logs).to_csv(INTERIM / "a2_file_log.csv", index=False, encoding="utf-8")
    with open(INTERIM / "a2_anomalies.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["member_path", "line_no", "issue", "text"])
        w.writeheader()
        w.writerows(anomalies)

    # Reconciliation: every '0!' line becomes exactly one event; every '#' closes one event or
    # is an empty event.
    lg = pd.DataFrame(logs)
    assert lg.n_ctrl0_lines.sum() == lg.n_events.sum() == len(df), "0! lines != events"
    assert lg.n_hash_lines.sum() == lg.n_events.sum() - lg.n_unterminated_events.sum() + lg.n_empty_events.sum()
    print(f"files={len(files)} events={len(df)} field_count_errors={lg.n_field_count_errors.sum()} "
          f"unterminated={lg.n_unterminated_events.sum()} empty_events={lg.n_empty_events.sum()} "
          f"ctrl1_lines={lg.n_ctrl1_lines.sum()} continuation={lg.n_continuation_lines.sum()} "
          f"stray={lg.n_stray_lines.sum()} attachments={len(attachments)} "
          f"files_with_replacement={(lg.n_replacement_chars > 0).sum()}")


if __name__ == "__main__":
    main()
