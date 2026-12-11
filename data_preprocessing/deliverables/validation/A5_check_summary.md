# A5 independent check summary

Method: raw files only, own reader (no parser code). Big5-HKSCS for top folders 106 to 112, UTF-8 from 113. Split on CRLF.

## Sample check (168 rows)
- Checked 168 rows. Each is a control-code-0 line, split into 44 tokens (43 fields plus empty tail). Encoding column agrees with my rule.
- Field-by-field compare vs official order 1-43: 0 mismatches, 0 misalignments.
- 6 rows (same_file_dup 4, back_to_back 2) are 0 lines directly followed by another 0 line. Fields still match, so marked OK, but this is a raw-file quirk.
- Attachments: 16 rows with 1! lines (15 state_comp plus the continuation row). attachment_raw equals the raw text exactly (keeps the leading `1!`). Row counts match.
- Continuation (10712.PTDV line 43-46): 1! line + two 3! lines, first two lines exactly 165 bytes, each cut on a group boundary. Removing `3!` and joining gives 1 + 3 lines of groups, all groups of 3 line up. Joining is a correct reading.
- Global: all 649 control-code-1 events join into groups of 3 (0 misaligned). Only 2 `3!` lines exist in all data. Note: two UTF-8 lines (11307.TCDV L18, 11501.TPDV L208) are 192/254 bytes and NOT wrapped, so the 165 limit is not universal.

## Recount (6,766 files, all decode)
| Item | Parser | Mine | Result |
|---|---|---|---|
| 0! lines | 1,337,083 | 1,337,083 | confirmed |
| '#' lines | (equals 0!) | 1,337,083 | equal to 0! count |
| 1! lines | 649 | 649 | confirmed |
| distinct keys (fields 2-5) | 1,316,341 | 1,316,341 | confirmed |
| '#' closing nothing | 141 | 141 | confirmed, with correction |

Correction: the 141 are not only 11407 SJEV. They are in 38 files, all from upload 11407 (SJEV only 2 of them: 11407.TPDV 14, TYDV 11, TCDV 10, ...). Pattern is a run of N identical-key 0 lines followed by N '#' lines. 136 of the 141 pairs differ only in field 43 (JID suffix); others are runs of 3 or 4 lines. Other facts: no non-CRLF lines, no lines with an unknown control code (only 0, 1, 3).

Encoding warning: 2 Big5 files hold one truncated character each (cause field cut at 40 chars, invalid byte 0xa4): 108/.../10812.KSEV and 109/.../10908.KSDV. Strict decode fails; need errors=replace (this matches the replacement_char stratum). Fields stay aligned.

## dup_conflict spot-check (5 of 25 sample rows, all 25 looked at)
Differing versions really exist in raw: 新北|112|板建簡|25 (field 30 only: 250000 vs 250000.0, format-only); 苗栗|107|訴|34 (JID suffix 20180803,2 vs 20180817,3, same file); 新竹|112|訴|477 (3 versions, JID ,2 / ,2 / ,4); 高雄|113|訴|1364 (JID 20250821,1 vs 20250829,2); 新北|114|板簡|289 (3 lines, JID 20250710,2 / 20250731,3). Over all 25: 24 differ only in field 43 (JID), 1 only in field 30 (number format). So "conflicts" are mostly later judgments of the same case, not contradictory outcomes.

## Verdict: PASS
0 field mismatches in 168 rows; all recounts agree with parser. Only comments: the 141 description (38 files, not only SJEV) and the two truncated-character files.
