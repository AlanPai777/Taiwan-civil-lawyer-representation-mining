from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, KeepTogether, Spacer
ROOT = Path(__file__).resolve().parent.parent
pdfmetrics.registerFont(TTFont("U", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"))
def st(name, size, **k): return ParagraphStyle(name, fontName="U", fontSize=size, leading=size*1.6, wordWrap="CJK", **k)
BODY = st("b", 10.5, spaceAfter=5); BUL = st("l", 10.5, leftIndent=12, bulletIndent=2, spaceAfter=2)
H1 = st("h1", 14, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1b5fae"), keepWithNext=1)
H2 = st("h2", 11.5, spaceBefore=6, spaceAfter=3, keepWithNext=1)
TITLE = st("t", 18, spaceAfter=4); NOTE = st("n", 9, textColor=colors.HexColor("#555555"), spaceAfter=6)
KEY = st("k", 12, backColor=colors.HexColor("#eef4fc"), borderPadding=8, leftIndent=8, rightIndent=8, spaceBefore=8, spaceAfter=14)
S = []
h1 = lambda s: S.append(Paragraph(s, H1)); h2 = lambda s: S.append(Paragraph(s, H2))
p = lambda s: S.append(Paragraph(s, BODY))
def b(*items):
    for i in items: S.append(Paragraph(i, BUL, bulletText="•"))
def tb(rows, widths):
    t = Table([[Paragraph(c, st("c", 9.5)) for c in r] for r in rows], colWidths=[w*mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#bbbbbb")), ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#eef4fc")),
                           ("VALIGN", (0,0), (-1,-1), "MIDDLE")]))
    S.extend([KeepTogether(t), Spacer(1, 6)])

S.append(Paragraph("民事官司的律師代理：目前結果白話版", TITLE))
S.append(Paragraph("Group 6 組內討論用　｜　草稿：勝敗定義與分類尚未定案，數字尚未經第二人重算", NOTE))
S.append(Paragraph("大部分民事官司雙方都沒有律師；被告有請律師的案子，被告贏的比例明顯高很多；原告這邊則看不出穩定的差別。", KEY))

h1("一、可以直接照著講")
h2("1. 我們看了什麼")
p("2017 到 2025 年地方法院第一審的民事案件，大約 107 萬件。想知道兩件事：誰有律師？有沒有律師，結果差多少？")
h2("2. 誰有律師？")
b("每 10 件大約有 8 件，原告和被告都沒請律師。", "信用卡、借錢這類案件，幾乎都沒有律師。",
  "分土地、房屋產權這類案件，很多至少一方有律師。", "告的金額越大，越常請律師。")
h2("3. 被告請律師，差很多")
p("拿案由和金額差不多的案子來比（原告都沒律師，2017–2022 年）：")
b("被告也沒律師：每 100 件，被告大約全贏 <b>20 件</b>。", "被告有律師：每 100 件，被告大約全贏 <b>46 件</b>。")
p("換年份、換算法，都是有律師的那邊比較高。")
h2("4. 原告請律師，看不太出來")
p("在被告沒律師的案件裡：")
b("如果只算「全部贏」，有律師的原告反而少一點。", "如果「贏一部分」也算，有沒有律師就幾乎一樣。")
p("結果會跟著算法改變，所以不能說原告請律師沒用，也不能說有害。")
h2("5. 我們猜過的原因")
p("我們猜：會請律師的，是不是本來就比較難分勝負的案子？")
b("這類案子確實比較常有律師。", "但用這個猜想解釋原告那邊的怪現象，目前說不通；換一個分類標準才勉強成立。")
h2("6. 最重要的提醒")
p("<b>這不代表「請律師就會贏」。</b>可能是被告覺得自己站得住腳，才花錢請律師。我們只看到兩件事常一起出現，分不出誰造成誰。")

h1("二、結論和我們的猜想")
h2("目前可以說的")
b("律師分布很不平均。約八成案件雙方都沒律師，而且隨案由、金額差很多。", "被告有律師和被告勝率較高，兩者明顯有關聯，各種檢查下方向都一樣。",
  "原告端沒有穩定的差別，換一種勝敗算法，結果就不同。")
h2("和猜想比起來")
tb([["猜想", "結果"], ["請律師的多是勝負較不明朗的案件", "部分相符：這類案件確實比較常有律師"],
    ["這能解釋原告請律師時勝率反而較低", "不穩定：預設的 80/20 不支持，70/30 才支持"],
    ["差異代表資源取得能力和權力差距", "沒有檢驗：缺經濟能力等資料，現在的結果推不到這裡"]], [70, 100])
p("另外，簡報原本想看當事人身分的差異，這個做不了，因為一般民事案件沒有這個欄位。")
h2("和預期不一樣不算失敗")
p("「猜想沒有得到支持」本身就是研究結果。報告可以這樣寫：")
p("<i>「</i>律師代理的分布高度不均。被告有律師與較高的被告勝率有穩定關聯，原告端則沒有。我們曾以案件難度解釋這個不對稱，但檢驗結果對分類門檻敏感，目前無法確認。<i>」</i>")
p("不要為了讓猜想成立而改用 70/30，老師一問「為什麼選這條線」就很難回答。")

h1("三、80/20、70/30 是什麼")
p("門檻就是「多懸殊才算一面倒」的那條線，只用在檢驗難案猜想。先把案件分成很多小組（例如「借貸、1 到 10 萬」是一組），只看雙方都沒律師的案件，算原告全贏的比例。")
b("<b>80/20：</b>原告全贏 80% 以上或 20% 以下算「一面倒」，介於中間算「較不明朗」。",
  "<b>70/30：</b>原告全贏 70% 以上或 30% 以下算「一面倒」，介於中間算「較不明朗」。")
tb([["某一組的原告全贏率（假設的數字）", "80/20 的分類", "70/30 的分類"], ["94%", "一面倒", "一面倒"], ["75%", "較不明朗", "一面倒"],
    ["50%", "較不明朗", "較不明朗"], ["10%", "一面倒", "一面倒"]], [76, 47, 47])
p("「預設」門檻是看結果之前就先決定要用的那一個（80/20）；70/30 用來檢查「換一條線，結論還一樣嗎」。先講好是為了避免哪個結果好看就挑哪個。")
p("下表是「原告請律師、被告沒律師」時的原告全贏率差距（百分點，負數代表有律師的較低；以 2017–2022 年分類、用 2023–2025 年檢驗）。如果猜想正確，較不明朗那欄的負差距應該明顯縮小。")
tb([["門檻", "一面倒", "較不明朗", "猜想成立嗎"], ["80/20（預設）", "−8.8", "−10.5", "不成立，差距沒有縮小"],
    ["70/30（檢查用）", "−16.5", "−1.0", "看起來成立"]], [42, 30, 30, 68])
p("換一條線結論就翻過來，代表這個猜想目前不可靠。")

h1("四、組員可能會問")
h2("所以法律不平等嗎？")
p("目前不能這樣說。能說的是：律師這個資源分布很不平均，而且在被告端，有沒有律師和結果有關聯。是不是律師造成的、算不算不公平，目前的資料回答不了。")
h2("原告就是受害者嗎？")
p("不是。原告只是提告的人，例如銀行告欠款人，銀行就是原告。")
h2("這是最後結果嗎？")
p("不是。勝敗怎麼算、案由怎麼分，還要小組決定，數字也還沒有第二個人重算過。")

def num(c, d):
    c.setFont("U", 9); c.drawRightString(A4[0]-20*mm, 12*mm, str(d.page))
SimpleDocTemplate(str(ROOT/"組員說明_白話版.pdf"), pagesize=A4, leftMargin=20*mm, rightMargin=20*mm, topMargin=18*mm, bottomMargin=20*mm,
                  title="民事官司的律師代理：目前結果白話版").build(S, onFirstPage=num, onLaterPages=num)
