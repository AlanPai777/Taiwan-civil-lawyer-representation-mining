"""把各實驗圖片最上方的標題列裁掉（第一段文字列＋其後空白），供完整報告重新編號。"""
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "report/figures"
SRC = {"f_quad_year": "experiments/figures/fig1_quadrant_year.png", "f_single": "experiments/figures/fig2_single_lift.png",
       "f_coverage": "experiments/figures/fig3_coverage.png", "f_stability": "experiments/figures/fig4_stability.png",
       "f_e2": "experiments/figures/fig5_E2_settings.png", "f_e2cross": "experiments/figures/fig6_E2_crossperiod.png",
       "f_e3value": "experiments/figures/fig7_E3_value.png", "f_e3parent": "experiments/figures/fig8_E3_parent.png",
       "f_e4bias": "experiments/figures/fig9_E4_bias.png", "f_yearly": "experiments/figures/fig10_E5_yearly.png",
       "f_comparable": "experiments/figures/fig11_E5_comparable.png", "f_sampling": "experiments/figures/fig12_E6_sampling.png",
       "f_4a": "stage4A/figures/figA_contrasts.png", "f_4a_strata": "stage4A/figures/figB_strata.png", "f_4a_cond": "stage4A/figures/figC_conditions.png",
       "f_4b_map": "stage4B/figures/figD_cause_map.png", "f_4b_amount": "stage4B/figures/figE_amount.png", "f_4b_courts": "stage4B/figures/figF_courts.png"}
for k, src in SRC.items():
    im = Image.open(ROOT / src).convert("RGB"); a = np.asarray(im).astype(int)
    dark = (a[:, int(a.shape[1] * .2):].sum(axis=2) < 600).any(axis=1)   # 該列（右側 80%）有深色像素；避開縱軸標籤
    rows = np.where(dark)[0]; start = rows[0]
    i = start
    while i < len(dark) and dark[i]: i += 1            # 標題文字列結束
    j = i
    while j < len(dark) and not dark[j]: j += 1        # 其後空白結束
    cut = min(i + 2, j)                                # 標題文字結束後即裁切
    im.crop((0, cut, im.width, im.height)).save(OUT / f"{k}.png")
print("ok", len(SRC))
