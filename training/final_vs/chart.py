"""Paired per-episode EE errors at the causal switch and after simulated feedback."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import DIRS, read
from matplotlib.font_manager import FontProperties

font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
bold = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
data = [
    r
    for r in read(Path("test/joined.json"))
    if r["plant"] == "lag" and r["role"] == "vs"
]
fig, axes = plt.subplots(1, 4, figsize=(13.6, 5.5), facecolor="#f5f7fa")
fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.22, wspace=0.18)
fig.text(
    0.045,
    0.90,
    "把持直前の位置誤差は、20本中18本で縮小",
    fontproperties=bold,
    fontsize=20,
    color="#102842",
)
fig.text(
    0.045,
    0.832,
    "録画から切り替え時刻を判定し、その時点の目標に対してIK追従を模擬。線は同じ録画の前後を結ぶ。",
    fontproperties=font,
    fontsize=12,
    color="#405774",
)
for j, (name, ax, label) in enumerate(
    zip(DIRS, axes, ["茶筅", "やかん", "茶巾", "棗"], strict=True)
):
    rows = [r for r in data if r["name"] == name]
    v = np.array([[r["original_mm"], r["achieved_mm"]] for r in rows])
    ax.set_facecolor("#f5f7fa")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9e1eb", lw=0.8)
    ax.axhline(10, color="#8397b0", ls="--", lw=1)
    for values in v:
        color = "#028075" if values[1] < values[0] else "#c44f24"
        ax.plot(
            [0, 1],
            values,
            marker="o",
            ms=6,
            mew=1,
            mec="#f5f7fa",
            color=color,
            alpha=0.9,
            lw=1.8,
        )
    ax.set_title(
        label + "　" + f"{v[:, 0].mean():.1f} → {v[:, 1].mean():.1f} mm",
        fontproperties=bold,
        fontsize=12.5,
        color="#163854",
        pad=11,
    )
    ax.set(ylim=(0, 36), xlim=(-0.18, 1.18), yticks=[0, 10, 20, 30], xticks=[0, 1])
    ax.set_xticklabels(["VS切替時", "補正後"], fontproperties=font, fontsize=11)
    ax.tick_params(length=0, pad=7, colors="#435778")
    if j:
        ax.set_yticklabels([])
    else:
        ax.set_ylabel(
            "EE位置誤差（mm）", fontproperties=font, fontsize=11, color="#435778"
        )
fig.text(
    0.045,
    0.08,
    "緑は改善、橙は悪化。破線の10 mm以内は3本から9本に増加。各道具5本の平均値を併記。",
    fontproperties=font,
    color="#314967",
    fontsize=11,
)
fig.text(
    0.045,
    0.025,
    "正解は指の屈曲から推定した教示の掌位置。実機の把持成功率は未測定。",
    fontproperties=font,
    color="#536984",
    fontsize=10,
)
fig.savefig("paired.png", dpi=130)
