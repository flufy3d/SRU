#!/usr/bin/env python
"""G4 放大细节页：6 个局部「查看器 | SRU 默认画面」，每格 2×。

只从 `docs/images/g4_*.png` 的源帧里裁：
  viewer = `tmp/g4/viewer/g4_<shot>_0000.png`
  SRU    = `tmp/g4/sru/<shot>.png`

六个局部同时包含 SRU 做得好的（脸皮、眼睛）和明显不如查看器的
（刘海/发梢边缘、头发轮廓、手指、裙摆褶边）。

  python scripts/g4_details.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
FONT = "C:/Windows/Fonts/msyh.ttc"
FONT_B = "C:/Windows/Fonts/msyhbd.ttc"

# (标题, shot, (x0,y0,x1,y1), 看点)
DETAILS = [
    ("1. 脸皮与鼻子", "face", (220, 340, 540, 540),
     "整体明暗接近；SRU 鼻子右侧多一道查看器没有的斜向明暗分界（M4.1 遗留），红点两边都有。"),
    ("2. 眼睛（左眼）", "face", (60, 120, 380, 320),
     "形状与明暗最不容易挑出问题的一处：虹膜/高光/睫毛对得上，只有睫毛与眼白交界略硬。"),
    ("3. 刘海与发梢在脸皮上的影子", "face", (300, 180, 620, 380),
     "发梢边缘是台阶状（每片一个发片），影子是 1 个阴影纹素的方块。"),
    ("4. 头发轮廓与头饰褶边", "hair", (480, 40, 800, 240),
     "头发高光有横向色带，头饰白褶边边缘是锯齿；查看器平滑。"),
    ("5. 手指", "hand", (360, 260, 680, 460),
     "SRU 手指偏白、细节过曝，下缘有 1–2 px 的小鼓包，指尖轮廓有台阶。"),
    ("6. 裙摆褶边", "back", (340, 380, 660, 580),
     "褶边形状对得上，SRU 裙摆与尾巴整体暗一档（背光/边缘光差）。"),
]


def font(size: int, bold: bool = False):
    path = FONT_B if bold and Path(FONT_B).exists() else FONT
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def main() -> int:
    cw, ch = 320, 200
    scale = 2
    pw, ph = cw * scale, ch * scale
    left, top = 10, 12
    gap = 12
    title_h = 30
    label_h = 24
    note_h = 24
    cell_h = title_h + label_h + ph + note_h + gap
    width = left * 2 + pw * 2 + gap
    height = top * 2 + cell_h * len(DETAILS)
    canvas = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)

    for i, (title, shot, box, note) in enumerate(DETAILS):
        vp = REPO / "tmp" / "g4" / "viewer" / f"g4_{shot}_0000.png"
        sp = REPO / "tmp" / "g4" / "sru" / f"{shot}.png"
        viewer = Image.open(vp).convert("RGB").crop(box)
        sru = Image.open(sp).convert("RGB").crop(box)
        viewer = viewer.resize((pw, ph), Image.LANCZOS)
        sru = sru.resize((pw, ph), Image.LANCZOS)
        y = top + i * cell_h
        draw.text((left, y), f"{title}   [{shot} 机位, 原图 {box[2]-box[0]}×{box[3]-box[1]} px, ×{scale}]",
                  fill=(15, 15, 20), font=font(19, True))
        draw.text((left, y + title_h), "viewer (three-vrm MToon, ?shadow=1)",
                  fill=(35, 35, 45), font=font(15, True))
        draw.text((left + pw + gap, y + title_h),
                  "SRU default (MToon + DSM N=8)", fill=(35, 35, 45),
                  font=font(15, True))
        canvas.paste(viewer, (left, y + title_h + label_h))
        canvas.paste(sru, (left + pw + gap, y + title_h + label_h))
        draw.text((left, y + title_h + label_h + ph + 1), note,
                  fill=(70, 70, 80), font=font(14))

    out = REPO / "docs" / "images" / "g4_details.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True, compress_level=9)
    print("wrote", out, canvas.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
