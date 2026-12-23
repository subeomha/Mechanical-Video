"""여러 결과의 같은 순간을 나란히 놓은 확대 그림을 만든다(눈으로 견줄 때).

  uv run --group dev python -X utf8 tools/sheet.py 저장할그림.jpg 프레임,프레임,... 작업번호[:이름] 작업번호[:이름] ...

첫 줄은 원본, 그다음 줄부터 결과. 인물이 있는 자리만 잘라 같은 크기로 맞춘다.
"""
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from composite import OUTPUTS, cut, to_rgb

target, picks = sys.argv[1], [int(k) for k in sys.argv[2].split(",")]
CELL = 420


def frames(path):
    with av.open(str(path)) as src:
        return [to_rgb(f) for f in src.decode(video=0)]


rows, box = [], None
for item in sys.argv[3:]:
    job, _, label = item.partition(":")
    folder = OUTPUTS / job
    original, result = frames(folder / "driving.mp4"), frames(folder / "result.mp4")
    info = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    if info.get("fitted"):   # animate는 원본도 서버가 잘라 쓴 창으로 본다
        original = [cv2.resize(cut(f, info["fitted"]["window"]), result[0].shape[1::-1]) for f in original]
    height, width = original[0].shape[:2]
    if box is None:   # 첫 작업의 원본 마스크로 자를 자리를 정하고, 나머지는 같은 비율로 자른다
        box = []
        for k, mask in enumerate(frames(folder / "mask_in.mp4")):
            if k in picks:
                y, x = np.nonzero(mask[..., 0] > 127)
                sx, sy = width / mask.shape[1], height / mask.shape[0]
                cx, cy = (x.min() + x.max()) / 2 * sx, (y.min() + y.max()) / 2 * sy
                r = max((x.max() - x.min()) * sx, (y.max() - y.min()) * sy) * 0.56
                box.append((cx / width, cy / height, r / height))
        rows.append(("원본", original))
    rows.append((label or job, result))
sheet = np.full((CELL * len(rows), CELL * len(picks), 3), 255, np.uint8)
for i, (label, clip) in enumerate(rows):
    height, width = clip[0].shape[:2]
    for j, (k, (cx, cy, r)) in enumerate(zip(picks, box)):
        r = int(r * height)
        padded = cv2.copyMakeBorder(clip[k], r, r, r, r, cv2.BORDER_REPLICATE)
        y, x = int(cy * height), int(cx * width)
        crop = padded[y:y + 2 * r, x:x + 2 * r]
        sheet[i * CELL:(i + 1) * CELL, j * CELL:(j + 1) * CELL] = cv2.resize(crop, (CELL, CELL), interpolation=cv2.INTER_AREA if 2 * r > CELL else cv2.INTER_CUBIC)
    cv2.putText(sheet, label if label.isascii() else "original", (8, i * CELL + 24), 0, 0.7, (255, 255, 0), 2)
cv2.imencode(".jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(target)
