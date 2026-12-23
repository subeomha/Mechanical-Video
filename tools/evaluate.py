"""결과 폴더 하나의 품질을 잰다(이 PC의 CPU만 사용). evaluate=True로 만든 작업만 잴 수 있다.

  uv run --group dev python -X utf8 tools/evaluate.py "<결과 폴더>/<작업 번호>"

만드는 파일: metrics.json, zoom.jpg(인물 확대: 원본 / 결과 / 새 인물 그림)
값의 뜻
  bg_psnr       인물 밖 배경이 원본과 같은 정도(dB, 클수록 좋음)
  motion_iou    원본 인물과 결과 인물이 차지한 자리가 겹치는 정도(1이 최대, 옷 모양이 다르면 낮아진다)
  center_err    두 인물 중심의 거리(화면 높이 대비, 작을수록 좋음)
  height_ratio  결과 인물 키 / 원본 인물 키(1에 가까울수록 좋음)
  id_ref        결과 인물과 새 인물 그림의 닮은 정도(DINOv2 코사인, 클수록 좋음)
  id_orig       결과 인물과 원래 인물의 닮은 정도(작을수록 원래 인물이 덜 남음)
  id_base       새 인물 그림과 원래 인물의 닮은 정도(아무것도 안 바꿨을 때의 id_ref)
  flicker       움직임을 맞춘 뒤 남는 앞뒤 프레임 차이, 결과/원본(1에 가까울수록 좋음)
  sharp         인물 부분의 선명도, 결과/원본(옷 무늬에 따라 달라 같은 자료끼리만 견준다)
  seam          구간이 이어지는 곳의 배경 변화 / 평소 변화(1에 가까울수록 이음매가 안 보임)
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from composite import cut, to_rgb

folder = Path(sys.argv[1])
SEGMENT, STEP = 81, 76

# DINOv2-small(Apache 2.0)을 ONNX로 바꾼 파일. 리비전과 해시를 고정한다.
MODEL = Path(__file__).parent / "models/dinov2-small.onnx"
URL = "https://huggingface.co/onnx-community/dinov2-small-ONNX/resolve/08c606e3123472a388efa59181b677d428f69bbd/onnx/model.onnx"
SHA_HEAD = "6266c3cd72db6953"
if not MODEL.exists():
    MODEL.parent.mkdir(exist_ok=True)
    data = urllib.request.urlopen(URL, timeout=60).read()
    if not hashlib.sha256(data).hexdigest().startswith(SHA_HEAD):
        sys.exit("받은 평가 모델의 해시가 다릅니다.")
    MODEL.write_bytes(data)

clips = {}
for name in ("driving", "result", "mask_in", "mask_out", "mask_ref"):
    file = folder / f"{name}.mp4"
    if not file.exists():   # animate에서 한 사람을 골랐을 때는 장면 이름이 붙은 마스크만 온다
        file = folder / f"s0_{name}.mp4"
    with av.open(str(file)) as src:
        clips[name] = np.stack([to_rgb(f) for f in src.decode(video=0)])
info = folder / "result.json"
info = json.loads(info.read_text(encoding="utf-8")) if info.exists() else {}
if info.get("fitted"):   # animate: 원본도 서버가 잘라 쓴 창으로 맞춘 뒤 견준다
    seen = clips["mask_in"].shape[2], clips["mask_in"].shape[1]
    clips["driving"] = np.stack([cv2.resize(cut(f, info["fitted"]["window"]), seen, interpolation=cv2.INTER_AREA) for f in clips["driving"]])
n = min(len(clips[k]) for k in ("driving", "result", "mask_in", "mask_out"))
original, full = clips["driving"][:n], clips["result"][:n]
size = original.shape[2], original.shape[1]
zoom = full.shape[2] / size[0]   # 키운 영상이면 1보다 크다. 값은 원본 크기로 줄여서 재고, 확대 그림은 키운 대로 보여 준다
result = full if zoom == 1 else np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in full])
shots = [(s["start"], s["count"]) for s in info["focus"]["shots"]] if info.get("focus") else [(0, n)]
cuts = {start for start, _ in shots}   # 장면이 바뀌는 곳은 깜빡임과 이음매로 세지 않는다
several = len(json.loads((folder / "request.json").read_text(encoding="utf-8")).get("people", [0])) > 1
m_in, m_out, m_ref = (clips[k][..., 0] > 127 for k in ("mask_in", "mask_out", "mask_ref"))
m_in, m_out = m_in[:n], m_out[:n]
reference = cv2.cvtColor(cv2.imdecode(np.fromfile(folder / "reference.png", np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
height = original.shape[1]
out = {"frames": n, "person_found": round(float((m_out.any((1, 2)) & m_in.any((1, 2))).mean()), 3)}
if out["person_found"] == 0:
    sys.exit("원본이나 결과에서 인물을 찾지 못해 잴 수 없습니다.")

# 배경
kernel = np.ones((31, 31), np.uint8)
outside = np.stack([cv2.dilate((a | b).astype(np.uint8), kernel) == 0 for a, b in zip(m_in, m_out)])
error = (original.astype(np.float32) - result.astype(np.float32)) ** 2
out["bg_psnr"] = None if info.get("fitted") else round(float(10 * np.log10(255 ** 2 / max(error[outside].mean(), 1e-6))), 2)   # animate는 배경이 다르다

# 움직임
iou, center, tall, boxes = [], [], [], {}
for i in range(n):
    if not (m_in[i].any() and m_out[i].any()):
        continue
    iou.append((m_in[i] & m_out[i]).sum() / (m_in[i] | m_out[i]).sum())
    box = []
    for m in (m_in[i], m_out[i]):
        y, x = np.nonzero(m)
        box.append((np.percentile(x, 0.5), np.percentile(y, 0.5), np.percentile(x, 99.5), np.percentile(y, 99.5)))
    boxes[i] = box
    (a0, b0, a1, b1), (c0, d0, c1, d1) = box
    center.append(np.hypot((a0 + a1 - c0 - c1) / 2, (b0 + b1 - d0 - d1) / 2) / height)
    tall.append((d1 - d0) / max(b1 - b0, 1))
out |= {"motion_iou": round(float(np.mean(iou)), 3), "center_err": round(float(np.mean(center)), 4),
        "height_ratio": round(float(np.mean(tall)), 3)}

# 닮은 정도: 인물만 남기고 회색 바탕에 놓아 DINOv2로 견준다
session = onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
picks = [k for k in np.linspace(0, n - 1, 12).round().astype(int) if k in boxes]
y, x = np.nonzero(m_ref[0])
people = [(reference, m_ref[0], (x.min(), y.min(), x.max(), y.max()))]
people += [(original[k], m_in[k], boxes[k][0]) for k in picks] + [(result[k], m_out[k], boxes[k][1]) for k in picks]
batch, crops = [], []
for image, mask, (x0, y0, x1, y1) in people:
    x0, y0, x1, y1 = int(x0), int(y0), int(x1) + 1, int(y1) + 1
    crops.append(image[y0:y1, x0:x1])
    cut = np.where(mask[y0:y1, x0:x1, None], image[y0:y1, x0:x1], 124).astype(np.uint8)
    side = max(cut.shape[:2])
    square = np.full((side, side, 3), 124, np.uint8)
    top, left = (side - cut.shape[0]) // 2, (side - cut.shape[1]) // 2
    square[top:top + cut.shape[0], left:left + cut.shape[1]] = cut
    small = cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA if side > 224 else cv2.INTER_CUBIC)
    batch.append(((small / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1))
feature = session.run(None, {session.get_inputs()[0].name: np.stack(batch).astype(np.float32)})[0][:, 0]
feature /= np.linalg.norm(feature, axis=1, keepdims=True)
ref, before, after = feature[:1], feature[1:1 + len(picks)], feature[1 + len(picks):]
out |= {"id_ref": None if several else round(float((after @ ref.T).mean()), 3), "id_orig": round(float((after * before).sum(1).mean()), 3),
        "id_base": None if several else round(float((before @ ref.T).mean()), 3)}   # 새 인물이 여럿이면 닮은 정도는 그림으로 본다

big = [tuple(int(v * zoom) for v in boxes[k][1]) for k in picks]
crops[1 + len(picks):] = [full[k][y0:y1 + 1, x0:x1 + 1] for k, (x0, y0, x1, y1) in zip(picks, big)]

# 깜빡임·선명도·이음매
warp, sharp = {"in": [], "out": []}, {"in": [], "out": []}
gray = {"in": np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in original]),
        "out": np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in result])}
grid = np.stack(np.meshgrid(np.arange(original.shape[2]), np.arange(height)), -1).astype(np.float32)
for k in np.linspace(1, n - 1, 24).round().astype(int):
    for side, mask in (("in", m_in), ("out", m_out)):
        if k in cuts or not mask[k].any():
            continue
        now, prev = gray[side][k], gray[side][k - 1]
        flow = cv2.calcOpticalFlowFarneback(now, prev, None, 0.5, 4, 21, 3, 7, 1.5, 0)
        moved = cv2.remap(prev, grid + flow, None, cv2.INTER_LINEAR)
        warp[side].append(np.abs(now.astype(float) - moved)[mask[k]].mean())
        inner = cv2.erode(mask[k].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if inner.any():
            sharp[side].append(cv2.Laplacian(now, cv2.CV_64F)[inner].var())
out |= {"flicker": round(float(np.mean(warp["out"]) / max(np.mean(warp["in"]), 1e-6)), 3),
        "sharp": round(float(np.mean(sharp["out"]) / max(np.mean(sharp["in"]), 1e-6)), 3)}
change = np.array([np.abs(gray["out"][k].astype(float) - gray["out"][k - 1])[outside[k]].mean() for k in range(1, n)])
seams = [start + k for start, count in shots for k in range(SEGMENT, count, STEP) if start + k < n]
if seams:
    near = [np.median(np.r_[change[max(k - 9, 0):k - 1], change[k:k + 8]]) for k in seams]
    out["seam"] = round(float(max(change[k - 1] / max(m, 1e-6) for k, m in zip(seams, near))), 3)
(folder / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

# 인물 확대 그림: 윗줄 원본, 아랫줄 결과, 오른쪽 끝 새 인물 그림
show = [round(i * (len(picks) - 1) / 5) for i in range(6)]
rows = [[crops[1 + s] for s in show], [crops[1 + len(picks) + s] for s in show]]
sheet = np.full((1000, 330 * 7, 3), 255, np.uint8)
for r, row in enumerate(rows):
    for c, crop in enumerate([*row, crops[0]]):
        scale = min(326 / crop.shape[1], 496 / crop.shape[0])
        small = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
        sheet[r * 500:r * 500 + small.shape[0], c * 330:c * 330 + small.shape[1]] = small
cv2.imencode(".jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(folder / "zoom.jpg")
print(json.dumps(out, ensure_ascii=False))
