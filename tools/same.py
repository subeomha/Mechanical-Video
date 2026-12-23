"""결과를 같은 순간의 원본, 넣어 준 인물 그림과 견준다(이 PC의 CPU만 사용). 원본 속 인물을 그대로 새 인물로 넣은 작업에서는 원본이 정답이다.

  uv run --group dev python -X utf8 tools/same.py "<결과 폴더>/<작업 번호>" ["<결과 폴더>/<작업 번호>" ...]

만드는 파일(작업 폴더 안): same.json, same_shots.jpg(장면마다 원본 위, 결과 아래), same_faces.jpg(얼굴 확대)
값의 뜻
  face        같은 순간 같은 자리의 얼굴끼리 닮은 정도(SFace 코사인, 1이 같음. 높이 40화소 이상인 얼굴만)
  face_low    얼굴이 닮은 정도의 아래쪽 10% 값(가장 못한 순간들)
  given       결과의 얼굴이 넣어 준 인물 그림들(온몸, 추가 그림)과 닮은 정도. 다른 인물로 바꾼 작업에서는 face가 아니라 이 값을 본다
  face_found  원본에서 찾은 얼굴 가운데 결과에서도 같은 자리에서 찾은 비율
  psnr, ssim  인물 자리의 화소가 같은 정도(클수록 좋음)
  sharp       인물 부분의 선명도, 결과/원본(1에 가까울수록 좋음)
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from composite import to_rgb

SMALLEST = 40   # 이보다 작은 얼굴(화소)은 다른 사람끼리도 0.6이 넘게 나와 점수로 쓸 수 없다(시험에서 잰 값)
MODELS = {   # OpenCV가 배포하는 얼굴 찾기(MIT)와 얼굴 인식(Apache 2.0). 리비전과 해시를 고정한다
    "face_detection_yunet_2023mar.onnx": ("opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310", "8f2383e4dd3cfbb4"),
    "face_recognition_sface_2021dec.onnx": ("opencv/face_recognition_sface/resolve/3d7082438a6e4551e840c9b2bb60b71e8da4b524", "0ba9fbfa01b5270c")}
folder = Path(__file__).parent / "models"
folder.mkdir(exist_ok=True)
for name, (where, sha) in MODELS.items():
    if not (folder / name).exists():
        data = urllib.request.urlopen(f"https://huggingface.co/{where}/{name}", timeout=60).read()
        if not hashlib.sha256(data).hexdigest().startswith(sha):
            sys.exit(f"받은 모델의 해시가 다릅니다: {name} {hashlib.sha256(data).hexdigest()[:16]}")
        (folder / name).write_bytes(data)
# 한글 경로를 읽지 못하는 OpenCV를 위해 파일 내용을 넘긴다
buffers = [np.fromfile(folder / name, np.uint8) for name in MODELS]
finder = cv2.FaceDetectorYN.create("onnx", buffers[0], np.empty(0, np.uint8), (320, 320), 0.7, 0.3, 50)
reader = cv2.FaceRecognizerSF.create("onnx", buffers[1], np.empty(0, np.uint8))


def faces(image):
    """RGB 화면에서 찾은 얼굴들의 (상자, 특징)."""
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    finder.setInputSize(image.shape[1::-1])
    found = finder.detect(image)[1]
    return [(f[:4], reader.feature(reader.alignCrop(image, f)).copy()) for f in ([] if found is None else found) if f[3] >= SMALLEST]


for job in sys.argv[1:]:
    job = Path(job)
    clips = {}
    for name in ("driving", "result", "mask_in", "mask_out"):
        with av.open(str(job / f"{name}.mp4")) as src:
            clips[name] = [to_rgb(f) for f in src.decode(video=0)]
    shots = json.loads((job / "result.json").read_text(encoding="utf-8"))["focus"]["shots"]
    height, width = clips["driving"][0].shape[:2]
    rows, strips, zooms, given = [], [], [], []
    for file in sorted(job.glob("reference*.png")) + sorted(job.glob("view*_*.png")):
        picture = cv2.cvtColor(cv2.imdecode(np.fromfile(file, np.uint8), 1), cv2.COLOR_BGR2RGB)
        grow = max(1, 640 / max(picture.shape[:2]))
        found = faces(cv2.resize(picture, None, fx=grow, fy=grow, interpolation=cv2.INTER_CUBIC))
        if found:
            given.append(max(found, key=lambda f: f[0][3])[1])
    for number, shot in enumerate(shots, 1):
        if not shot["window"]:
            continue
        span = range(shot["start"], shot["start"] + shot["count"])
        scores, seen, errors, likeness, sharp, pairs, alike = [], 0, [], [], [], [], []
        for k in span[::3]:
            old, new = clips["driving"][k], cv2.resize(clips["result"][k], (width, height), interpolation=cv2.INTER_AREA)
            mask = (clips["mask_in"][k][..., 0] > 127) | (clips["mask_out"][k][..., 0] > 127)
            if mask.any():
                errors.append(((old[mask].astype(np.float32) - new[mask]) ** 2).mean())
                a, b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (old, new))
                blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
                ma, mb = blur(a), blur(b)
                ssim = (2 * ma * mb + 6.5) * (2 * (blur(a * b) - ma * mb) + 58.5) / ((ma ** 2 + mb ** 2 + 6.5) * (blur(a * a) - ma ** 2 + blur(b * b) - mb ** 2 + 58.5))
                likeness.append(ssim[mask].mean())
                inner = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                if inner.any():
                    sharp.append([cv2.Laplacian(x, cv2.CV_32F)[inner].var() for x in (a, b)])
            there = faces(new)
            alike += [max(float(reader.match(f, g, cv2.FaceRecognizerSF_FR_COSINE)) for g in given) for _, f in there if given]
            for box, feature in faces(old):
                seen += 1
                middle = box[:2] + box[2:] / 2
                near = [(np.hypot(*(b[:2] + b[2:] / 2 - middle)), f) for b, f in there]
                near = min(near, key=lambda x: x[0]) if near else (1e9, None)
                if near[0] < box[2]:
                    scores.append(float(reader.match(feature, near[1], cv2.FaceRecognizerSF_FR_COSINE)))
                    pairs.append((scores[-1], k, box))
        rows.append({"shot": number, "start": shot["start"], "count": shot["count"], "people": shot["people"], "spots": shot.get("spots"),
                     "face": round(float(np.mean(scores)), 3) if scores else None, "given": round(float(np.mean(alike)), 3) if alike else None, "faces": seen, "face_found": round(len(scores) / seen, 2) if seen else None,
                     "psnr": round(float(10 * np.log10(255 ** 2 / np.mean(errors))), 2) if errors else None,
                     "ssim": round(float(np.mean(likeness)), 3) if likeness else None,
                     "sharp": round(float(np.divide(*np.mean(sharp, axis=0)[::-1])), 2) if sharp else None, "scores": scores, "alike": alike})
        # 장면의 1/4, 3/4 지점
        for k in (span[len(span) // 4], span[len(span) * 3 // 4]):
            pair = [cv2.resize(clips[n][k], (640, 640 * height // width), interpolation=cv2.INTER_AREA) for n in ("driving", "result")]
            cv2.putText(pair[0], f"{number}: {k}", (8, 28), 0, 0.8, (255, 255, 0), 2)
            strips.append(np.vstack(pair))
        for _, k, box in sorted(pairs, key=lambda x: x[0])[:: max(len(pairs) - 1, 1)]:   # 가장 덜 닮은 얼굴과 가장 닮은 얼굴
            x, y, w, h = box
            r = int(max(w, h))
            cx, cy = int(x + w / 2) + r, int(y + h / 2) + r
            pair = [cv2.resize(cv2.copyMakeBorder(cv2.resize(clips[n][k], (width, height)), r, r, r, r, cv2.BORDER_REPLICATE)[cy - r:cy + r, cx - r:cx + r], (300, 300), interpolation=cv2.INTER_CUBIC)
                    for n in ("driving", "result")]
            cv2.putText(pair[0], f"{number}: {k}", (6, 24), 0, 0.7, (255, 255, 0), 2)
            cv2.putText(pair[1], f"{_:.2f}", (6, 24), 0, 0.7, (255, 255, 0), 2)
            zooms.append(np.vstack(pair))
    every, likes = ([s for r in rows for s in r.pop(key)] for key in ("scores", "alike"))
    total = sum(r["faces"] for r in rows)
    weight = [r["count"] for r in rows]
    out = {"face": round(float(np.mean(every)), 3) if every else None, "face_low": round(float(np.percentile(every, 10)), 3) if every else None,
           "given": round(float(np.mean(likes)), 3) if likes else None, "face_found": round(len(every) / total, 3) if total else None,
           **{key: round(float(np.average([r[key] or 0 for r in rows], weights=weight)), 3) for key in ("psnr", "ssim", "sharp")}, "shots": rows}
    (job / "same.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, cells, columns in (("same_shots.jpg", strips, 4), ("same_faces.jpg", zooms, 8)):
        if cells:
            cells += [np.zeros_like(cells[0])] * (-len(cells) % columns)
            sheet = np.vstack([np.hstack(cells[i:i + columns]) for i in range(0, len(cells), columns)])
            cv2.imencode(".jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(job / name)
    print(job.name, json.dumps({k: v for k, v in out.items() if k != "shots"}, ensure_ascii=False))
    for r in rows:
        print("  ", json.dumps(r, ensure_ascii=False))
