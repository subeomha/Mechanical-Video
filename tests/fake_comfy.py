"""시험용 가짜 ComfyUI: GPU와 모델 없이 제출·진행·결과·실패·취소 흐름만 확인한다.

그래프의 연결이 끊긴 곳이 있으면 진짜처럼 400으로 거절한다. 노드 입력 이름이 맞는지는 확인하지 못한다.
prompt에 FAIL이 있으면 실행 오류를, SLOW가 있으면 오래 걸리는 작업을 흉내 낸다.
시험 영상의 주황 네모와 분홍 네모를 인물로 보고 마스크를 만든다. 네모의 위쪽 1/6이 머리다. 결과에서는 네모를 모두 초록으로 바꾼다(배경은 살짝 밝게).
prompt에 EXTRA가 있고 난수가 7이면 화면 전체를 인물로 잘못 그린다.
새 인물을 두 명 넣은 작업에서는 마스크의 색(파랑, 빨강)에 따라 초록과 노랑으로 칠한다.
"""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import av
import numpy as np
from PIL import Image

option = dict(zip(sys.argv, sys.argv[1:]))
port, source, target = int(option["--port"]), Path(option["--input-directory"]), Path(option["--output-directory"])
history = {}


def write(name, frames, rate):
    with av.open(str(target / f"{name}_00001_.mp4"), "w") as dst:
        out = dst.add_stream("libx264", rate=rate, options={"crf": "8"})
        out.codec_context.height, out.codec_context.width = frames[0].shape[:2]
        out.codec_context.pix_fmt = "yuv420p"
        out.codec_context.colorspace = out.codec_context.color_primaries = out.codec_context.color_range = 1   # 진짜 ComfyUI처럼 BT.709로 저장한다
        for frame in frames:
            dst.mux(out.encode(av.VideoFrame.from_ndarray(frame, format="rgb24").reformat(format="yuv420p", dst_colorspace=1)))
        dst.mux(out.encode())


def paint(video, name, change, part=slice(None)):
    with av.open(str(source / video)) as src:
        rate = src.streams.video[0].average_rate
        frames = [f.to_ndarray(format="rgb24") for f in src.decode(video=0)][part]
    write(name, [np.clip(change(f.astype(float), f[..., :1] > 140), 0, 255).astype(np.uint8) * np.ones((1, 1, 3), np.uint8)
                 for f in frames], rate)


def colored(first, second, blank):
    """사람마다 다른 색으로 칠한 마스크. 초록 값이 큰 분홍 네모가 두 번째 사람이다."""
    return lambda f, box: np.where(box, np.where(f[..., 1:2] > 160, second, first), blank)


def by_name(text):
    """이름이 가리키는 사람. 화면에 한 명뿐이면 진짜 SAM처럼 어느 이름으로 찾아도 그 사람을 가리킨다."""
    def look(f, box):
        second = box & (f[..., 1:2] > 160)
        one = second if "pink" in text else box & ~second
        return (one if one.any() else box) * 255
    return look


def head(f, box):
    """네모마다 위에서 1/6."""
    out = np.zeros(box.shape)
    for one in (box & (f[..., 1:2] <= 160), box & (f[..., 1:2] > 160)):
        rows = one[..., 0].any(axis=1).nonzero()[0]
        if len(rows):
            top = rows[0] + (rows[-1] - rows[0]) // 6
            out[:top] += one[:top] * 255
    return out


def work(graph, number):
    video = graph["video"]["inputs"]["file"]
    if "positive" not in graph:   # 인물 찾기 단계
        time.sleep(1)
        for node in list(graph.values()):
            if node["class_type"] != "SaveVideo":
                continue
            name = node["inputs"]["filename_prefix"].removeprefix("mask_")
            if name.startswith("view"):   # 흰 바탕에 파랑으로 칠한 사람 하나
                width, height = Image.open(source / f"{name.replace('head', '')}.png").size
                picture = np.full((height, width, 3), 0 if "head" in name else 255, np.uint8)
                picture[height // 8:height // 2 if "head" in name else height, width // 6:-(width // 6)] = 255 if "head" in name else (0, 0, 255)
                write(f"mask_{name}", [picture], 1)
                continue
            if name.startswith("ref"):
                width, height = Image.open(source / graph[f"image{name[-1]}"]["inputs"]["image"]).size   # 진짜처럼 그림과 같은 크기로 저장한다(홀수면 실패한다)
                picture = np.full((height, width, 3), 255, np.uint8)
                picture[height // 6 if "head" in name else height:] = 0
                write(f"mask_{name}", [picture], 1)
                continue
            shot, kind = name.split("_")
            clip, text = graph[shot]["inputs"], graph.get(f"text_{kind}", {"inputs": {"text": ""}})["inputs"]["text"]
            look = {"find": colored((0, 0, 255), (255, 0, 0), 255), "head": head}.get(
                kind, by_name(text))
            paint(video, f"mask_{name}", look, slice(clip["batch_index"], clip["batch_index"] + clip["length"]))
        history[number] = {"status": {"status_str": "success", "messages": []}, "outputs": {}}
        return
    text = graph["positive"]["inputs"]["text"]
    steps = graph["sigmas"]["inputs"]["steps"]
    for _ in [k for k in graph if k.startswith("sample") and k != "sampler"]:
        for i in range(1, steps + 1):
            time.sleep(5 if "SLOW" in text else 0.3)
            print(f"{i}/{steps} [00:00<00:00]", flush=True)
    if "FAIL" in text:
        error = {"node_type": "SamplerCustom", "exception_message": "CUDA out of memory (시험)"}
        history[number] = {"status": {"status_str": "error", "messages": [["execution_error", error]]}, "outputs": {}}
        return
    looks = {"result": lambda f, box: np.where(box, (0, 200, 60), f + 8.0),
             "mask_all": colored((255, 0, 0), (0, 0, 255), 0)}   # 결과에서 찾은 순서는 원본과 다를 수 있다
    colors = graph.get("pose_mask_video", {"inputs": {"file": ""}})["inputs"]["file"]
    if colors:   # 고른 사람의 색 마스크를 따른다
        with av.open(str(source / colors)) as src:
            order = iter([f.to_ndarray(format="rgb24") for f in src.decode(video=0)])
        looks["result"] = lambda f, box, old=looks["result"]: (lambda m: np.where(m[..., :1] > 127, (220, 220, 0), old(f, box)))(next(order))
    if "EXTRA" in text and graph["sample0"]["inputs"]["noise_seed"] == 7:
        looks = {"result": lambda f, box: np.full(f.shape, 250.0), **dict.fromkeys(("mask_out", "mask_all"), lambda f, box: np.full(box.shape, 255.0))}
    for node in graph.values():
        if node["class_type"] == "SaveVideo":
            name = node["inputs"]["filename_prefix"]
            kind = name.split("_", 1)[1] if name[0] == "s" and name[1].isdigit() else name
            paint(video, name, looks.get(kind, lambda f, box: box * 255))
    history[number] = {"status": {"status_str": "success", "messages": []}, "outputs": {}}


class Handler(BaseHTTPRequestHandler):
    def answer(self, data, code=200):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.answer({} if self.path == "/system_stats" else {k: v for k, v in history.items() if self.path.endswith(k)})

    def do_POST(self):
        graph = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"]
        broken = [f"{k}.{name}" for k, n in graph.items() for name, v in n["inputs"].items()
                  if isinstance(v, list) and v[0] not in graph]
        if broken:
            return self.answer({"error": "끊긴 연결", "node_errors": broken}, 400)
        number = f"p{len(history) + 1}"
        threading.Thread(target=work, args=(graph, number), daemon=True).start()
        self.answer({"prompt_id": number})

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
