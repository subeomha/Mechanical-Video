"""MCP 도구를 진짜 MCP 클라이언트로 불러 전체 흐름을 시험한다(GPU·모델 없이).

묶음마다 서버에 시험 폴더(work/mechanical_video_test_<묶음>)와 빈 모델 파일을 만들고 가짜 ComfyUI로 돌린다.
모두 통과하면 시험 폴더를 지운다. 실제 작업 폴더는 건드리지 않는다.
실행: uv run python -X utf8 tests/test_flow.py [기본|합성|고르기|장면|옮기기|취소]   (비우면 여섯 묶음을 동시에)
"""
import asyncio
import contextlib
import json
import os
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from composite import to_rgb
from mcp_server import alone

GROUPS = {"기본": "basic", "합성": "merge", "고르기": "pick", "장면": "shots", "옮기기": "animate", "취소": "cancel"}
GROUP = sys.argv[1] if len(sys.argv) > 1 else ""   # 비우면 모든 묶음을 서로 다른 폴더에서 동시에 돌린다
REMOTE = f"work/mechanical_video_test_{GROUPS.get(GROUP, '')}"
SSH = ["ssh", "-o", "BatchMode=yes", "gpu"]
SETUP = f"""
import json, pathlib, sys
root = pathlib.Path.home() / "{REMOTE}"
sys.path.insert(0, str(root))
python = str(pathlib.Path.home() / "work/mechanical_video/venv130/bin/python")   # av와 numpy가 있는 파이썬(읽기만 한다)
(root / "config.json").write_text(json.dumps({{"comfy_cmd": [python, str(root / "fake_comfy.py")],
                                              "focus_cmd": [python, str(root / "focus.py")],
                                              "models_dir": str(root / "models"), "gpu_check": False}}))
import worker
for key, name in worker.CONFIG["models"].items():
    file = root / "models" / worker.MODEL_FOLDERS[key] / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.touch()
"""
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("통과" if ok else "실패", "|", name, "|", str(detail)[:230], flush=True)


def sound_kept(source, made, start):
    """결과의 소리 조각이 모두 원본의 것과 똑같고, 원본의 start초가 결과의 0초에 오는지 본다."""
    sounds = []
    for path in (source, made):
        with av.open(str(path)) as f:
            sounds.append([(bytes(p), float(p.pts * p.time_base), float(p.duration * p.time_base)) for p in f.demux(audio=0) if p.dts is not None])
            length = float(f.streams.video[0].duration * f.streams.video[0].time_base)
    when = {data: moment for data, moment, _ in sounds[0]}
    late = [abs(when.get(data, 1e9) - moment - start) for data, moment, _ in sounds[1]]
    gaps = sounds[1][0][1], length - sounds[1][-1][1] - sounds[1][-1][2]   # 앞과 뒤에 빈 곳
    return max(late) < 0.001 and max(gaps) < 0.03, (len(late), round(max(late), 5), [round(x, 3) for x in gaps])


async def main():
    subprocess.run([*SSH, f"mkdir -p {REMOTE}"], check=True, stdin=subprocess.DEVNULL)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "server/worker.py", "server/focus.py", "tests/fake_comfy.py", f"gpu:{REMOTE}/"],
                   check=True, stdin=subprocess.DEVNULL, cwd=HERE.parent)
    subprocess.run([*SSH, "python3 -"], check=True, input=SETUP.encode())
    tmp = Path(tempfile.mkdtemp(prefix="mv_시험_"))   # 한글 경로도 함께 시험한다
    # 6초, 25fps, 소리 있는 가로 영상: 움직이는 네모. 두 사람 영상에는 멈춰 있는 분홍 네모가 하나 더 있다
    for name, pair in (("원본 영상.mp4", False), ("두 사람.mp4", True)):
        with av.open(str(tmp / name), "w") as dst:
            v = dst.add_stream("libx264", rate=25)
            v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = 1280, 720, "yuv420p"
            a = dst.add_stream("aac", rate=44100, layout="mono")
            for i in range(150):
                image = Image.new("RGB", (1280, 720), (40, 60, 90))
                if pair:
                    ImageDraw.Draw(image).rectangle([1060, 250, 1200, 600], fill=(240, 200, 200))
                ImageDraw.Draw(image).rectangle([i * 7, 200, i * 7 + 150, 600], fill=(230, 120, 60))
                dst.mux(v.encode(av.VideoFrame.from_image(image)))
            dst.mux(v.encode())
            for i in range(258):
                sound = av.AudioFrame(format="fltp", layout="mono", samples=1024)
                sound.planes[0].update((np.sin(np.arange(1024) * (0.05 + i / 2000)) * 0.4).astype(np.float32))
                sound.sample_rate, sound.pts, sound.time_base = 44100, i * 1024, Fraction(1, 44100)
                dst.mux(a.encode(sound))
            dst.mux(a.encode())
    with av.open(str(tmp / "장면.mp4"), "w") as dst:   # 두 사람 2초, 사람 없음 1초(잠깐 사람으로 잘못 찾을 얼룩이 튀어 다님), 화면 아래에서 잘린 분홍 사람 2초
        v = dst.add_stream("libx264", rate=25)
        v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = 1280, 720, "yuv420p"
        a = dst.add_stream("aac", rate=44100, layout="mono")
        for i in range(125):
            image = Image.new("RGB", (1280, 720), (40, 60, 90) if i < 50 else (120, 150, 20) if i < 75 else (90, 20, 60))
            draw = ImageDraw.Draw(image)
            if i < 50:
                draw.rectangle([200 + i, 200, 350 + i, 600], fill=(230, 120, 60))
                draw.rectangle([850, 250, 990, 610], fill=(240, 200, 200))
            elif 52 <= i < 58:
                draw.rectangle([(i * 397) % 1100, (i * 211) % 550, (i * 397) % 1100 + 45, (i * 211) % 550 + 60], fill=(230, 120, 60))
            elif i >= 75:
                draw.rectangle([440 + i, 150, 740 + i, 720], fill=(240, 200, 200))
            dst.mux(v.encode(av.VideoFrame.from_image(image)))
        dst.mux(v.encode())
        for i in range(215):
            sound = av.AudioFrame(format="fltp", layout="mono", samples=1024)
            sound.planes[0].update((np.sin(np.arange(1024) * (0.05 + i / 2000)) * 0.4).astype(np.float32))
            sound.sample_rate, sound.pts, sound.time_base = 44100, i * 1024, Fraction(1, 44100)
            dst.mux(a.encode(sound))
        dst.mux(a.encode())
    Image.new("RGBA", (601, 1203), (0, 160, 90, 255)).save(tmp / "인물.png")

    server = StdioServerParameters(command=sys.executable, args=["-X", "utf8", str(HERE.parent / "mcp_server.py")],
                                   env={**os.environ, "MV_REMOTE": REMOTE, "MV_OUTPUTS": str(tmp / "outputs"), "MV_POLL_S": "2"})
    # 합성 묶음은 Claude 창 두 개에서 켠 것처럼 서버를 하나 더 띄워, 같은 작업을 서로 받으려고 할 때도 본다
    async with Client(stdio_client(server)) as client, Client(stdio_client(server)) if GROUP == "합성" else contextlib.nullcontext():
        async def call(tool, **args):
            answer = await client.call_tool(tool, args)
            text = next((c.text for c in answer.content if c.type == "text"), "")
            return answer, (text if answer.is_error else json.loads(text))

        async def finish(job_id, states=("done", "fetched", "failed", "cancelled")):
            seen = []
            for _ in range(60):
                _, s = await call("video_status", job_id=job_id)
                seen.append(s["state"])
                if s["state"] in states:
                    return s, seen
                await asyncio.sleep(1)
            return s, seen

        def media():
            """서버의 시험 폴더에 남은 영상·그림·요청 글."""
            out = subprocess.run([*SSH, f"cd {REMOTE}/jobs && find . -type f ! -name status.json ! -name comfy.log ! -name cancel"],
                                 capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
            return out.split()

        tools = [t.name for t in (await client.list_tools()).tools]
        check("도구 7개", len(tools) == 7, tools)
        base = {"video_path": str(tmp / "원본 영상.mp4"), "image_path": str(tmp / "인물.png")}

        if GROUP == "기본":
            # 잘못된 입력은 서버에 올리기 전에 막는다
            for name, extra, word in [("없는 파일", {"video_path": "C:/없음.mp4", "prompt": "x"}, "파일이 없습니다"),
                                      ("잘못된 mode", {"mode": "swap", "prompt": "x"}, "mode"),
                                      ("너무 긴 구간", {"duration_s": 99, "prompt": "x"}, "범위"),
                                      ("빈 prompt", {"prompt": " "}, "prompt"),
                                      ("명령 끼워 넣기", {"person_index": "0;id", "prompt": "x"}, "person_index"),
                                      ("영상이 아닌 파일", {"video_path": str(tmp / "인물.png"), "prompt": "x", "if_busy": "wait"}, "프레임")]:
                r, d = await call("submit_video", **{**base, **extra})
                check(f"거절: {name}", r.is_error and word in d, d)
            r, d = await call("video_status", job_id="../../etc")
            check("거절: 이상한 작업 번호", r.is_error and "형식" in d, d)

            r, d = await call("preview_inputs", video_path=base["video_path"], image_paths=[base["image_path"]], start_s=1, duration_s=2)
            check("미리 보기", not r.is_error and d["size"] == "1280x720" and len(d["shots"]) == 1 and any(c.type == "image" for c in r.content), d)

            drafts = list((tmp / "outputs").iterdir())
            check("거절한 작업은 흔적을 남기지 않는다", not drafts, drafts)

            _, health = await call("gpu_status")
            if health["gpu"]["processes"]:
                r, d = await call("submit_video", **base, prompt="a person walks")
                check("다른 사람이 쓰면 묻는다", r.is_error and "wait" in d, d)

            # 정상 흐름: 1초부터 5초(125프레임 → 구간 2개)
            r, job = await call("submit_video", **base, prompt="정상 a person walks", start_s=1, size="480p", reference_scale=0.4, upscale=2, if_busy="wait",
                                tuning={"shift": 8, "fast_strength": 1.0}, evaluate=True, focus="off")
            check("제출", not r.is_error and job["frames"] == 125 and job["size"] == "896x512", job)
            r2, d = await call("fetch_video", job_id=job["job_id"])
            check("끝나기 전 받기는 거절", r2.is_error, d)
            s, seen = await finish(job["job_id"])
            check("완료와 진행률", s["state"] in ("done", "fetched") and "running" in seen and s["total_steps"] == 12, (sorted(set(seen)), s["message"]))
            r, got = await call("fetch_video", job_id=job["job_id"])
            kinds = [c.type for c in r.content]
            check("받기(영상 경로 + 비교 그림)", not r.is_error and kinds == ["text", "image"] and Path(got["video"]).exists(), got)
            folder = Path(got["video"]).parent
            masks = sorted(f.name for f in folder.glob("mask_*.mp4"))
            check("평가용 마스크도 받음", masks == ["mask_in.mp4", "mask_out.mp4", "mask_ref.mp4"], masks)
            with av.open(got["video"]) as f:
                seconds = [round(float(x.duration * x.time_base), 2) for x in f.streams]
                check("길이·소리 유지", len(seconds) == 2 and all(abs(x - 5) < 0.12 for x in seconds), seconds)
            kept = sound_kept(tmp / "원본 영상.mp4", got["video"], 1)
            check("원본의 소리를 다시 압축하지 않고 그대로 옮김", kept[0], kept)

            left = media()
            check("받은 뒤 서버에 남은 영상·그림 없음", not left, left)

        if GROUP == "합성":
            # 인물 둘레만 만들어 원본 위에 합치기. relight는 장면까지 그리게 한 뒤 인물만 가져온다
            for relight in (True, False):
                r, job = await call("submit_video", **base, prompt="합성 a person walks", start_s=3, duration_s=2, if_busy="wait",
                                    tuning={"focus_margin": 0.2, "relight": relight}, focus_below=0.2, evaluate=True)
                check("인물 확대 제출", not r.is_error and job["size"] == "1280x720" and job["frames"] == 49, job)
                s, _ = await finish(job["job_id"])
                r, got = await call("fetch_video", job_id=job["job_id"])
                check(f"인물 확대 완료(빛 맞춤 {relight})", not r.is_error and s["focus"]["shots"][0]["window"][2] < 1000 and s["total_steps"] == 6, s.get("focus") or s["message"])
                folder = Path(got["video"]).parent
                clips = {}
                for name in ("driving", "result", "s0_generated"):
                    with av.open(str(folder / f"{name}.mp4")) as f:
                        clips[name] = [to_rgb(x) for x in f.decode(video=0)]
                        sounds = len(f.streams.audio)
                        if name == "result":
                            kept = sound_kept(tmp / "원본 영상.mp4", got["video"], 3)
                            check("합친 영상에도 원본의 소리 그대로", sounds == 1 and kept[0], kept)
                k = 24
                before, after = clips["driving"][k].astype(int), clips["result"][k].astype(int)
                box = before[..., 0] > 140
                y, x = box.nonzero()
                inside = after[y.min() + 5:y.max() - 5, x.min() + 5:x.max() - 5]
                far = abs(after - before)[:, :max(x.min() - 90, 1)]
                near = abs(after - before)[y.min() - 40:y.min() - 6, x.min():x.max()]
                check("인물은 바뀜(자리가 맞음)", (inside[..., 1] > 170).mean() > 0.99 and (inside[..., 0] < 60).mean() > 0.99, inside.mean((0, 1)))
                check("먼 배경은 원본 그대로", far.mean() < 0.7, far.mean())
                check("경계의 색 차이를 없앰", near.mean() < 2.5, near.mean())
                left = media()
                check("합성 작업도 서버에 남기지 않음", not left, left)
            # 첫 난수(7)로는 화면 전체를 인물로 그린다. 서버가 알아차리고 다시 만들어야 한다
            r, job = await call("submit_video", **{**base, "seed": 7}, prompt="합성 EXTRA", start_s=3, duration_s=2, if_busy="wait")
            s, _ = await finish(job["job_id"])
            r, got = await call("fetch_video", job_id=job["job_id"])
            shot = s["focus"]["shots"][0] if s.get("focus") else {}
            check("원본과 어긋난 장면은 다시 만듦", not r.is_error and shot.get("tries") == 2 and shot["match"] > 0.7 and s["total_steps"] == 12, shot or s["message"])
            with av.open(got["video"]) as f:
                made = [to_rgb(x) for x in f.decode(video=0)][24]
            check("다시 만든 것을 씀", ((made[..., 1] > 170) & (made[..., 0] < 60)).sum() > 20000 and (made[..., 0] > 240).mean() < 0.001, (made[..., 0] > 240).mean())
            left = media()
            check("다시 만든 작업도 서버에 남기지 않음", not left, left)
            odd = [str(x) for x in (tmp / "outputs").rglob("*") if x.name == "merge_error.txt" or x.suffix == ".part"]
            check("두 창이 같은 작업을 받아도 부딪히지 않음", not odd, odd)
            result = Path(got["video"])
            async with alone(result.parent):   # 다른 창이 받는 중인 것처럼 잠가 두면 기다렸다가 합쳐야 한다
                result.unlink()
                waiting = asyncio.create_task(call("fetch_video", job_id=job["job_id"]))
                await asyncio.sleep(4)
                held = not result.exists() and not waiting.done()
            r, d = await waiting
            check("다른 창이 받는 동안 기다림", held and not r.is_error and result.exists(), (held, d))

        if GROUP == "고르기":
            # 두 사람 가운데 한 명만 바꾸기. 가짜 생성기는 두 사람을 모두 초록으로 바꾸므로, 고르지 않은 사람은 합칠 때 원본으로 돌아와야 한다
            pair = {**base, "video_path": str(tmp / "두 사람.mp4")}
            r, job = await call("submit_video", **pair, prompt="둘 a person walks", start_s=3, duration_s=2, if_busy="wait", person_index="0",
                                tuning={"focus_margin": 0.2}, evaluate=True)
            s, _ = await finish(job["job_id"])
            r, got = await call("fetch_video", job_id=job["job_id"])
            check("고른 사람만 확대", not r.is_error and s["focus"]["shots"][0]["window"][2] < 1000, s.get("focus") or s["message"])
            folder, clips = Path(got["video"]).parent, {}
            for name in ("driving", "result"):
                with av.open(str(folder / f"{name}.mp4")) as f:
                    clips[name] = [to_rgb(x).astype(int) for x in f.decode(video=0)]
            before, after = clips["driving"][-1], clips["result"][-1]   # 두 사람이 가장 가까운 순간
            y, x = ((before[..., 0] > 140) & (before[..., 1] < 160)).nonzero()
            changed = after[y.min() + 5:y.max() - 5, x.min() + 5:x.max() - 5]
            check("고른 사람은 바뀜", (changed[..., 1] > 170).mean() > 0.99, changed.mean((0, 1)))
            left, top, wide, _ = s["focus"]["shots"][0]["window"]
            kept = abs(after - before)[260:590, 1066:1194]
            check("다른 사람은 원본 그대로", left + wide > 1080 and kept.mean() < 2 and np.percentile(kept, 99) < 12, (left + wide, kept.mean(), np.percentile(kept, 99)))
            _, bad = await call("submit_video", **pair, prompt="둘 a person walks", start_s=3, duration_s=2, if_busy="wait", person_index="4")
            s, _ = await finish(bad["job_id"])
            check("없는 번호는 찾은 번호를 알려 준다", s["state"] == "failed" and "[0, 1]" in s["message"], s["message"])
            r, job = await call("submit_video", **pair, prompt="둘 옮기기", mode="animate", start_s=3, duration_s=2, if_busy="wait", person_index="0", evaluate=True)
            s, _ = await finish(job["job_id"])
            r, got = await call("fetch_video", job_id=job["job_id"])
            with av.open(got["video"]) as f:
                made = [to_rgb(x) for x in f.decode(video=0)][-1]
            parts = ((made[..., 1] > 150) & (made[..., 0] < 100)).any(axis=0)
            check("움직임 옮기기에서 다른 사람을 지움", not r.is_error and np.diff(parts.astype(int)).clip(0).sum() == 1, s.get("fitted") or s["message"])
            left = media()
            check("한 명 고르기도 서버에 남기지 않음", not left, left)

        if GROUP == "장면":
            # 장면이 세 번 바뀌고 두 사람을 각각 다른 인물로: 두 사람 → 사람 없음 → 분홍 사람의 상반신만
            r, d = await call("preview_inputs", video_path=str(tmp / "장면.mp4"), image_paths=[base["image_path"]] * 2, duration_s=6)
            check("장면 나누기", not r.is_error and [round(x["seconds"], 1) for x in d["shots"]] in ([2.0, 1.0, 2.0], [2.0, 1.0, 1.9]), d)
            cast = [{"who": "orange box", "image_path": base["image_path"], "look": "FIRST", "views": [base["image_path"]]}, {"who": "pink box", "image_path": base["image_path"], "look": "SECOND"}]
            r, d = await call("submit_video", video_path=str(tmp / "장면.mp4"), people=cast, image_path=base["image_path"], prompt="x")
            check("거절: 그림을 두 가지로 줌", r.is_error and "하나만" in d, d)
            r, job = await call("submit_video", video_path=str(tmp / "장면.mp4"), people=cast, prompt="film", duration_s=6, if_busy="wait", evaluate=True)
            check("장면 셋, 인물 둘 제출", not r.is_error and job["shots"] == 3, job)
            s, _ = await finish(job["job_id"])
            r, got = await call("fetch_video", job_id=job["job_id"])
            cuts = s["focus"]["shots"] if s.get("focus") else []
            check("장면마다 나오는 사람만", not r.is_error and [x["people"] for x in cuts] == [[0, 1], [], [1]] and cuts[1]["window"] is None, cuts or s["message"])
            check("추가 그림은 그 인물이 나오는 장면에만", cuts and cuts[0]["views"] == 2 and cuts[2]["views"] == 0, [x.get("views") for x in cuts])   # 첫 사람의 추가 그림 + 둘째 사람의 얼굴 확대
            check("온몸은 키로, 상반신은 머리로 맞춤", cuts and cuts[0]["spots"] == {"0": "foot", "1": "foot"} and cuts[2]["spots"] == {"1": "head"}, [x.get("spots") for x in cuts])
            folder, clips = Path(got["video"]).parent, {}
            for name in ("driving", "result"):
                with av.open(str(folder / f"{name}.mp4")) as f:
                    clips[name], sounds = [to_rgb(x).astype(int) for x in f.decode(video=0)], len(f.streams.audio)
            first, last = clips["result"][20], clips["result"][-3]
            check("두 사람이 각자의 인물로", abs(first[400, 300] - (0, 200, 60)).max() < 12 and abs(first[400, 900] - (220, 220, 0)).max() < 12, (first[400, 300], first[400, 900]))
            check("사람 없는 장면은 원본 그대로", abs(clips["result"][60] - clips["driving"][60]).mean() < 0.7, abs(clips["result"][60] - clips["driving"][60]).mean())
            check("셋째 장면도 둘째 인물로, 길이와 소리 유지", abs(last[600, 640] - (220, 220, 0)).max() < 12 and len(clips["result"]) == len(clips["driving"]) and sounds == 1, (last[600, 640], len(clips["result"]), sounds))
            left = media()
            check("여러 장면도 서버에 남기지 않음", not left, left)

        if GROUP == "옮기기":
            # 움직임 옮기기: 화면은 새 인물 그림의 비율이고, 원본은 인물 둘레만 잘라 넣는다
            r, job = await call("submit_video", **base, prompt="옮기기 a person walks", mode="animate", start_s=3, duration_s=2, if_busy="wait", evaluate=True)
            check("움직임 옮기기 제출(그림의 비율)", not r.is_error and job["size"] == "672x1344", job)
            s, _ = await finish(job["job_id"])
            r, got = await call("fetch_video", job_id=job["job_id"])
            check("움직임 옮기기 완료", not r.is_error and s.get("fitted") and not s.get("focus"), s.get("fitted") or s["message"])
            folder = Path(got["video"]).parent
            with av.open(got["video"]) as f:
                made, sounds = [to_rgb(x) for x in f.decode(video=0)], len(f.streams.audio)
            y, x = (made[24][..., 1] > 150).nonzero()
            check("그림의 크기, 소리, 합치지 않음", made[0].shape[:2] == (1344, 672) and len(made) == 49 and sounds == 1 and not (folder / "s0_generated.mp4").exists(), (made[0].shape, len(made), sounds))
            check("인물이 화면 안에 다 들어옴", y.min() > 10 and y.max() < 1333 and x.min() > 10 and x.max() < 661 and abs((y.max() - y.min()) / 1344 - s["fitted"]["person_height"] / s["fitted"]["window"][3]) < 0.03,
                  (x.min(), x.max(), y.min(), y.max()))
            kept = sound_kept(tmp / "원본 영상.mp4", got["video"], 3)
            check("움직임을 옮긴 영상에도 원본의 소리 그대로", kept[0], kept)
            left = media()
            check("움직임 옮기기도 서버에 남기지 않음", not left, left)

        if GROUP == "취소":
            # 실패 이유가 그대로 전달되는지, 도는 작업과 대기 작업을 취소할 수 있는지
            _, bad = await call("submit_video", **base, prompt="FAIL", duration_s=1, if_busy="wait")
            s, _ = await finish(bad["job_id"])
            check("실패 이유 전달", s["state"] == "failed" and "out of memory" in s["message"], s["message"])
            left = media()
            check("실패한 작업도 남기지 않음", not left, left)
            _, slow = await call("submit_video", **base, prompt="SLOW", duration_s=1, if_busy="wait")
            _, queued = await call("submit_video", **base, prompt="뒤 작업", duration_s=1, if_busy="wait")
            await finish(slow["job_id"], ("running",))
            _, s = await call("video_status", job_id=queued["job_id"])
            check("한 번에 하나만 실행", s["state"] == "queued", s["state"])
            _, third = await call("submit_video", **base, prompt="취소할 대기 작업", duration_s=1, if_busy="wait")
            await call("cancel_video", job_id=third["job_id"])
            left = [x for x in media() if third["job_id"] in x]
            check("대기 작업을 취소하면 바로 지움", not left, left)
            await call("cancel_video", job_id=slow["job_id"])
            s, _ = await finish(slow["job_id"])
            check("도는 작업 취소", s["state"] == "cancelled", s["message"])
            s, _ = await finish(queued["job_id"])
            check("취소 뒤 다음 작업 진행", s["state"] in ("done", "fetched"), s["state"])
            saved = tmp / "outputs" / queued["job_id"] / "result.mp4"
            for _ in range(20):   # fetch_video를 부르지 않아도 받아 와야 한다
                _, s = await call("video_status", job_id=queued["job_id"])
                if s["state"] == "fetched":
                    break
                await asyncio.sleep(1)
            left = media()
            check("부르지 않아도 받고 서버에서 지움", saved.exists() and s["state"] == "fetched" and not left, (s["state"], left))

            # 실행기가 갑자기 죽어도 다음에 부를 때 지운다
            _, dead = await call("submit_video", **base, prompt="SLOW", duration_s=1, if_busy="wait")
            await finish(dead["job_id"], ("running",))
            subprocess.run([*SSH, "pkill -9 -f '[m]echanical_video_test_cancel/worker.py run'"], stdin=subprocess.DEVNULL)
            s, _ = await finish(dead["job_id"])
            left = media()
            check("실행기가 죽은 작업도 지움", s["state"] == "failed" and not left, (s["message"], left))
            r, d = await call("cancel_video", job_id=slow["job_id"])
            check("끝난 작업 취소는 거절", r.is_error, d)
            _, last = await call("submit_video", **base, prompt="SLOW", duration_s=1, if_busy="wait")
            await finish(last["job_id"], ("running",))

    if GROUP == "취소":   # 이 PC가 꺼진 동안 실행기가 죽어도 서버가 스스로 지운다
        before = media()
        subprocess.run([*SSH, "pkill -9 -f '[m]echanical_video_test_cancel/worker.py run'; sleep 6"], stdin=subprocess.DEVNULL)
        check("PC 없이 실행기가 죽어도 바로 지움", before and not media(), (before, media()))
    where = subprocess.run([*SSH, f"readlink -f {REMOTE}/jobs; stat -f -c %T {REMOTE}/jobs/"], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.split()
    check("영상·그림은 디스크가 아니라 메모리에만", where[0].startswith("/dev/shm/") and where[1] == "tmpfs", where)
    left = subprocess.run([*SSH, f"sleep 4; pgrep -fa '[m]echanical_video_test_{GROUPS[GROUP]}/' || echo 없음"],
                          capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL).stdout.strip()
    check("남은 프로세스 없음", left == "없음", left)
    if all(results):
        subprocess.run([*SSH, f"rm -rf {where[0]} ~/{REMOTE}"], check=True, stdin=subprocess.DEVNULL)
    print(f"\n{sum(results)}/{len(results)} 통과 | 임시 폴더 {tmp}")
    return 0 if all(results) else 1


if GROUP:
    sys.exit(asyncio.run(main()))
runs = [(name, subprocess.Popen([sys.executable, "-X", "utf8", __file__, name], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8")) for name in GROUPS]
failed = 0
for name, one in runs:
    text = one.communicate()[0]
    failed += one.returncode != 0
    lines = text.splitlines()
    print(f"[{name}] 종료 {one.returncode} | {lines[-1] if lines else ''}")
    if one.returncode:
        print("\n".join([x for x in lines if x.startswith("실패")] + [x for x in lines if "Error" in x and not x.startswith(("통과", "실패", "Tool '"))][-2:]))
print("모두 통과" if not failed else f"실패한 묶음 {failed}개")
sys.exit(bool(failed))
