"""Mechanical-Video MCP 서버 (이 PC에서 stdio로 실행).

영상 속 인물 바꾸기(replace)와 움직임 옮기기(animate)를 GPU 서버의 SCAIL-2로 처리한다.
입력 자르기·크기 맞추기와 비교 그림 만들기는 이 PC에서, 생성만 서버에서 한다.
서버와는 ssh·scp로만 통신하므로 서버에 열린 포트나 인증 정보가 필요 없다.
끝난 영상은 이 서버가 켜져 있는 동안 자동으로 받아 오고, 받은 뒤 GPU 서버의 영상·그림을 지운다.
"""
import asyncio
import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

import av
import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image as Pic
from PIL import ImageOps

from composite import OUTPUTS, add_video, add_sound, composite, to_frame, to_rgb
from shots import describe, find_shots

try:
    import msvcrt
except ImportError:      # Windows가 아니면
    import fcntl
    msvcrt = None

HERE = Path(__file__).resolve().parent
HOST = os.environ.get("MV_HOST", "gpu")
REMOTE = os.environ.get("MV_REMOTE", "work/mechanical_video")   # 서버 홈 폴더 기준
POLL_S = float(os.environ.get("MV_POLL_S", 30))   # 끝난 영상을 받으러 확인하는 간격
SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
ID_RE = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")
AREAS = {"480p": 896 * 512, "720p": 1280 * 704}
LARGEST = 1920   # 인물을 잘라 만들 때 받는 원본의 가장 긴 변(더 크면 줄인다)
QUALITY = {"fast": {"steps": 6, "cfg": 1.0}, "high": {"steps": 40, "cfg": 5.0}}   # 공식 작업 흐름의 두 설정

if not re.fullmatch(r"[A-Za-z0-9_./-]+", REMOTE) or not re.fullmatch(r"[A-Za-z0-9_.@-]+", HOST) or HOST.startswith("-"):
    raise SystemExit("MV_HOST 또는 MV_REMOTE에 쓸 수 없는 글자가 있습니다.")


@contextlib.asynccontextmanager
async def lifespan(_server):
    task = asyncio.create_task(collect_finished())
    try:
        yield {}
    finally:
        task.cancel()


mcp = MCPServer("mechanical-video", lifespan=lifespan, instructions=(
    "GPU 서버에서 영상 속 인물을 다른 인물로 바꾸거나(replace) 영상의 움직임을 그림 속 인물에 옮긴다(animate). "
    "장면이 여러 번 바뀌는 30초까지의 영상과, 세 사람까지 각각 다른 인물로 바꾸는 일을 한 번에 처리한다. "
    "순서: submit_video로 제출 → video_status로 확인 → 끝나면 fetch_video로 본다. 생성에는 몇 분 넘게 걸리니 "
    "상태를 짧은 간격으로 되풀이해 묻지 않는다. 영상과 그림은 GPU 서버에 남기지 않는다: 끝난 영상은 자동으로 이 PC에 받고 "
    "서버에서 지운다. 서버는 여러 사람이 함께 쓴다. GPU를 쓰는 사람이 있다는 답을 받으면 "
    "사용자에게 알리고 기다릴지 함께 쓸지 물은 뒤 if_busy를 정한다. 실존 인물은 본인 동의를 받은 경우에만 쓴다."))


# ---------------------------------------------------------------- 서버 통신

async def run(program, *args, stdin=b"", cwd=None, timeout=60):
    """stdin을 꼭 따로 준다. 비워 두면 ssh가 MCP 통신용 표준 입력을 먹어 버린다."""
    process = await asyncio.create_subprocess_exec(
        program, *args, cwd=cwd, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(process.communicate(stdin), timeout)
    except (TimeoutError, asyncio.CancelledError) as e:
        process.kill()
        await process.wait()
        if isinstance(e, asyncio.CancelledError):
            raise
        raise ToolError(f"{program}이 {timeout}초 안에 끝나지 않았습니다. 서버 연결을 확인하세요.")
    if process.returncode:
        raise ToolError(f"{program} 실패(종료 코드 {process.returncode}): {err.decode('utf-8', 'replace').strip()[-600:]}")
    return out


async def worker(command, job_id="", payload=None):
    if job_id and not ID_RE.fullmatch(job_id):
        raise ToolError(f"작업 번호 형식이 아닙니다: {job_id}")
    out = await run("ssh", *SSH, HOST, f"python3 {REMOTE}/worker.py {command} {job_id}".strip(),
                    stdin=b"" if payload is None else json.dumps(payload).encode())
    answer = json.loads(out)
    if "error" in answer:
        raise ToolError(answer["error"])
    return answer


# ---------------------------------------------------------------- 영상·그림 다듬기 (이 PC)

def fit_size(width, height, area):
    """원본 비율을 지키면서 넓이가 area에 가까운, 32의 배수인 크기."""
    ratio = min(max(width / height, 0.4), 2.5)
    return tuple(round(math.sqrt(x) / 32) * 32 for x in (area * ratio, area / ratio))


def source_size(width, height):
    """원본 크기 그대로. 너무 크면 줄이고, 영상으로 저장할 수 있게 짝수로 맞춘다."""
    scale = min(1, LARGEST / max(width, height))
    return tuple(round(x * scale / 2) * 2 for x in (width, height))


def upright(frame):
    image = Pic.fromarray(to_rgb(frame))
    return image.rotate(frame.rotation, expand=True) if frame.rotation else image


def copy_sound(src, dst, track, as_is, start, length):
    """start초부터 length초 동안의 소리를 옮긴다. as_is면 압축된 조각을 그대로, 아니면 AAC로 바꿔 넣는다."""
    if as_is:
        for packet in src.demux(audio=0):
            if packet.pts is None:
                continue
            moment, long = float(packet.pts * packet.time_base) - start, float((packet.duration or 0) * packet.time_base)
            if moment >= length:
                break
            if moment > -1.5 * long:   # 압축을 푸는 데 필요한 바로 앞 조각까지 담는다. 재생은 start부터 된다
                shift = round(start / packet.time_base)
                packet.pts, packet.dts, packet.stream = packet.pts - shift, packet.dts - shift, track
                dst.mux(packet)
        return
    change = av.AudioResampler(format="fltp", layout="stereo", rate=48000, frame_size=1024)
    position = 0
    for part in src.decode(audio=0):
        if part.time is None or part.time < start:
            continue
        if part.time >= start + length:
            break
        part.pts = None
        for piece in change.resample(part):
            piece.pts, position = position, position + piece.samples
            dst.mux(track.encode(piece))
    dst.mux(track.encode())


def prepare_video(source, target, start, duration, area, max_fps):
    """필요한 구간만 잘라 크기·프레임률을 맞춘 mp4를 만든다. (가로, 세로, 프레임 수, fps, 장면 목록)을 돌려준다.

    area를 주면 그 넓이에 맞는 모델용 크기로 자르고, None이면 원본 크기를 지킨다.
    """
    with av.open(str(source)) as src:
        if not src.streams.video:
            raise ToolError("영상 트랙이 없는 파일입니다.")
        stream = src.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        rate = stream.average_rate or stream.guessed_rate
        if not rate:
            raise ToolError("영상의 프레임률을 읽지 못했습니다.")
        fps = rate if rate <= max_fps else type(rate)(max_fps)
        limit = int(duration * fps)
        taken, frames, waiting, looks, size, t0, out = 0, 0, [], [], None, None, None
        if start > 1:
            src.seek(int((start - 1) * av.time_base))
        with av.open(str(target), "w") as dst:
            for frame in src.decode(stream):
                if frame.time is None:
                    continue
                t0 = (stream.start_time or 0) * float(stream.time_base) if t0 is None else t0
                moment = frame.time - t0 - start
                # 목표 시각(k/fps)을 지난 첫 프레임을 고른다. 프레임률이 들쭉날쭉한 영상도 간격이 고르게 된다.
                while taken < limit and moment >= taken / fps - 0.5 / float(rate):
                    image = upright(frame)
                    if out is None:
                        size = fit_size(*image.size, area) if area else source_size(*image.size)
                        out = add_video(dst, fps, size, crf="12", preset="medium")
                        track = src.streams.audio[0] if src.streams.audio else None
                        as_is = track is not None and track.codec_context.codec.canonical_name in ("aac", "mp3")   # mp4에 그대로 담을 수 있는 소리는 다시 압축하지 않는다
                        sound = None if track is None else dst.add_stream_from_template(track) if as_is else dst.add_stream("aac", rate=48000, layout="stereo")
                    waiting.append(np.asarray(ImageOps.fit(image, size, Pic.Resampling.LANCZOS)))
                    taken += 1
                    if frames == 0 or len(waiting) == 4:   # 모델은 4n+1 프레임만 받는다. 남는 끝 프레임은 버린다
                        for ready in waiting:
                            looks.append(describe(ready))
                            dst.mux(out.encode(to_frame(ready)))
                        frames, waiting = frames + len(waiting), []
                if taken >= limit:
                    break
            if frames < 17:
                raise ToolError(f"그 구간에서 읽은 프레임이 {taken}개뿐입니다. start_s와 duration_s를 확인하세요.")
            dst.mux(out.encode())
            if sound:
                with av.open(str(source)) as again:   # 되감으면 맨 앞 조각이 빠지는 파일이 있어 새로 연다
                    if start > 1:
                        again.seek(int((start - 1) * av.time_base))
                    copy_sound(again, dst, sound, as_is, t0 + start, frames / float(fps))
    return *size, frames, float(fps), find_shots(looks)


def prepare_image(source, target, size, scale):
    """인물이 잘리지 않게 영상과 같은 크기의 흰 바탕 가운데 아래에 놓는다. size가 None이면 큰 그림만 줄인다."""
    with Pic.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGBA")
    box = (max(int(size[0] * scale), 1), max(int(size[1] * scale), 1)) if size else [min(2048, max(image.size))] * 2
    image = ImageOps.contain(image, box, Pic.Resampling.LANCZOS)
    size = size or tuple(x + x % 2 for x in image.size)   # 서버가 마스크를 영상으로 저장하므로 짝수여야 한다
    canvas = Pic.new("RGBA", size, "white")
    canvas.alpha_composite(image, ((size[0] - image.width) // 2, size[1] - image.height))
    canvas.convert("RGB").save(target)


def input_sheet(video, images, start, duration, folder, count=6):
    """원본 구간의 화면들과 새 인물 그림들을 한 장에 놓는다. 장면이 여럿이면 장면마다 가운데 화면, 하나면 고르게 뽑은 count장.
    (그림 경로, 영상 정보)를 돌려준다."""
    width, height, frames, fps, shots = prepare_video(video, folder / "part.mp4", start, duration, None, 30)
    picks = {a + n // 2 for a, n in shots} if len(shots) > 1 else {round(i * (frames - 1) / (count - 1)) for i in range(count)}
    with av.open(str(folder / "part.mp4")) as src:
        views = [Pic.fromarray(to_rgb(f)) for i, f in enumerate(src.decode(video=0)) if i in picks]
    for image in images:
        with Pic.open(image) as opened:
            person = ImageOps.exif_transpose(opened).convert("RGBA")
        white = Pic.new("RGBA", person.size, "white")
        white.alpha_composite(person)
        views.append(white.convert("RGB"))
    cells = [ImageOps.contain(x, (460, 460), Pic.Resampling.LANCZOS) for x in views]
    columns = 4
    sheet = Pic.new("RGB", (460 * columns, 460 * math.ceil(len(cells) / columns)), "white")
    for i, cell in enumerate(cells):
        sheet.paste(cell, (i % columns * 460, i // columns * 460))
    sheet.save(folder / "inputs.jpg", quality=88)
    return folder / "inputs.jpg", {"size": f"{width}x{height}", "frames": frames, "fps": round(float(fps), 3),
                                   "shots": [{"start_s": round(a / fps, 2), "seconds": round(n / fps, 2)} for a, n in shots]}


def compare_sheet(files, target, columns=5):
    """같은 시점의 프레임을 파일마다 한 줄씩 놓은 그림(원본이 위, 결과가 아래). 결과의 프레임 수를 돌려준다."""
    rows = []
    for file in files:
        with av.open(str(file)) as src:
            rows.append([Pic.fromarray(to_rgb(f)) for f in src.decode(video=0)])
    count = min(len(r) for r in rows)
    picks = [round(i * (count - 1) / (columns - 1)) for i in range(columns)]
    cells = [(300, round(300 * row[0].height / row[0].width)) for row in rows]
    sheet, y = Pic.new("RGB", (300 * columns, sum(h for _, h in cells)), "white"), 0
    for row, cell in zip(rows, cells):
        for x, k in enumerate(picks):
            sheet.paste(row[k].resize(cell, Pic.Resampling.LANCZOS), (x * 300, y))
        y += cell[1]
    sheet.save(target, quality=85)
    return len(rows[-1])


# ---------------------------------------------------------------- 결과 받고 서버에서 지우기

receiving = asyncio.Lock()   # 자동 받기와 fetch_video가 같은 파일을 동시에 만들지 않게 한다


@contextlib.asynccontextmanager
async def alone(folder):
    """Claude 창 여러 개가 이 서버를 따로 띄워도 한 작업은 한쪽만 받게 한다. 프로그램이 꺼지면 잠금도 풀린다."""
    with open(folder / "lock", "a+b") as file:
        while True:
            try:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1) if msvcrt else fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                await asyncio.sleep(1)
        try:
            yield
        finally:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1) if msvcrt else fcntl.flock(file, fcntl.LOCK_UN)


async def collect(job_id, status):
    """끝난 영상을 받아 해시를 맞춰 본 뒤 서버의 파일을 지운다. 해시가 다르면 지우지 않는다."""
    folder = OUTPUTS / job_id
    folder.mkdir(parents=True, exist_ok=True)
    gone = status["state"] == "missing"   # 서버를 다시 켜면 작업 기록도 없어진다
    if (folder / "result.json").exists():
        status = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    finish = composite if status.get("focus") else add_sound   # 인물만 만든 영상(s<장면>_result.mp4)은 원본 위에 합치고, 한 편으로 만든 영상에는 원본의 소리를 붙인다
    async with alone(folder):
        if not (folder / "result.json").exists():
            for name, digest in status["files"].items():
                target = folder / name.replace("result", "generated")
                part = folder / f"{name}.{secrets.token_hex(4)}.part"
                try:
                    await run("scp", "-q", *SSH, f"{HOST}:{REMOTE}/jobs/{job_id}/{name}", part.name, cwd=folder, timeout=600)
                    if hashlib.sha256(part.read_bytes()).hexdigest() != digest:
                        raise ToolError("받은 영상이 서버의 것과 달라 서버에서 지우지 않았습니다. 다시 받아 보세요.")
                    part.replace(target)
                finally:
                    part.unlink(missing_ok=True)
            (folder / "result.json").write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")   # 다 받았다는 표시
        if not gone:
            await worker("discard", job_id)
        if not (folder / "result.mp4").exists():
            problem = folder / "merge_error.txt"
            try:
                await asyncio.to_thread(finish, folder)
                problem.unlink(missing_ok=True)
            except Exception as e:
                problem.write_text(f"{type(e).__name__}: {e}", encoding="utf-8")
                (folder / "pending").unlink(missing_ok=True)
                raise ToolError(f"받은 영상을 원본과 합치지 못했습니다: {type(e).__name__}: {e}") from e
        (folder / "pending").unlink(missing_ok=True)


async def collect_finished():
    """제출한 작업(pending 표시가 있는 폴더)이 끝났는지 보고, 끝났으면 바로 받아 온다."""
    while True:
        for mark in OUTPUTS.glob("*/pending"):
            job_id = mark.parent.name
            try:
                async with receiving:
                    status = await worker("status", job_id)
                    if status["state"] == "done" or status["state"] in ("fetched", "missing") and (mark.parent / "result.json").exists():
                        await collect(job_id, status)   # 받기만 하고 합치기 전에 꺼졌으면 이어서 합친다
                    elif status["state"] in ("fetched", "failed", "cancelled", "expired", "missing"):
                        mark.unlink(missing_ok=True)
            except Exception as e:   # 한 작업의 문제로 받기가 멈추면 다른 영상이 서버에 남는다. 다음 차례에 다시 한다
                print(f"{job_id} 받기 실패: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        await asyncio.sleep(POLL_S)


# ---------------------------------------------------------------- 도구

@mcp.tool()
async def gpu_status() -> dict:
    """GPU 서버의 빈 메모리, 다른 사람의 작업, 대기열, 빠진 모델 파일을 확인한다."""
    return await worker("health")


@mcp.tool(structured_output=False)
async def preview_inputs(video_path: str, image_paths: list[str], start_s: float = 0, duration_s: float = 5) -> list:
    """제출하기 전에 원본 구간의 화면(장면마다 한 장, 한 장면이면 6장)과 새 인물 그림들(마지막 칸들)을 한 장으로 본다. 서버에 아무것도 보내지 않는다.

    보고 정할 것(submit_video의 인자):
    - prompt: 새 인물의 생김새와 옷(색, 무늬, 신발까지 자세히), 동작, 배경, 빛의 방향과 색을 영어로.
    - people: 두세 사람을 각각 다른 인물로 바꿀 때. 원본에서 누구인지 옷과 머리로 구별해 적는다.
    - person_index: 여러 사람 가운데 일부만 한 인물로 바꿀 때.
    - focus_below: 젖은 바닥이나 거울처럼 발 아래에 반사가 보이면 0.5쯤.
    """
    video, *images = [Path(p).expanduser() for p in (video_path, *image_paths)]
    for file in (video, *images):
        if not file.is_file():
            raise ToolError(f"파일이 없습니다: {file}")
    if not (start_s >= 0 and 1 <= duration_s <= 30):
        raise ToolError("범위: start_s 0 이상, duration_s 1-30")
    with tempfile.TemporaryDirectory() as folder:
        try:
            sheet, info = await asyncio.to_thread(input_sheet, video, images, start_s, duration_s, Path(folder))
        except (av.FFmpegError, OSError) as e:
            raise ToolError(f"입력 파일을 읽지 못했습니다: {e}")
        return [json.dumps(info), Image(data=sheet.read_bytes(), format="jpeg")]


@mcp.tool()
async def submit_video(video_path: str, prompt: str, image_path: str = "", views: list[str] | None = None,
                       people: list[dict] | None = None, mode: str = "replace",
                       start_s: float = 0, duration_s: float = 5, size: str = "720p", quality: str = "fast",
                       max_fps: int = 30, focus: str = "auto", reference_scale: float = 1.0, upscale: float = 1.0,
                       focus_below: float = 0.0,
                       subject_in_video: str = "human",
                       subject_in_image: str = "human", person_index: str = "", seed: int = -1,
                       if_busy: str = "ask", tuning: dict | None = None, evaluate: bool = False) -> dict:
    """영상 작업을 GPU 서버에 제출하고 작업 번호를 바로 돌려준다(생성이 끝날 때까지 기다리지 않는다).

    video_path: 이 PC에 있는 원본 영상의 전체 경로.
    prompt: 완성될 영상을 설명하는 영어 문장. 바뀐 인물의 모습, 동작, 배경과 빛을 모두 적는다.
        옷은 자세히 적을수록 몸을 돌린 뒤에도 잘 유지되고, 빛은 새 인물에 그대로 비친다.
        people을 쓰면 여기에는 배경·빛·동작만 적고 생김새는 look에 적는다.
    image_path: 새로 넣을 인물 그림의 전체 경로(한 명일 때). 온몸이 나온 정면 그림이 가장 좋다.
    views: 같은 인물의 다른 그림(뒷모습, 옆모습, 얼굴이나 옷의 확대) 경로 0-3장. 몸을 돌리거나 얼굴이 크게 나오는 영상에서 같은 인물로 유지된다.
        없으면 image_path에서 얼굴만 크게 잘라 저절로 함께 쓴다.
    people: 두세 사람을 각각 다른 인물로 바꿀 때 image_path 대신 쓴다(replace만). 새 인물마다
        {"who": 원본에서 그 사람을 가리키는 영어(예: "orange robot"), "image_path": 그림 경로, "views": [같은 인물의 다른 그림 0-3장], "look": 새 인물의 생김새와 옷(영어 문장)}.
        who는 다른 사람과 헷갈리지 않게 옷 색을 넣어 적는다(팔이나 뒷모습만 나오는 장면에서는 그 색으로 누구인지 가린다). 그 사람이 나오지 않는 장면에서는 저절로 빠진다.
    mode: replace = 원본 배경을 두고 인물만 바꾼다. animate = 그림 속 인물이 그림의 배경 안에서 원본의 움직임을 따라 한다.
        animate에서는 prompt의 배경도 그림에 맞춰 쓰고, 원본이 온몸이면 그림도 온몸이 나온 것을 쓴다.
        두 방식 모두 원본 구간의 소리(음악)가 그대로 들어간다.
    start_s, duration_s: 쓸 구간(초). duration_s는 1-30.
        replace는 화면이 바뀌는 곳을 스스로 찾아 장면마다 따로 만들고 다시 잇는다. 사람이 없는 장면은 원본 그대로 남는다.
    size: 720p 또는 480p(초안용). 3초 영상을 만드는 데 720p는 약 3분 30초, 480p는 약 1분 20초, 7초 영상은 약 9분과 3분 20초가 걸린다.
    quality: fast(6단계) 또는 high(40단계, 훨씬 느리고 거친 무늬가 생긴 적이 있어 권하지 않는다).
    focus: auto = 원본에서 인물 둘레만 잘라 크게 본다. 얼굴이 또렷하다. replace는 원본 위에 합쳐 배경과 해상도가 그대로 남고,
        animate는 새 인물 그림의 배경과 가로세로 비율로 만든다.
        off = 원본과 같은 비율의 화면 전체를 만든다(animate에서 그림의 비율이 다르면 빈 곳이 흰 띠로 남는다).
    reference_scale: 새 인물의 크기 조절. focus를 쓰면 원본 인물 키에 자동으로 맞춘 값에 곱한다(보통 1).
        focus를 끄면 화면 높이에 대한 비율이다: 원본 인물이 화면 높이의 30%쯤이면 0.3에 가깝게 준다.
    focus_below: replace에서 focus를 쓸 때, 바닥 반사나 긴 그림자를 담으려고 발 아래로 더 넓힐 길이(인물 키에 대한 비율, 0-1.5).
    upscale: 만든 뒤 SeedVR2로 키우는 배율(1이면 안 함, 최대 2). 480p에 2를 주면 약 1792x1024가 된다.
    subject_in_video, subject_in_image: 찾을 대상을 가리키는 영어 낱말(예: human, robot).
    person_index: 여러 사람 가운데 바꿀(움직임을 가져올) 사람의 번호. 먼저 나온 순서이고 같이 나왔으면 왼쪽부터 0이다. 6명까지 구별하고, 비우면 모두.
        replace에서는 고르지 않은 사람이 원본 그대로 남는다. 두 사람을 서로 다른 인물로 바꾸려면 people을 쓴다.
        prompt에는 고른 사람만 설명하고, 함께 보이는 다른 사람은 짧게 덧붙인다.
    seed: 같은 값이면 같은 결과를 노린다. -1이면 무작위.
    if_busy: 다른 사람이 GPU를 쓸 때 — ask(제출하지 않고 알림), wait(빌 때까지 대기), share(메모리가 충분하면 함께 사용).
        wait와 share는 사용자에게 물은 뒤에만 쓴다.
    tuning: 설정 실험용. steps, cfg, fast_strength, dpo_strength, shift, sampler, scheduler, negative,
        upscale_overlap, upscale_color, focus_margin, focus_zoom, clean, relight, face_view 가운데 바꿀 것만 준다.
        face_view = 새 인물 그림에서 얼굴을 크게 잘라 추가 참조로 함께 쓴다(기본 참). relight = replace에서 새 인물에 장면의 빛을 입힌다(기본 참). 거짓이면 그림의 색과 밝기를 그대로 지킨다.
    evaluate: 품질 평가에 쓸 인물 마스크 영상도 함께 받는다.
    """
    if bool(image_path) == bool(people):
        raise ToolError("image_path와 people 가운데 하나만 주세요.")
    if people and views:
        raise ToolError("people을 쓸 때는 views를 각 인물 안에 넣으세요.")
    people = [{"who": "", "look": "", "views": [], **p} for p in people or [{"image_path": image_path, "views": views or []}]]
    if len(people) > 3 or not all(set(p) == {"who", "image_path", "look", "views"} and p["image_path"] and isinstance(p["views"], list) and len(p["views"]) <= 3
                                  and all(isinstance(v, str) for v in (p["who"], p["image_path"], p["look"], *p["views"])) for p in people):
        raise ToolError("people은 {who, image_path, look, views(0-3장)}로 된 1-3명의 목록이어야 합니다.")
    if focus != "auto" and any(p["views"] for p in people):
        raise ToolError("views는 focus=auto에서만 쓸 수 있습니다.")
    if not image_path and (mode != "replace" or focus != "auto" or person_index or not all(p["who"].strip() for p in people)):
        raise ToolError("people은 replace와 focus=auto에서만 쓰고, 모두 who가 있어야 하며, person_index와 함께 쓰지 않습니다.")
    # 서버에 올릴 이름과 그림. 이름은 서버의 reference_name, view_name과 같다
    pictures = {(f"reference{j}.png" if j else "reference.png"): p["image_path"] for j, p in enumerate(people)}
    pictures |= {f"view{j}_{v}.png": path for j, p in enumerate(people) for v, path in enumerate(p["views"])}
    pictures = {name: Path(path).expanduser() for name, path in pictures.items()}
    video = Path(video_path).expanduser()
    for file in (video, *pictures.values()):
        if not file.is_file():
            raise ToolError(f"파일이 없습니다: {file}")
    choices = {"mode": (mode, ("replace", "animate")), "size": (size, tuple(AREAS)), "quality": (quality, tuple(QUALITY)),
               "if_busy": (if_busy, ("ask", "wait", "share")), "focus": (focus, ("auto", "off"))}
    for name, (value, allowed) in choices.items():
        if value not in allowed:
            raise ToolError(f"{name}는 {', '.join(allowed)} 가운데 하나여야 합니다(받은 값: {value}).")
    if not (start_s >= 0 and 1 <= duration_s <= 30 and 8 <= max_fps <= 30 and 0.1 <= reference_scale <= 1
            and 1 <= upscale <= 2 and 0 <= focus_below <= 1.5):
        raise ToolError("범위: start_s 0 이상, duration_s 1-30, max_fps 8-30, reference_scale 0.1-1, upscale 1-2, "
                        "focus_below 0-1.5")
    if not re.fullmatch(r"(\d+(,\d+)*)?", person_index):
        raise ToolError("person_index는 0 또는 0,2처럼 숫자와 쉼표만 씁니다.")
    unknown = set(tuning or {}) - {"steps", "cfg", "fast_strength", "dpo_strength", "shift", "sampler", "scheduler", "negative",
                                   "upscale_overlap", "upscale_color", "focus_margin", "focus_zoom", "clean", "relight", "face_view"}
    if unknown:
        raise ToolError(f"tuning에 쓸 수 없는 이름입니다: {', '.join(sorted(unknown))}")
    if not prompt.strip():
        raise ToolError("prompt가 비었습니다. 완성될 영상을 영어로 설명하세요.")

    health = await worker("health")
    if health["missing"]:
        raise ToolError("서버에 아직 없는 파일이 있어 제출하지 않았습니다: " + ", ".join(health["missing"]))
    gpu = health["gpu"]
    ours = health["active"] > 0   # 이 도구가 먼저 돌린 작업이면 대기열에 이어 넣으면 된다
    if if_busy == "ask" and gpu["processes"] and not ours:
        raise ToolError(f"다른 사람이 GPU를 쓰고 있어 제출하지 않았습니다(프로세스 {len(gpu['processes'])}개, "
                        f"빈 메모리 {gpu['free_mib']}MiB, 필요 {health['need_free_mib']}MiB). "
                        "사용자에게 빌 때까지 기다릴지(wait) 함께 쓸지(share) 물어보세요.")

    crop = focus == "auto"
    # 입력을 이 PC에서 먼저 다듬는다. 잘못된 파일이면 서버에 아무것도 남지 않는다.
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    draft = Path(tempfile.mkdtemp(prefix="draft_", dir=OUTPUTS))
    names = ["driving.mp4", *pictures]
    try:
        width, height, frames, fps, shots = await asyncio.to_thread(
            prepare_video, video, draft / names[0], start_s, duration_s, None if crop else AREAS[size], max_fps)
        for name, image in pictures.items():
            await asyncio.to_thread(prepare_image, image, draft / name, None if crop else (width, height),
                                    reference_scale if mode == "replace" else 1.0)
        if not crop or mode == "animate":
            shots = [(0, frames)]
        job_id = (await worker("new"))["job_id"]
        folder = draft.rename(OUTPUTS / job_id)
    except (av.FFmpegError, OSError) as e:
        shutil.rmtree(draft, ignore_errors=True)
        raise ToolError(f"입력 파일을 읽지 못했습니다: {e}")
    except ToolError:
        shutil.rmtree(draft, ignore_errors=True)
        raise
    made = (width, height)
    if crop:   # replace는 인물 자리를 찾은 뒤 서버가 다시 정하고, animate는 새 인물 그림의 비율을 따른다
        with Pic.open(folder / "reference.png") as picture:
            made = fit_size(*(made if mode == "replace" else picture.size), AREAS[size])
    if crop and mode == "animate":
        width, height = made
    request = {"mode": mode, "prompt": prompt, "width": made[0], "height": made[1], "frames": frames, "fps": fps,
               "quality": quality, **QUALITY[quality], "seed": secrets.randbelow(2**48) if seed < 0 else seed,
               "subject_in_video": subject_in_video, "subject_in_image": subject_in_image, "person_index": person_index,
               "when_busy": "share" if if_busy == "share" else "wait",
               "evaluate": evaluate, "upscale": upscale, "focus": crop, "area": AREAS[size], "reference_scale": reference_scale,
               "focus_below": focus_below, "shots": shots,
               "people": [{"who": p["who"].strip(), "look": p["look"].strip(), "views": len(p["views"])} for p in people],
               **(tuning or {}),
               "input_bytes": {name: (folder / name).stat().st_size for name in names}}
    (folder / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=1), encoding="utf-8")
    (folder / "pending").touch()
    try:
        # 상대 경로로 보낸다. 절대 경로의 "C:"를 서버 이름으로 읽는 scp가 있다.
        await run("scp", "-q", *SSH, *names, f"{HOST}:{REMOTE}/jobs/{job_id}/in/", cwd=folder, timeout=600)
        status = await worker("enqueue", job_id, request)
    except ToolError:
        for command in ("discard", "cancel"):   # 올린 파일을 서버에 두지 않는다
            with contextlib.suppress(ToolError):
                await worker(command, job_id)
        raise
    return {"job_id": job_id, "state": status["state"], "message": status["message"], "size": f"{width}x{height}",
            "frames": frames, "fps": round(fps, 3), "shots": len(shots), "seed": request["seed"], "local_folder": str(folder)}


@mcp.tool()
async def video_status(job_id: str) -> dict:
    """작업 하나의 상태를 확인한다. media_on_server는 GPU 서버에 영상·그림이 남아 있는지를 뜻한다.

    state: queued, waiting_gpu, starting, running, done(곧 자동으로 받음), merging(받아서 원본의 배경·소리와 합치는 중), merge_failed(합치기 실패),
    fetched(받고 서버에서 지움, 결과를 볼 수 있음),
    failed, cancelled, expired(1시간 동안 받지 않아 지움), missing.
    """
    status = await worker("status", job_id)
    folder = OUTPUTS / job_id
    if status["state"] == "missing" and (folder / "result.json").exists():
        status = {**json.loads((folder / "result.json").read_text(encoding="utf-8")), "state": "fetched", "media_on_server": False,
                  "message": "PC로 받았고 서버의 영상은 지웠습니다."}
    if status["state"] == "fetched" and (folder / "result.json").exists() and not (folder / "result.mp4").exists():
        problem = folder / "merge_error.txt"
        if problem.exists():
            status |= {"state": "merge_failed", "message": "받은 영상을 원본과 합치지 못했습니다(fetch_video를 부르면 다시 합칩니다): "
                                                           + problem.read_text(encoding="utf-8")}
        else:
            status |= {"state": "merging", "message": "서버에서 지웠고, 받은 영상을 원본과 합치는 중입니다."}
    return status


@mcp.tool()
async def list_videos() -> dict:
    """최근 작업 20개의 상태를 새것부터 보여 준다."""
    return await worker("list")


@mcp.tool()
async def cancel_video(job_id: str) -> dict:
    """대기 중이거나 도는 작업을 취소한다. 이 도구로 제출한 작업만 멈춘다."""
    return await worker("cancel", job_id)


@mcp.tool(structured_output=False)
async def fetch_video(job_id: str) -> list:
    """끝난 영상의 경로와, 원본(위)과 결과(아래)를 견준 그림을 보여 준다. 아직 받지 않았으면 받고 서버에서 지운다."""
    if not ID_RE.fullmatch(job_id):
        raise ToolError(f"작업 번호 형식이 아닙니다: {job_id}")
    folder = OUTPUTS / job_id
    result = folder / "result.mp4"
    async with receiving:
        if not result.exists():
            status = await worker("status", job_id)
            if status["state"] != "done" and not (folder / "result.json").exists():
                raise ToolError(f"받을 수 없습니다. 상태: {status['state']} — {status['message']}")
            await collect(job_id, status)
    files = [f for f in (folder / "driving.mp4", result) if f.exists()]
    sheet = folder / "compare.jpg"
    frames = await asyncio.to_thread(compare_sheet, files, sheet)
    generate_s = json.loads((folder / "result.json").read_text(encoding="utf-8"))["generate_s"]
    info = {"job_id": job_id, "video": str(result), "compare": str(sheet), "frames": frames, "generate_s": generate_s}
    return [json.dumps(info, ensure_ascii=False), Image(path=sheet)]


if __name__ == "__main__":
    mcp.run("stdio")
