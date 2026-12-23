"""GPU 서버 쪽 작업 실행기 (표준 라이브러리만 사용).

PC의 mcp_server.py가 ssh로 이 파일을 부른다. 결과는 항상 JSON 한 줄이다.
  python3 worker.py health | new | enqueue <id> | status <id> | list | cancel <id> | discard <id> | guard

작업 하나 = jobs/<id>/ 폴더 하나. jobs는 디스크가 아니라 메모리(/dev/shm)에 있는 폴더를 가리킨다
  in/driving.mp4, in/reference.png  PC가 올린 입력
  request.json                      설정
  status.json                       상태(실행기만 쓴다)
  cancel                            취소 표시 파일
  comfy.log, result.mp4             실행 기록과 결과

영상·그림은 서버에 남기지 않는다
  - 디스크에는 한 번도 쓰지 않는다. 서버가 꺼지면 메모리와 함께 사라진다.
  - 작업이 끝나거나 실패·취소되면 status.json과 comfy.log(글자 기록)만 두고 모두 지운다.
  - 결과 영상은 PC가 받아 확인한 뒤 discard로 지운다. 받지 않으면 keep_result_h 뒤에 지운다.
  - 지울 것이 남아 있는 동안에는 실행기가 꺼지지 않고 기다린다. 실행기가 갑자기 죽으면 지켜보던 프로세스(guard)가 바로 지운다.

공용 서버 원칙
  - 다른 사람의 GPU 작업이 있으면 끝날 때까지 기다린다(when_busy=share일 때만 같이 쓴다).
  - 도는 중에 다른 사람이 GPU를 쓰기 시작하면 멈추고 다시 줄을 선다.
  - ComfyUI는 작업할 때만 127.0.0.1에 띄우고, 끝나면 내려서 GPU를 비운다.
  - 이 실행기가 띄운 프로세스만 종료한다.
"""
import ctypes
import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JOBS = Path("/dev/shm") / f"mechanical_video-{os.getuid()}-{hashlib.sha256(str(ROOT).encode()).hexdigest()[:8]}"   # jobs가 가리키는 곳
LOCK = ROOT / "runner.lock"
ID_RE = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")
ACTIVE = ("waiting_gpu", "starting", "running")
KEEP = ("status.json", "comfy.log", "cancel")   # 끝난 작업에 남기는 파일. 나머지는 모두 지운다

CONFIG = {
    "comfy_cmd": [str(ROOT / "venv130/bin/python"), str(ROOT / "comfyui/main.py")],
    "focus_cmd": [str(ROOT / "venv130/bin/python"), str(ROOT / "focus.py")],
    "models_dir": str(ROOT / "comfyui/models"),
    "gpu_check": True,
    "need_free_mib": 24000,   # SCAIL-2 int8, 576x1024·81프레임에서 약 22.2GB라는 공개 측정값 + 여유
    "gpu_poll_s": 30,
    "gpu_quiet_s": 180,       # 이만큼 계속 비어 있어야 시작한다(다른 사람의 연속 실험 사이에 끼어들지 않게)
    "gpu_wait_h": 1,          # 기다리는 동안에도 입력이 메모리에 있으므로 오래 두지 않는다
    "keep_queue_h": 2,        # 제출한 뒤 이만큼 지나도 차례를 기다리고 있으면 지운다
    "job_timeout_h": 3,
    "keep_result_h": 1,       # PC가 받아 가지 않은 결과를 지우기까지의 시간
    "keep_upload_h": 0.5,     # 올리다 끊긴 입력을 지우기까지의 시간
    "models": {
        "unet": "wan2.1_14B_SCAIL_2_int8_convrot.safetensors",
        "dpo_lora": "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors",
        "fast_lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
        "text": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "clip_vision": "clip_vision_h.safetensors",
        "vae": "Wan2_1_VAE_bf16.safetensors",
        "sam": "sam3.1_multiplex_fp16.safetensors",
        "upscaler": "seedvr2_3b_int8_convrot.safetensors",
        "upscaler_vae": "seedvr2_ema_vae_fp16.safetensors",
    },
}
if (ROOT / "config.json").exists():
    CONFIG.update(json.loads((ROOT / "config.json").read_text(encoding="utf-8")))

MODEL_FOLDERS = {"unet": "diffusion_models", "dpo_lora": "loras", "fast_lora": "loras", "text": "text_encoders",
                 "clip_vision": "clip_vision", "vae": "vae", "sam": "checkpoints", "upscaler": "diffusion_models", "upscaler_vae": "vae"}

SEGMENT = 81   # 한 구간의 프레임 수(공식 작업 흐름 기본값)
OVERLAP = 5    # 구간이 겹치는 프레임 수
MATCH = 0.7    # 새 인물이 원본 인물의 자리와 이보다 덜 겹치면(몸의 일부만 나올 장면에 없는 부분까지 그렸을 때 등) 다른 난수로 다시 만든다
RETRY = 2      # 장면마다 다시 만드는 횟수의 한도
PEOPLE = 6     # person_index로 고를 때 구별하는 사람 수(SCAIL2ColoredMask의 색 수)


class JobError(Exception):
    """사용자에게 그대로 보여 줄 실패 이유."""


class Cancelled(Exception):
    pass


class GiveWay(Exception):
    """다른 사람이 GPU를 쓰기 시작해 비켜 준다."""


# ---------------------------------------------------------------- 파일·상태

def open_jobs():
    """메모리에 작업 폴더를 만들고 jobs가 그곳을 가리키게 한다. 서버를 다시 켜면 비어 있으므로 부를 때마다 확인한다."""
    JOBS.mkdir(mode=0o700, exist_ok=True)
    link = ROOT / "jobs"
    if link.is_dir() and not link.is_symlink():   # 예전 방식의 폴더. 글자 기록만 남기고 비켜 둔다
        for path in link.iterdir():
            purge(path)
        os.replace(link, ROOT / f"jobs_{time.strftime('%Y%m%d-%H%M%S')}")
    if not link.is_symlink():
        try:
            link.symlink_to(JOBS)
        except FileExistsError:                   # 동시에 부른 다른 쪽이 먼저 만들었다
            pass


def write_json(path, data):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def job_dir(job_id):
    if not ID_RE.fullmatch(job_id):
        raise JobError(f"작업 번호 형식이 아닙니다: {job_id}")
    path = JOBS / job_id
    if not path.is_dir():
        raise JobError(f"그 번호의 작업이 없습니다: {job_id}")
    return path


def read_status(path):
    file = path / "status.json"
    if not file.exists():
        return {"state": "uploading", "message": "입력 파일을 올리는 중이거나 제출되지 않았습니다."}
    return json.loads(file.read_text(encoding="utf-8"))


def set_status(path, state, message, **extra):
    old = read_status(path) if (path / "status.json").exists() else {"created": time.time()}
    now = time.time()
    if state != old.get("state"):
        extra.setdefault(f"{state}_at", now)
    write_json(path / "status.json", {**old, "state": state, "message": message, "updated": now, **extra})


# ---------------------------------------------------------------- 영상·그림 지우기

def has_media(path):
    return any(item.name not in KEEP for item in path.iterdir())


def purge(path, keep=()):
    for item in path.iterdir():
        if item.name in KEEP or item.name in keep:
            continue
        shutil.rmtree(item) if item.is_dir() else item.unlink()


def sweep(current=None):
    """남아 있으면 안 되는 파일을 지운다. 실행기 잠금을 쥔 쪽만 부른다. current는 지금 도는 작업."""
    now = time.time()
    for path in sorted(JOBS.iterdir()):
        if path == current:
            continue
        status = read_status(path)
        state = status["state"]
        if state in ACTIVE:
            purge(path)
            set_status(path, "failed", "실행기가 도중에 멈춰 작업이 끊겼습니다. 다시 제출하세요.")
        elif state == "uploading":
            if now - path.stat().st_mtime > CONFIG["keep_upload_h"] * 3600:
                shutil.rmtree(path)
        elif state == "done":
            if now - status["done_at"] > CONFIG["keep_result_h"] * 3600:
                purge(path)
                set_status(path, "expired", f"{CONFIG['keep_result_h']}시간 동안 받아 가지 않아 서버에서 지웠습니다.")
        elif state == "queued":
            if now - status["created"] > CONFIG["keep_queue_h"] * 3600:
                purge(path)
                set_status(path, "failed", f"{CONFIG['keep_queue_h']}시간 동안 차례가 오지 않아 서버에서 지웠습니다. 다시 제출하세요.")
        else:
            purge(path)


# ---------------------------------------------------------------- 실행기 잠금

def try_lock(wait_s=0.0):
    """잠금을 얻으면 파일 객체, 다른 실행기가 살아 있으면 None."""
    handle = open(LOCK, "a+")
    end = time.time() + wait_s
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except BlockingIOError:
            if time.time() >= end:
                handle.close()
                return None
            time.sleep(0.2)


def runner_alive():
    handle = try_lock()
    if handle is None:
        return True
    handle.close()
    return False


def start_runner():
    with open(ROOT / "runner.log", "ab") as log:
        subprocess.Popen([sys.executable, str(ROOT / "worker.py"), "guard"], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=log, start_new_session=True, cwd=ROOT)


def guard():
    """실행기를 돌리고, 갑자기 죽으면 남은 영상·그림을 바로 지운다."""
    for _ in range(3):
        if subprocess.run([sys.executable, str(ROOT / "worker.py"), "run"]).returncode == 0:
            return           # 다시 띄운 실행기는 끊긴 작업의 파일부터 지우고 남은 대기 작업을 잇는다
    lock = try_lock(wait_s=5)
    if lock is not None:
        sweep()
        for path in JOBS.iterdir():
            if read_status(path)["state"] == "queued":
                purge(path)
                set_status(path, "failed", "실행기가 거듭 멈춰 작업을 지웠습니다. runner.log를 확인하세요.")
        lock.close()


# ---------------------------------------------------------------- GPU

def gpu_state():
    ask = ["nvidia-smi", "--format=csv,noheader,nounits"]
    row = subprocess.run(ask + ["--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu"],
                         capture_output=True, text=True, timeout=20, check=True).stdout.strip().splitlines()[0]
    name, total, used, free, util = [x.strip() for x in row.split(",")]
    apps = subprocess.run(ask + ["--query-compute-apps=pid,used_memory"],
                          capture_output=True, text=True, timeout=20, check=True).stdout.strip().splitlines()
    others = [{"pid": int(a.split(",")[0]), "used_mib": a.split(",")[1].strip()} for a in apps if a.strip()]
    return {"name": name, "total_mib": int(total), "used_mib": int(used), "free_mib": int(free),
            "util_percent": util, "processes": others}


quiet_from = None   # GPU를 다른 사람이 쓰지 않은 것을 확인하기 시작한 시각(이 실행기가 도는 동안 유지)


def wait_for_gpu(path, request):
    global quiet_from
    if not CONFIG["gpu_check"]:
        return
    end = time.time() + CONFIG["gpu_wait_h"] * 3600
    while True:
        check_cancel(path)
        sweep(current=path)
        gpu, now = gpu_state(), time.time()
        enough = gpu["free_mib"] >= CONFIG["need_free_mib"]
        # 이 실행기는 작업을 하나씩만 돌리므로 지금 보이는 프로세스는 모두 다른 작업이다.
        quiet_from = None if gpu["processes"] or not enough else (quiet_from or now)
        if quiet_from and now - quiet_from >= CONFIG["gpu_quiet_s"] or enough and request["when_busy"] == "share":
            return
        if now > end:
            raise JobError(f"{CONFIG['gpu_wait_h']}시간 동안 GPU가 비지 않아 그만뒀습니다.")
        if quiet_from:
            message = f"GPU가 비었습니다. 다른 사람의 연속 실험 사이일 수 있어 {CONFIG['gpu_quiet_s']}초 동안 지켜봅니다."
        else:
            message = (f"GPU를 기다리는 중: 다른 작업 {len(gpu['processes'])}개, "
                       f"빈 메모리 {gpu['free_mib']}MiB(필요 {CONFIG['need_free_mib']}MiB)")
        set_status(path, "waiting_gpu", message)
        time.sleep(CONFIG["gpu_poll_s"])


# ---------------------------------------------------------------- ComfyUI 작업 그래프

TUNING = {"focus": False, "reference_scale": 1.0, "focus_margin": 0.15, "focus_zoom": 4, "focus_below": 0, "clean": True, "relight": True, "face_view": True,
          "dpo_strength": 1.0, "fast_strength": 0.8, "shift": 8.0, "sampler": "euler", "scheduler": "simple", "negative": "",
          "upscale": 1, "upscale_overlap": 1, "upscale_color": "lab"}


def segments(frames):
    """(시작 프레임, 길이) 목록. frames와 모든 길이는 4n+1이고, 뒤 구간은 앞 구간과 OVERLAP만큼 겹친다."""
    out, start = [(0, min(frames, SEGMENT))], SEGMENT - OVERLAP
    while frames - start > OVERLAP:
        out.append((start, min(frames - start, SEGMENT)))
        start += SEGMENT - OVERLAP
    return out


def reference_name(j):
    """j번째 새 인물 그림의 파일 이름."""
    return f"reference{j}.png" if j else "reference.png"


def view_name(j, v):
    """j번째 새 인물의 v번째 추가 그림."""
    return f"view{j}_{v}.png"


def build_find_graph(r):
    """장면마다 원본에서 인물이 있는 자리와 머리를, 새 인물 그림에서 인물과 머리를 먼저 찾는다(focus.py가 읽는다)."""
    g = {}
    choose = r["person_index"] or any(p["who"] for p in r["people"])

    def node(key, kind, **inputs):
        g[key] = {"class_type": kind, "inputs": inputs}

    def save(name, image, fps):
        node(f"mv_{name}", "CreateVideo", images=image, fps=fps)
        node(f"ms_{name}", "SaveVideo", video=[f"mv_{name}", 0], filename_prefix=f"mask_{name}", format="auto", **{"format.codec": "auto"})

    def track(name, image, text, fps, most, colored=False):
        node(name, "SAM3_VideoTrack", images=image, conditioning=[text, 0], model=["sam", 0],
             detection_threshold=0.5, max_objects=most, detect_interval=1)
        if colored:   # 사람마다 다른 색으로 칠한다. 번호는 먼저 나온 순서, 같이 나왔으면 왼쪽부터이고 focus.py가 색으로 번호를 읽는다
            node(f"{name}_image", "SCAIL2ColoredMask", driving_track_data=[name, 0], object_indices="", sort_by="left_to_right", replacement_mode=True)
        else:
            node(f"{name}_mask", "SAM3_TrackToMask", track_data=[name, 0], object_indices="")
            node(f"{name}_image", "MaskToImage", mask=[f"{name}_mask", 0])
        save(name, [f"{name}_image", 0], fps)

    node("sam", "CheckpointLoaderSimple", ckpt_name=CONFIG["models"]["sam"])
    node("video", "LoadVideo", file="driving.mp4")
    node("frames", "GetVideoComponents", video=["video", 0])
    texts = {"text_find": r["subject_in_video"], "text_head": "head", "text_ref": r["subject_in_image"]}
    texts |= {f"text_who{j}": p["who"] for j, p in enumerate(r["people"]) if p["who"]}
    for key, text in texts.items():
        node(key, "CLIPTextEncode", clip=["sam", 1], text=text)
    for j in range(len(r["people"])):
        node(f"image{j}", "LoadImage", image=reference_name(j))
        track(f"ref{j}", [f"image{j}", 0], "text_ref", 1.0, 4)
        track(f"refhead{j}", [f"image{j}", 0], "text_head", 1.0, 1)
        for v in range(r["people"][j]["views"]):
            node(f"other{j}_{v}", "LoadImage", image=view_name(j, v))
            track(f"view{j}_{v}", [f"other{j}_{v}", 0], "text_ref", 1.0, PEOPLE, colored=True)
            track(f"viewhead{j}_{v}", [f"other{j}_{v}", 0], "text_head", 1.0, PEOPLE)
    for k, (start, count) in enumerate(r["shots"]):
        node(f"s{k}", "ImageFromBatch", image=["frames", 0], batch_index=start, length=count)
        track(f"s{k}_find", [f"s{k}", 0], "text_find", ["frames", 2], PEOPLE if choose else 4, colored=True)
        track(f"s{k}_head", [f"s{k}", 0], "text_head", ["frames", 2], PEOPLE)
        for j, p in enumerate(r["people"]):
            if p["who"]:
                track(f"s{k}_who{j}", [f"s{k}", 0], f"text_who{j}", ["frames", 2], 1)
    return g


def build_graph(r):
    """공식 템플릿 video_wan21_scail2_character_replacement_int8(Base + Extend)을 API 형식으로 옮긴 것.

    인물 확대(focus)를 쓰면 장면 하나(r["shot"])의 그래프이고, 파일 이름 앞에 s<장면>_이 붙는다.
    """
    m = CONFIG["models"]
    r = {**TUNING, **r}
    fast = r["quality"] == "fast"
    merged = r["focus"] and r["mode"] == "replace"   # PC가 원본 위에 합친다
    # relight는 새 인물을 회색 바탕에 세우고 움직임 옮기기 방식으로 장면까지 그리게 한다. 인물이 장면의 빛을 받고, 배경은 합칠 때 원본으로 돌아간다
    relight = merged and r["relight"]
    replace = r["mode"] == "replace" and not relight
    # 여러 사람 가운데 고른 사람: focus.py가 영상 전체에서 한 번 정한 마스크를 쓴다. 구간마다 다시 찾으면 번호가 바뀔 수 있다
    picked = r["focus"] and bool(r["person_index"] or any(p["who"] for p in r["people"]))
    given = f"s{r['shot']}_" if r["focus"] else ""      # focus.py가 만든 입력
    made = given if merged else ""                      # 결과. 합칠 것은 장면마다 따로, 아니면 영상 하나다
    g = {}

    def node(key, kind, **inputs):
        g[key] = {"class_type": kind, "inputs": inputs}

    node("unet", "UNETLoader", unet_name=m["unet"], weight_dtype="default")
    node("dpo", "LoraLoaderModelOnly", model=["unet", 0], lora_name=m["dpo_lora"], strength_model=r["dpo_strength"])
    model = ["dpo", 0]
    if fast:
        node("distill", "LoraLoaderModelOnly", model=model, lora_name=m["fast_lora"], strength_model=r["fast_strength"])
        model = ["distill", 0]
    node("shift", "ModelSamplingSD3", model=model, shift=r["shift"])
    node("sampler", "KSamplerSelect", sampler_name=r["sampler"])
    # 공식 작업 흐름은 여기에 shift를 거치지 않은 모델을 이어 shift 값이 쓰이지 않는다(늘 모델 기본값 8). 값이 먹히게 잇는다.
    node("sigmas", "BasicScheduler", model=["shift", 0], scheduler=r["scheduler"], steps=r["steps"], denoise=1.0)

    node("clip", "CLIPLoader", clip_name=m["text"], type="wan", device="default")
    node("positive", "CLIPTextEncode", clip=["clip", 0], text=r["prompt"])
    node("negative", "CLIPTextEncode", clip=["clip", 0], text=r["negative"])
    node("vae", "VAELoader", vae_name=m["vae"])

    node("image", "LoadImage", image=f"{given}plain.png" if relight else f"{given}canvas.png" if r["focus"] else "reference.png")
    node("video", "LoadVideo", file=f"{given}crop.mp4" if r["focus"] else "driving.mp4")
    node("frames", "GetVideoComponents", video=["video", 0])
    node("clip_vision", "CLIPVisionLoader", clip_name=m["clip_vision"])
    node("image_vision", "CLIPVisionEncode", clip_vision=["clip_vision", 0], image=["image", 0], crop="none")

    node("sam", "CheckpointLoaderSimple", ckpt_name=m["sam"])
    node("sam_video_text", "CLIPTextEncode", clip=["sam", 1], text=r["subject_in_video"])
    node("sam_image_text", "CLIPTextEncode", clip=["sam", 1], text=r["subject_in_image"])
    track = {"model": ["sam", 0], "detection_threshold": 0.5, "max_objects": 4, "detect_interval": 1}
    node("image_track", "SAM3_VideoTrack", images=["image", 0], conditioning=["sam_image_text", 0], **track)
    ref_masks = ["image_track", 0]
    if r["focus"]:   # 인물 찾기 단계에서 얻은 마스크를 그대로 쓴다. 배경을 지운 그림에서는 SAM이 다시 찾지 못할 수 있다
        node("canvas_mask", "LoadImageMask", image=f"{given}canvas_mask.png", channel="red")
        ref_masks = ["canvas_mask", 0]
    if picked:
        node("pose_mask_video", "LoadVideo", file=f"{given}crop_mask.mp4")
        node("pose_mask", "GetVideoComponents", video=["pose_mask_video", 0])
        node("ref_colors", "LoadImage", image=f"{given}colors.png")
    # 추가 참조(다른 각도, 얼굴 확대). 첫 그림이 기본 참조이고 나머지는 그림마다 그 인물의 색 마스크를 짝지어 준다
    views = range(r.get("views", 0) if r["focus"] else 0)
    images_in = ["image", 0]
    for v in views:
        node(f"view{v}", "LoadImage", image=f"{given}view{v}.png")
        node(f"view{v}_mask", "LoadImage", image=f"{given}view{v}_mask.png")
    if views:
        node("refs", "BatchImagesNode", **{"images.image0": images_in, **{f"images.image{v + 1}": [f"view{v}", 0] for v in views}})
        images_in = ["refs", 0]

    outputs = []
    for i, (start, length) in enumerate(segments(r["frames"])):
        node(f"clip{i}", "ImageFromBatch", image=["frames", 0], batch_index=start, length=length)
        if picked:
            node(f"mask{i}", "ImageFromBatch", image=["pose_mask", 0], batch_index=start, length=length)
        else:
            node(f"track{i}", "SAM3_VideoTrack", images=[f"clip{i}", 0], conditioning=["sam_video_text", 0], **track)
            node(f"mask{i}", "SCAIL2ColoredMask", driving_track_data=[f"track{i}", 0], ref_track_data=ref_masks,
                 object_indices=r["person_index"], sort_by="left_to_right", replacement_mode=replace)
        colors = ["ref_colors", 0] if picked else [f"mask{i}", 1]
        if views:
            node(f"colors{i}", "BatchImagesNode", **{"images.image0": colors, **{f"images.image{v + 1}": [f"view{v}_mask", 0] for v in views}})
            colors = [f"colors{i}", 0]
        node(f"cond{i}", "WanSCAILToVideo", positive=["positive", 0], negative=["negative", 0], vae=["vae", 0],
             width=r["width"], height=r["height"], length=length, batch_size=1,
             pose_video=[f"clip{i}", 0], pose_video_mask=[f"mask{i}", 0], replacement_mode=replace,
             pose_strength=1.0, pose_start=0.0, pose_end=1.0,
             reference_image=images_in, reference_image_mask=colors,
             clip_vision_output=["image_vision", 0], video_frame_offset=0, previous_frame_count=OVERLAP)
        if outputs:
            g[f"cond{i}"]["inputs"]["previous_frames"] = outputs[-1]
        node(f"sample{i}", "SamplerCustom", model=["shift", 0], add_noise=True, noise_seed=r["seed"], cfg=r["cfg"],
             positive=[f"cond{i}", 0], negative=[f"cond{i}", 1], sampler=["sampler", 0], sigmas=["sigmas", 0],
             latent_image=[f"cond{i}", 2])
        node(f"decode{i}", "VAEDecode", samples=[f"sample{i}", 1], vae=["vae", 0])
        if not outputs:
            outputs.append([f"decode{i}", 0])
            continue
        # 겹친 앞부분을 잘라내고, 앞 구간 마지막 프레임에 색을 맞춘다.
        node(f"tail{i}", "ImageFromBatch", image=[f"decode{i}", 0], batch_index=OVERLAP, length=4096)
        node(f"last{i}", "ImageFromBatch", image=outputs[-1], batch_index=-1, length=1)
        node(f"color{i}", "ColorTransfer", image_target=[f"tail{i}", 0], image_ref=[f"last{i}", 0],
             method="reinhard_lab", source_stats="per_frame", strength=1.0)
        outputs.append([f"color{i}", 0])

    images = outputs[0]
    if len(outputs) > 1:
        node("join", "BatchImagesNode", **{f"images.image{i}": o for i, o in enumerate(outputs)})
        images = ["join", 0]
    base = images
    if r["upscale"] > 1:
        # 공식 템플릿 utility_seedvr2_3b_int8_upscale_video와 같은 연결. 긴 영상은 겹치는 토막으로 나눈다.
        node("up_size", "ResizeImageMaskNode", input=base, resize_type="scale by multiplier", scale_method="lanczos",
             **{"resize_type.multiplier": r["upscale"]})
        node("up_pre", "SeedVR2Preprocess", resized_images=["up_size", 0])
        node("up_vae", "VAELoader", vae_name=m["upscaler_vae"])
        node("up_encode", "VAEEncode", pixels=["up_pre", 0], vae=["up_vae", 0])
        node("up_chunk", "SeedVR2TemporalChunk", latent=["up_encode", 0], temporal_overlap=r["upscale_overlap"], chunking_mode="auto")
        node("up_model", "UNETLoader", unet_name=m["upscaler"], weight_dtype="default")
        node("up_cond", "SeedVR2Conditioning", model=["up_model", 0], vae_conditioning=["up_chunk", 0])
        node("up_sample", "KSampler", model=["up_model", 0], seed=r["seed"], steps=1, cfg=1.0, sampler_name="euler",
             scheduler="simple", positive=["up_cond", 0], negative=["up_cond", 1], latent_image=["up_chunk", 0], denoise=1.0)
        node("up_merge", "SeedVR2TemporalMerge", latents=["up_sample", 0], temporal_overlap=["up_chunk", 1])
        node("up_decode", "VAEDecode", samples=["up_merge", 0], vae=["up_vae", 0])
        node("up_post", "SeedVR2PostProcessing", images=["up_decode", 0], original_resized_images=["up_size", 0],
             color_correction_method=r["upscale_color"])
        images = ["up_post", 0]
    node("make", "CreateVideo", images=images, fps=["frames", 2])   # 소리는 PC에서 원본 것을 그대로 붙인다
    node("save", "SaveVideo", video=["make", 0], filename_prefix=f"{made}result", format="auto", **{"format.codec": "auto"})
    if merged or r.get("evaluate"):
        # 합성과 평가용: 원본·결과·참조 그림에서 인물이 있는 자리를 흑백 영상으로 남긴다.
        if not picked:   # 고른 사람의 mask_in은 focus.py가 만들었다
            node("track_in", "SAM3_VideoTrack", images=["frames", 0], conditioning=["sam_video_text", 0], **track)
        node("track_out", "SAM3_VideoTrack", images=base, conditioning=["sam_video_text", 0], **{**track, "max_objects": PEOPLE if picked else 4})
        for name in ("all",) if picked and merged else ("out",) if picked else ("in", "out") if r["focus"] else ("in", "out", "ref"):
            if name == "all":   # 사람마다 다른 색. 이 가운데 새 인물은 PC가 합칠 때 고른다
                node("mi_all", "SCAIL2ColoredMask", driving_track_data=["track_out", 0], object_indices="", sort_by="left_to_right", replacement_mode=False)
            else:
                node(f"m_{name}", "SAM3_TrackToMask", track_data=["image_track" if name == "ref" else f"track_{name}", 0], object_indices="")
                node(f"mi_{name}", "MaskToImage", mask=[f"m_{name}", 0])
            node(f"mv_{name}", "CreateVideo", images=[f"mi_{name}", 0], fps=["frames", 2])
            node(f"ms_{name}", "SaveVideo", video=[f"mv_{name}", 0], filename_prefix=f"{made}mask_{name}", format="auto",
                 **{"format.codec": "auto"})
    return g


# ---------------------------------------------------------------- 작업 실행

def check_cancel(path):
    if (path / "cancel").exists():
        raise Cancelled


def http(port, route, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}{route}", data=data,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read()
    return json.loads(raw) if raw else {}


def die_with_parent():
    """실행기가 갑자기 죽어도 ComfyUI가 GPU를 붙잡고 남지 않게 한다(PR_SET_PDEATHSIG)."""
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)


def log_tail(path, size=1500):
    file = path / "comfy.log"
    return file.read_bytes()[-size:].decode("utf-8", "replace") if file.exists() else ""


def sampling_progress(path, steps):
    """comfy.log의 표본 추출 막대(예: 3/6 [)에서 끝난 단계 수를 센다."""
    text = (path / "comfy.log").read_bytes().decode("utf-8", "replace")
    done, current = 0, 0
    for x in re.findall(rf"(\d+)/{steps} \[", text):
        x = int(x)
        if x < current:
            done, current = done + steps, 0
        current = x
    return done + current


def run_job(path):
    request = json.loads((path / "request.json").read_text(encoding="utf-8"))
    wait_for_gpu(path, request)

    set_status(path, "starting", "ComfyUI를 띄우는 중")
    for name in ("out", "tmp", "user"):
        (path / name).mkdir(exist_ok=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    command = CONFIG["comfy_cmd"] + [
        "--listen", "127.0.0.1", "--port", str(port), "--offline", "--disable-auto-launch",
        "--disable-all-custom-nodes", "--disable-metadata",
        "--input-directory", str(path / "in"), "--output-directory", str(path / "out"),
        "--temp-directory", str(path / "tmp"), "--user-directory", str(path / "user")]
    with open(path / "comfy.log", "wb") as log:
        comfy = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, preexec_fn=die_with_parent)
    try:
        end = time.time() + 300
        while True:
            check_cancel(path)
            if comfy.poll() is not None:
                raise JobError(f"ComfyUI가 시작하다 꺼졌습니다(종료 코드 {comfy.returncode}).\n{log_tail(path)}")
            try:
                http(port, "/system_stats")
                break
            except (urllib.error.URLError, OSError):
                if time.time() > end:
                    raise JobError(f"ComfyUI가 5분 안에 준비되지 않았습니다.\n{log_tail(path)}")
                time.sleep(1)

        started, looked = time.time(), 0

        def generate(graph, message, steps=0, before=0, own=0, total=0):
            """그래프 하나를 돌리고 끝날 때까지 지켜본다. 전체 total단계 가운데 앞에서 before단계를 마쳤고 이 그래프는 own단계다."""
            nonlocal looked
            global quiet_from
            try:
                prompt_id = http(port, "/prompt", {"prompt": graph})["prompt_id"]
            except urllib.error.HTTPError as e:
                raise JobError(f"ComfyUI가 작업을 거절했습니다: {e.read().decode('utf-8', 'replace')[:1500]}")
            while True:
                check_cancel(path)
                sweep(current=path)
                if CONFIG["gpu_check"] and time.time() - looked > 10:
                    looked = time.time()
                    if any(p["pid"] != comfy.pid for p in gpu_state()["processes"]):
                        quiet_from = None
                        if request["when_busy"] != "share":
                            raise GiveWay
                if comfy.poll() is not None:
                    raise JobError(f"생성 중 ComfyUI가 꺼졌습니다(종료 코드 {comfy.returncode}).\n{log_tail(path)}")
                if time.time() - started > CONFIG["job_timeout_h"] * 3600:
                    raise JobError(f"{CONFIG['job_timeout_h']}시간을 넘겨 멈췄습니다.")
                try:
                    history = http(port, f"/history/{prompt_id}").get(prompt_id)
                except (urllib.error.URLError, OSError):   # 무거운 계산 중에는 응답이 늦을 수 있다
                    history = None
                if history:
                    break
                done = min(max(sampling_progress(path, steps), before), before + own) if steps else 0
                set_status(path, "running", message.format(done=done), done_steps=done, total_steps=total)
                time.sleep(2)
            result = history.get("status", {})
            if result.get("status_str") != "success":
                detail = [m[1] for m in result.get("messages", []) if m[0] == "execution_error"]
                if detail:
                    raise JobError(f"{detail[0].get('node_type')} 단계에서 실패: {detail[0].get('exception_message')}")
                raise JobError(f"생성에 실패했습니다.\n{log_tail(path)}")

        files = {}

        def gather():
            """out 폴더에 새로 생긴 영상을 작업 폴더로 옮긴다. result_00001_.mp4 → result.mp4"""
            for video in sorted((path / "out").rglob("*.mp4")):
                name = re.sub(r"_\d+_\.mp4$", ".mp4", video.name)
                if name == "mask_ref0.mp4" and request.get("evaluate"):
                    name = "mask_ref.mp4"
                if not re.match(r"mask_(s\d+|ref(head)?\d+|view(head)?\d+_\d+)", name):   # focus.py만 쓰는 중간 파일은 두었다가 작업이 끝날 때 지운다
                    os.replace(video, path / name)
                    files[name] = hashlib.sha256((path / name).read_bytes()).hexdigest()

        found, jobs = {}, [request]
        if request.get("focus"):
            generate(build_find_graph(request), "원본에서 인물이 있는 자리를 찾는 중")
            answer = subprocess.run(CONFIG["focus_cmd"] + [str(path)], input=json.dumps({**TUNING, **request}),
                                    capture_output=True, text=True)
            if answer.returncode:
                raise JobError(f"인물 자리를 자르지 못했습니다: {answer.stderr[-800:]}")
            found = json.loads(answer.stdout)
            if "error" in found:
                raise JobError(found["error"])
            merged = request["mode"] == "replace"
            jobs = []
            for k, shot in enumerate(found["shots"]):
                if shot["window"]:   # 장면에 나오는 인물의 생김새만 설명 글에 덧붙인다
                    looks = [request["people"][j]["look"] for j in shot["people"]]
                    jobs.append({**request, "shot": k, "width": shot["width"], "height": shot["height"], "frames": shot["length"], "views": shot["views"],
                                 "prompt": " ".join([request["prompt"], *filter(None, looks)])})
        parts = [len(segments(job["frames"])) for job in jobs]
        total, before = sum(parts) * request["steps"], 0
        for number, (job, part) in enumerate(zip(jobs, parts), 1):
            own = part * request["steps"]
            place = f"장면 {number}/{len(jobs)}, " if len(jobs) > 1 else ""
            result = path / (f"s{job['shot']}_result.mp4" if found and merged else "result.mp4")
            if result.exists():      # 비켜 주기 전에 마친 장면
                for video in path.glob(f"s{job['shot']}_*.mp4"):
                    files[video.name] = hashlib.sha256(video.read_bytes()).hexdigest()
            else:
                best, scores = path / "best", []
                while True:
                    again = f", 다시 만들기 {len(scores)}번째" if scores else ""
                    generate(build_graph({**job, "seed": job["seed"] + len(scores)}),
                             f"생성 중: 전체 {total}단계 가운데 {{done}}단계({place}구간 {part}개{again})", request["steps"], before, own, total)
                    gather()
                    if not result.exists():
                        raise JobError("생성은 끝났지만 결과 영상을 찾지 못했습니다.")
                    if not (found and merged):
                        break
                    answer = subprocess.run(CONFIG["focus_cmd"] + [str(path), str(job["shot"])], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                    if answer.returncode:
                        raise JobError(f"만든 장면을 확인하지 못했습니다: {answer.stderr[-800:]}")
                    scores.append(json.loads(answer.stdout))
                    if scores[-1] < max(scores):      # 앞에 만든 것이 낫다
                        for video in list(best.iterdir()):
                            os.replace(video, path / video.name)
                    # 두 번 만들어 비슷하면 새 인물의 몸집이나 옷이 원래 다른 것이다
                    if max(scores) >= MATCH or len(scores) > RETRY or len(scores) > 1 and abs(scores[-1] - scores[-2]) < 0.05:
                        break
                    best.mkdir(exist_ok=True)
                    for kind in ("result", "mask_out", "mask_all"):
                        if (path / f"s{job['shot']}_{kind}.mp4").exists():
                            os.replace(path / f"s{job['shot']}_{kind}.mp4", best / f"s{job['shot']}_{kind}.mp4")
                    total, before = total + own, before + own
                if scores:
                    shutil.rmtree(best, ignore_errors=True)
                    found["shots"][job["shot"]] |= {"match": max(scores), "tries": len(scores)}
                    for video in path.glob(f"s{job['shot']}_*.mp4"):
                        files[video.name] = hashlib.sha256(video.read_bytes()).hexdigest()
            before += own
        placed = {"focus": found} if found and merged else {"fitted": {**found["shots"][0], "source": found["source"]}} if found else {}
        return {"files": files, **placed, "generate_s": round(time.time() - started, 1), "done_steps": total, "total_steps": total}
    finally:
        if comfy.poll() is None:
            comfy.terminate()
            try:
                comfy.wait(20)
            except subprocess.TimeoutExpired:
                comfy.kill()
                comfy.wait()


def run_queue():
    lock = try_lock(wait_s=5)
    if lock is None:
        return   # 이미 도는 실행기가 새 작업도 처리한다
    while True:
        sweep()
        queued = [p for p in sorted(JOBS.iterdir()) if read_status(p)["state"] == "queued"]
        if not queued:
            if not any(has_media(p) for p in JOBS.iterdir()):
                return
            time.sleep(3)   # 올리는 중인 입력이나 받아 가지 않은 결과가 있으면 지울 때까지 남는다
            continue
        path, keep, extra = queued[0], (), {}
        try:
            check_cancel(path)
            extra = run_job(path)
            state, message, keep = "done", "완료. 받아 가면 서버에서 지웁니다.", tuple(extra["files"])
        except GiveWay:
            set_status(path, "queued", "다른 사람이 GPU를 쓰기 시작해 멈추고 다시 기다립니다.", gave_way=read_status(path).get("gave_way", 0) + 1)
            purge(path, ("in", "request.json", *(f.name for f in path.glob("s*_*.mp4"))))   # 마친 장면은 두고 이어서 만든다
            continue
        except Cancelled:
            state, message = "cancelled", "취소했습니다."
        except JobError as e:
            state, message = "failed", str(e)
        except Exception as e:   # 한 작업의 오류로 대기열 전체가 멈추지 않게 하고, 이유는 상태에 남긴다
            state, message = "failed", f"예상하지 못한 오류: {type(e).__name__}: {e}"
        purge(path, keep)        # 먼저 지우고 끝났다고 알린다
        set_status(path, state, message, **extra)


# ---------------------------------------------------------------- 명령

def validate(path, r):
    ints = {"width": (256, 1536), "height": (256, 1536), "frames": (5, 901), "steps": (1, 60), "seed": (0, 2**63 - 1)}
    for key, (low, high) in ints.items():
        if type(r.get(key)) is not int or not low <= r[key] <= high:
            raise JobError(f"{key} 값이 범위를 벗어났습니다: {r.get(key)}")
    if r["width"] % 32 or r["height"] % 32 or r["frames"] % 4 != 1:
        raise JobError("가로·세로는 32의 배수, 프레임 수는 4n+1이어야 합니다.")
    for key, allowed in {"mode": ("replace", "animate"), "quality": ("fast", "high"), "when_busy": ("wait", "share")}.items():
        if r.get(key) not in allowed:
            raise JobError(f"{key}는 {allowed} 가운데 하나여야 합니다.")
    for key in ("prompt", "subject_in_video", "subject_in_image", "person_index"):
        if not isinstance(r.get(key), str):
            raise JobError(f"{key}는 글자여야 합니다.")
    for key, (low, high) in {"cfg": (1, 15), "dpo_strength": (0, 2), "fast_strength": (0, 2), "shift": (0.5, 20),
                             "upscale": (1, 2), "upscale_overlap": (0, 16), "reference_scale": (0.1, 2), "focus_margin": (0, 1),
                             "focus_zoom": (1, 8), "focus_below": (0, 1.5)}.items():
        if key in r and not (type(r[key]) in (int, float) and low <= r[key] <= high):
            raise JobError(f"{key} 값이 범위를 벗어났습니다: {r[key]}")
    if any(type(r.get(key, False)) is not bool for key in ("focus", "clean", "relight", "face_view")):
        raise JobError("focus, clean, relight는 참·거짓이어야 합니다.")
    if r.get("focus") and not (type(r.get("area")) is int and 256 * 256 <= r["area"] <= 1536 * 1536):
        raise JobError("focus에는 area가 필요합니다.")
    people = r.get("people")
    if not (isinstance(people, list) and 1 <= len(people) <= 3
            and all(isinstance(p, dict) and isinstance(p.get("who"), str) and isinstance(p.get("look"), str)
                    and type(p.get("views")) is int and 0 <= p["views"] <= 3 for p in people)):
        raise JobError("people은 who, look, views(추가 그림 수 0-3)가 있는 1-3명의 목록이어야 합니다.")
    if not r.get("focus") and any(p["views"] for p in people):
        raise JobError("추가 그림은 focus를 쓸 때만 넣을 수 있습니다.")
    if len(people) > 1 and not (r.get("focus") and r["mode"] == "replace" and all(p["who"] for p in people)):
        raise JobError("새 인물이 여럿이면 replace와 focus를 쓰고, 모두 who가 있어야 합니다.")
    shots, at = r.get("shots"), 0
    if not (isinstance(shots, list) and shots):
        raise JobError("shots가 비었습니다.")
    for shot in shots:
        if not (isinstance(shot, list) and len(shot) == 2 and all(type(v) is int for v in shot) and shot[0] == at and shot[1] >= 1):
            raise JobError("shots는 처음부터 끝까지 빈틈없이 이어진 [시작, 프레임 수] 목록이어야 합니다.")
        at += shot[1]
    if at != r["frames"] or len(shots) > 60 or len(shots) > 1 and r["mode"] == "animate":
        raise JobError("shots의 합이 프레임 수와 다르거나, 장면이 너무 많거나, animate인데 장면이 여럿입니다.")
    needed = {"driving.mp4", *(reference_name(j) for j in range(len(people))), *(view_name(j, v) for j, p in enumerate(people) for v in range(p["views"]))}
    if set(r["input_bytes"]) != needed:
        raise JobError(f"입력 파일이 맞지 않습니다. 필요한 파일: {', '.join(sorted(needed))}")
    for name, size in r["input_bytes"].items():
        file = path / "in" / name
        if not file.exists() or file.stat().st_size != size:
            raise JobError(f"올린 파일이 원본과 다릅니다: {name}")


def missing_files():
    models = Path(CONFIG["models_dir"])
    need = [Path(p) for p in CONFIG["comfy_cmd"] + CONFIG["focus_cmd"] if p.startswith("/")]
    need += [models / MODEL_FOLDERS[k] / v for k, v in CONFIG["models"].items()]
    return [str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in need if not p.exists()]


def public_status(path):
    status = read_status(path)
    if status["state"] == "queued" and (path / "cancel").exists():
        status |= {"state": "cancelled", "message": "취소했습니다."}   # 차례가 오면 실행기가 건너뛴다
    elif status["state"] == "queued" and not runner_alive():
        start_runner()               # 서버가 다시 켜진 뒤 남은 대기 작업을 잇는다
    return {"job_id": path.name, **status, "media_on_server": has_media(path)}


def main(command, args):
    open_jobs()
    if command in ("run", "guard"):
        run_queue() if command == "run" else guard()
        return None
    lock = try_lock()
    if lock is not None:   # 도는 실행기가 없으면 끊긴 작업의 파일을 여기서 지운다
        sweep()
        lock.close()
    if command == "health":
        states = [read_status(p)["state"] for p in JOBS.iterdir()]
        return {"gpu": gpu_state(), "need_free_mib": CONFIG["need_free_mib"], "missing": missing_files(),
                "runner_alive": runner_alive(), "queued": states.count("queued"),
                "active": sum(s in ACTIVE for s in states), "disk_free_gb": shutil.disk_usage(ROOT).free // 10**9}
    if command == "new":
        job_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        (JOBS / job_id / "in").mkdir(parents=True)
        start_runner()     # 올리다 끊겨도 지울 실행기를 미리 띄운다
        return {"job_id": job_id}
    if command == "list":
        return {"jobs": [public_status(p) for p in sorted(JOBS.iterdir(), reverse=True)[:20]]}
    if command == "status" and ID_RE.fullmatch(args[0]) and not (JOBS / args[0]).is_dir():
        return {"job_id": args[0], "state": "missing", "message": "그 번호의 작업이 서버에 없습니다."}
    path = job_dir(args[0])
    if command == "enqueue":
        if (path / "status.json").exists():
            raise JobError("이미 제출한 작업입니다.")
        request = json.load(sys.stdin)
        validate(path, request)
        write_json(path / "request.json", request)
        set_status(path, "queued", "대기열에 넣었습니다.")
        start_runner()
        return public_status(path)
    if command == "status":
        return public_status(path)
    if command == "cancel":
        state = public_status(path)["state"]
        if state not in ("queued", *ACTIVE):
            raise JobError("이미 끝난 작업이라 취소할 것이 없습니다.")
        (path / "cancel").touch()
        if state == "queued":
            purge(path)    # 차례를 기다리지 않고 바로 지운다
        return {"job_id": path.name, "state": "cancelling", "message": "취소를 요청했습니다. 몇 초 안에 멈춥니다."}
    if command == "discard":
        state = read_status(path)["state"]
        if state == "uploading":
            shutil.rmtree(path)
        elif state == "done":
            purge(path)
            set_status(path, "fetched", "PC로 받았고 서버의 영상은 지웠습니다.")
        elif state in ("queued", *ACTIVE):
            raise JobError("아직 끝나지 않은 작업입니다. 먼저 취소하세요.")
        else:
            purge(path)
        return {"job_id": path.name, "media_on_server": path.is_dir() and has_media(path)}
    raise JobError(f"모르는 명령: {command}")


if __name__ == "__main__":
    try:
        answer = main(sys.argv[1], sys.argv[2:])
    except JobError as error:
        answer = {"error": str(error)}
    if answer is not None:
        print(json.dumps(answer, ensure_ascii=True))
