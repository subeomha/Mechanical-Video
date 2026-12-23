"""GPU 서버에 ComfyUI·파이썬 패키지·모델을 설치한다 (표준 라이브러리만 사용).

이 파일이 있는 폴더 안에만 설치한다. sudo를 쓰지 않고, 서버의 다른 가상환경은 건드리지 않는다.
다시 실행하면 끝난 것은 건너뛰고, 받다 만 파일은 이어 받는다.
  setsid nohup python3 install.py > install.log 2>&1 < /dev/null &
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
print(time.strftime("%F %T"), "설치 시작:", ROOT, flush=True)

# 남은 용량이 받을 양의 1.5배보다 적으면 시작하지 않는다(패키지는 풀면 커지므로 15GB로 잡는다).
left = sum(f["bytes"] for f in manifest["files"] if not (ROOT / f["to"]).exists())
VENV = manifest.get("python", {}).get("venv", "venv")
need = int(left * 1.5) + (0 if (ROOT / (VENV + ".ok")).exists() else 15 * 10**9 * bool(manifest.get("python")))
if shutil.disk_usage(ROOT).free < need:
    sys.exit(f"디스크 여유가 부족합니다. 필요 {need / 1e9:.0f}GB, 여유 {shutil.disk_usage(ROOT).free / 1e9:.0f}GB")

# 1. ComfyUI 소스
if manifest.get("comfyui") and not (ROOT / "comfyui/main.py").exists():
    print("ComfyUI", manifest["comfyui"]["version"], "받는 중", flush=True)
    archive, unpack = ROOT / "comfyui.tar.gz", ROOT / "comfyui.unpack"
    with urllib.request.urlopen(manifest["comfyui"]["url"], timeout=60) as src, open(archive, "wb") as dst:
        shutil.copyfileobj(src, dst)
    shutil.rmtree(unpack, ignore_errors=True)
    with tarfile.open(archive) as tar:
        tar.extractall(unpack, filter="data")
    shutil.copytree(next(unpack.iterdir()), ROOT / "comfyui", dirs_exist_ok=True)
    shutil.rmtree(unpack)
    archive.unlink()

# 2. 별도 가상환경: requirements.lock의 버전과 해시가 모두 맞아야 설치된다
if manifest.get("python") and not (ROOT / (VENV + ".ok")).exists():
    print("파이썬 패키지 설치 중:", VENV, flush=True)
    subprocess.run([sys.executable, "-m", "venv", str(ROOT / VENV)], check=True)
    subprocess.run([str(ROOT / VENV / "bin/python"), "-m", "pip", "install", "--no-cache-dir", "--progress-bar", "off",
                    "--require-hashes", "--extra-index-url", manifest["python"]["index"],
                    "-r", str(ROOT / "requirements.lock")], check=True)
    (ROOT / (VENV + ".ok")).touch()

# 3. 모델: 이어 받기 → 용량·sha256 확인 → 제 이름으로 바꾸기
for item in manifest["files"]:
    target = ROOT / item["to"]
    if target.exists():
        print("있음:", target.name, flush=True)
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(5):
        have = part.stat().st_size if part.exists() else 0
        if have >= item["bytes"]:
            break
        print(f"받는 중: {target.name} {have / 1e9:.2f}/{item['bytes'] / 1e9:.2f}GB", flush=True)
        request = urllib.request.Request(item["url"], headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as src:
                with open(part, "ab" if src.status == 206 else "wb") as dst:   # 이어 받기를 못 하는 서버면 처음부터
                    shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
        except OSError as e:
            print("끊김, 다시 시도:", e, flush=True)
            time.sleep(5 * (attempt + 1))
    digest = hashlib.sha256()
    if part.exists():
        with open(part, "rb") as src:
            while block := src.read(8 * 1024 * 1024):
                digest.update(block)
    if digest.hexdigest() != item["sha256"]:
        # 덜 받은 파일은 다음 실행에서 이어 받고, 다 받았는데 내용이 다르면 버린다.
        if part.exists() and part.stat().st_size >= item["bytes"]:
            part.unlink()
        sys.exit(f"해시가 다르거나 덜 받은 파일입니다: {target.name}. 다시 실행하세요.")
    part.rename(target)
    print("확인:", target.name, flush=True)

print(time.strftime("%F %T"), "설치 끝", flush=True)
