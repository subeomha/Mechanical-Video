"""실험 목록을 차례로 만들고 품질을 재서 표로 남긴다.

  uv run --group dev python -X utf8 tools/experiment.py experiments/plan.json

plan.json: {"base": {submit_video 인자}, "runs": {"이름": {바꿀 인자}}}
이미 결과가 있는 이름은 건너뛰고, 제출해 둔 채 끊긴 작업은 새로 만들지 않고 이어서 받는다(experiments/submitted.json). GPU를 다른 사람이 쓰는 동안에는 서버에 아무것도 올리지 않고 기다린다.
결과: experiments/results.csv, 영상은 결과 폴더(composite.py의 OUTPUTS)의 <작업 번호>/
"""
import asyncio
import copy
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from composite import OUTPUTS

plan_file = Path(sys.argv[1])
plan = json.loads(plan_file.read_text(encoding="utf-8"))
table = plan_file.parent / "results.csv"
FIELDS = ["name", "job_id", "state", "size", "frames", "generate_s", "gave_way", "bg_psnr", "motion_iou", "center_err",
          "height_ratio", "id_ref", "id_orig", "id_base", "flicker", "sharp", "seam", "person_found", "changes", "note"]
rows = list(csv.DictReader(table.open(encoding="utf-8-sig"))) if table.exists() else []
finished = {r["name"] for r in rows if r["state"] == "fetched"}
todo = {name: change for name, change in plan["runs"].items() if name not in finished}
submitted_file = plan_file.parent / "submitted.json"
submitted = json.loads(submitted_file.read_text(encoding="utf-8")) if submitted_file.exists() else {}
server = StdioServerParameters(command=sys.executable, args=["-X", "utf8", str(HERE / "mcp_server.py")],
                               env={**os.environ, "MV_OUTPUTS": str(OUTPUTS)})


async def main():
    async with Client(stdio_client(server)) as client:
        async def call(tool, **args):
            for attempt in range(6):   # 잠깐 끊긴 연결은 다시 해 본다
                answer = await client.call_tool(tool, args)
                text = next((c.text for c in answer.content if c.type == "text"), "")
                if not answer.is_error:
                    return json.loads(text)
                if "ssh" not in text and "scp" not in text:
                    break
                await asyncio.sleep(20)
            raise RuntimeError(text)

        async def collect(name, job, change):
            while (status := await call("video_status", job_id=job["job_id"]))["state"] not in (
                    "fetched", "failed", "cancelled", "expired", "missing", "merge_failed"):
                await asyncio.sleep(10)
            row = {"name": name, "job_id": job["job_id"], "state": status["state"], "size": job["size"], "frames": job["frames"],
                   "generate_s": status.get("generate_s"), "gave_way": status.get("gave_way", 0),
                   "changes": json.dumps(change, ensure_ascii=False), "note": ""}
            if status["state"] == "fetched":
                await call("fetch_video", job_id=job["job_id"])   # 비교 그림을 만든다
                done = await asyncio.to_thread(subprocess.run, [
                    sys.executable, "-X", "utf8", str(HERE / "tools/evaluate.py"), str(OUTPUTS / job["job_id"])],
                    capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
                if done.returncode:
                    row["note"] = "평가 실패: " + done.stderr.strip()[-300:]
                else:
                    row |= json.loads(done.stdout.strip().splitlines()[-1])
                if plan.get("same") and {**plan["base"], **change}.get("mode", "replace") == "replace":   # 원본과 같은 인물로 만든 실험은 같은 순간끼리 견준다
                    done = await asyncio.to_thread(subprocess.run, [
                        sys.executable, "-X", "utf8", str(HERE / "tools/same.py"), str(OUTPUTS / job["job_id"])],
                        capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
                    print(done.stdout if not done.returncode else "같은 인물 비교 실패: " + done.stderr.strip()[-300:], flush=True)
            else:
                row["note"] = status["message"][:500]
            rows.append(row)
            submitted.pop(name, None)
            submitted_file.write_text(json.dumps(submitted, ensure_ascii=False, indent=1), encoding="utf-8")
            with table.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            print(time.strftime("%H:%M"), {k: row.get(k) for k in FIELDS if k != "changes"}, flush=True)

        shown = None
        for name, change in todo.items():             # 차례를 기다리는 입력이 서버에 놓이지 않게 한 편을 끝내고 다음 편을 올린다
            if name in submitted:
                print(time.strftime("%H:%M"), "이어 받기", name, submitted[name]["job_id"], flush=True)
                await collect(name, submitted[name], change)
                continue
            quiet = 0
            while True:   # 다른 사람이 쓰는 동안에는 올리지 않는다. 연속 실험의 틈일 수 있어 1분 간격으로 세 번 비어 있어야 올린다
                health = await call("gpu_status")
                quiet = 0 if health["gpu"]["processes"] else quiet + 1
                if health["active"] or health["queued"] or quiet >= 3:
                    break
                if quiet == 0 and shown != "wait":
                    print(time.strftime("%H:%M"), "GPU를 다른 사람이 쓰고 있어 기다립니다", flush=True)
                    shown = "wait"
                await asyncio.sleep(60)
            shown = None
            args = copy.deepcopy({**plan["base"], **change, "if_busy": "wait", "evaluate": True})
            args["tuning"] = {**plan["base"].get("tuning", {}), **change.get("tuning", {})}
            local = lambda path: str((plan_file.parent / path).resolve())   # 계획 파일이 있는 폴더 기준
            for holder in (args, *args.get("people", [])):
                for key in ("video_path", "image_path"):
                    if key in holder:
                        holder[key] = local(holder[key])
                if "views" in holder:
                    holder["views"] = [local(v) for v in holder["views"]]
            job = await call("submit_video", **args)
            print(time.strftime("%H:%M"), "제출", name, job["job_id"], job["size"], job["frames"], flush=True)
            submitted[name] = {k: job[k] for k in ("job_id", "size", "frames")}
            submitted_file.write_text(json.dumps(submitted, ensure_ascii=False, indent=1), encoding="utf-8")
            await collect(name, job, change)


asyncio.run(main())
