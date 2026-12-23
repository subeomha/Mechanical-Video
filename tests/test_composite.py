"""합성(composite.py)을 정답을 아는 가짜 화면으로 시험한다(이 PC만 사용, 약 10초).

모델이 실제로 저지르는 일을 흉내 낸다: 배경만 통째로 밝아짐, 화면이 조금 줄고 밀림, 뒤로 갈수록 검정이 뜸, 밝고 어두운 경계가 옮겨짐,
첫머리에 새 인물의 바탕색이 새어 나옴.
실행: uv run python -X utf8 tests/test_composite.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from composite import add_video, composite, moved, tidy, to_frame, to_rgb

W, H, COUNT = 960, 544, 24
results = []


def person(image, x, skin, cloth):
    """머리와 몸이 있는 사람을 그리고 마스크를 돌려준다."""
    mask = np.zeros((H, W), np.uint8)
    cv2.ellipse(mask, (x, 190), (48, 62), 0, 0, 360, 1, -1)
    cv2.rectangle(mask, (x - 70, 250), (x + 70, 500), 2, -1)
    image[mask == 1], image[mask == 2] = skin, cloth
    return mask > 0


def write(path, images):
    with av.open(str(path), "w") as file:
        out = add_video(file, 24, images[0].shape[1::-1], crf="5", preset="veryfast")
        for image in images:
            file.mux(out.encode(to_frame(np.ascontiguousarray(image))))
        file.mux(out.encode())


def trial(name, light=0, move=0.0, zoom=1.0, haze=0, lit=0, lead=0):
    """light 배경 밝기, move 옆으로 밀린 화소, zoom 배율, haze 마지막 화면에서 검정이 뜬 정도,
    lit 바닥의 밝은 빛 경계가 내려간 화소, lead 앞에 붙은 회색 화면 수. 인물 둘레와 인물의 오차를 잰다."""
    wall = np.zeros((H, W, 3), np.uint8)
    wall[:] = np.linspace(70, 95, H)[:, None, None]
    wall[:, ::80], wall[:, 1::80], wall[:, 2::80], wall[:, 3::80] = (180, 140, 40), (180, 140, 40), (180, 140, 40), (180, 140, 40)   # 세로 창틀
    wall[-60:] = 4                                                         # 검은 바닥
    other = wall.copy()
    if lit:
        wall[380:], other[380 + lit:] = 215, 215
    films = {key: [] for key in ("driving", "s0_generated", "s0_mask_in", "s0_mask_out")}
    truth, spots = [], []
    for i in range(COUNT):
        x = 380 + 5 * i
        before, goal = wall.copy(), wall.copy()
        old = person(before, x, (200, 150, 120), (150, 30, 30))
        person(goal, x, (225, 185, 160), (14, 14, 18))
        drawn = np.clip(other.astype(int) + light, 0, 255).astype(np.uint8)
        new = person(drawn, x, (225, 185, 160), (14, 14, 18))
        lift = haze * max(i - COUNT // 2, 0) / (COUNT / 2 - 1)
        drawn = np.clip(drawn * (1 - lift / 255) + lift, 0, 255).astype(np.uint8)
        shift = np.float32([[zoom, 0, (1 - zoom) * W / 2 + move], [0, zoom, (1 - zoom) * H / 2]])
        drawn = cv2.warpAffine(drawn, shift, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        new = cv2.warpAffine(new.astype(np.uint8) * 255, shift, (W, H))
        for key, image in zip(films, (before, drawn, np.repeat(old[..., None] * np.uint8(255), 3, 2), np.repeat(new[..., None], 3, 2))):
            films[key].append(image)
        truth.append(goal)
        spots.append(old)
    for key in list(films)[1:]:
        films[key][:0] = [np.full((H, W, 3), 150 if key == "s0_generated" else 0, np.uint8)] * lead
    folder = Path(tempfile.mkdtemp(prefix="mv_합성_"))
    for key, images in films.items():
        write(folder / f"{key}.mp4", images)
    shot = {"start": 0, "count": COUNT, "window": [0, 0, W, H], "width": W, "height": H, "lead": lead}
    (folder / "result.json").write_text(json.dumps({"focus": {"shots": [shot]}}), encoding="utf-8")
    composite(folder)
    with av.open(str(folder / "result.mp4")) as file:
        made = [to_rgb(x) for x in file.decode(video=0)]
    around, body, rim = [], [], []
    for goal, image, spot in zip(truth, made, spots):
        gap = np.abs(goal.astype(int) - image).mean(axis=2)
        far = cv2.distanceTransform((~spot).astype(np.uint8), cv2.DIST_L2, 5)
        deep = cv2.distanceTransform(spot.astype(np.uint8), cv2.DIST_L2, 5)
        around.append(gap[(far > 4) & (far < 40)].mean())
        rim.append(np.abs((image.astype(int) - goal).mean(axis=2)[(far > 0) & (far <= 6)].mean()))
        body.append(gap[deep > 6].mean())
    values = {"둘레": round(float(max(around)), 1), "테": round(float(max(rim)), 1), "인물": round(float(max(body)), 1)}
    ok = values["둘레"] < 4 and values["테"] < 9 and values["인물"] < 5
    results.append(ok)
    print("통과" if ok else "실패", "|", name, "|", values, flush=True)
    if ok:
        shutil.rmtree(folder)
    else:
        print("   남긴 폴더:", folder)


trial("그대로 그림")
trial("배경만 30 밝아짐", light=30)
trial("배경을 75 밝은 다른 색으로 그림", light=75)
trial("8화소 밀리고 1.5% 줄어듦", move=8, zoom=0.985)
trial("뒤로 갈수록 검정이 24까지 뜸", haze=24)
trial("세 가지가 한꺼번에", light=20, move=-6, zoom=0.99, haze=18)
trial("바닥의 빛 경계가 50화소 내려감", lit=50)
trial("앞에 붙인 회색 화면 넷을 버림", lead=4)


def check(name, ok):
    results.append(bool(ok))
    print("통과" if ok else "실패", "|", name, flush=True)


# 창 끝에 닿게 크게 그린 인물을 줄여 올릴 때
foot, inner, cut = (np.zeros((H, W), np.uint8) for _ in range(3))
foot[300:, 400:480], inner[300:500, 400:480], cut[300:, 400:480] = 255, 255, 255
up = np.zeros((2, 2, 2), np.float32)
up[..., 1] = 40 / H                                                        # 40화소 위로
check("창 끝에 닿은 발이 아래로 늘어나지 않음", not moved(foot, up, cv2.INTER_LINEAR, inner)[H - 38:].any())
check("원본도 화면 끝에서 잘렸으면 끝까지 이어짐", moved(foot, up, cv2.INTER_LINEAR, cut)[H - 1, 440] == 255)
# 인물의 작은 조각을 다른 사람으로 잘못 나눴을 때
body, others = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
body[200:300, 100:700], body[200:222, 500:522], others[202:220, 502:520] = 1, 0, 1
body[450:456, 300:308], others[310:520, 720:900] = 1, 1                      # 티끌, 옆에 선 진짜 다른 사람
clean = tidy(body.copy(), others)
check("인물의 조각을 되찾음", clean[204:298, 102:698].mean() > 0.998)
check("떨어진 티끌은 버림", not clean[440:470].any())
check("옆 사람은 넣지 않음", not clean[310:, 720:].any())
print(f"{sum(results)}/{len(results)} 통과")
sys.exit(not all(results))
