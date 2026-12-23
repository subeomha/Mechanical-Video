"""서버가 장면마다 크게 만들어 준 인물(s<장면>_generated.mp4)을 원본 영상(driving.mp4) 위에 합쳐 result.mp4를 만든다(이 PC의 CPU).

  uv run python -X utf8 composite.py "<결과 폴더>/<작업 번호>"     이미 받은 작업을 다시 합칠 때

인물과 그 둘레, 인물에 이어져 달라진 곳(소품, 그림자, 바닥 반사)만 새 영상에서 가져오고
나머지 배경은 원본 화소를 색 변환 없이 그대로 쓴다.
새 영상의 배경색이 원본과 조금 다르면 경계가 보이므로, 인물 둘레 배경의 색 차이를 재어 천천히 변하는 만큼만 맞춘다.
"""
import contextlib
import itertools
import json
import os
import secrets
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
from av.video.reformatter import Interpolation

# 만든 영상은 저장소 바깥, 이 폴더 옆에 둔다. 실수로도 GitHub에 올라가지 않는다
OUTPUTS = Path(os.environ.get("MV_OUTPUTS", Path(__file__).resolve().parent.parent / "Mechanical-Video Archive"))
BT709 = 1
SMALL = 320   # 배경이 밀린 정도를 재는 화면의 높이
# 기본 변환은 반올림 대신 버림을 해서 저장할 때마다 1-2단계씩 어두워진다. 정확한 계산을 켠다.
EXACT = Interpolation.BICUBIC | Interpolation.ACCURATE_RND | Interpolation.FULL_CHR_H_INT


def to_rgb(frame):
    """영상 프레임을 RGB 배열로. 색 규격 표시가 없으면 재생기들처럼 HD는 BT.709, 그보다 작으면 BT.601로 본다."""
    known = frame.colorspace not in (0, 2)
    return frame.reformat(format="rgb24", src_colorspace=None if known else BT709 if frame.height >= 720 else 6,
                          interpolation=EXACT).to_ndarray()


def to_frame(rgb):
    return av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24").reformat(
        format="yuv420p", dst_colorspace=BT709, interpolation=EXACT)


def add_video(target, rate, size, **options):
    """색 규격을 BT.709로 적은 H.264 영상 트랙."""
    stream = target.add_stream("libx264", rate=rate, options=options)
    c = stream.codec_context
    c.width, c.height, c.pix_fmt = *size, "yuv420p"
    c.colorspace = c.color_primaries = c.color_trc = BT709
    c.color_range = 1
    return stream


def blur(image, sigma):
    """넓은 흐림은 1/4 크기에서 계산해 빠르게 한다."""
    height, width = image.shape[:2]
    small = cv2.resize(image, (max(width // 4, 1), max(height // 4, 1)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), max(sigma / 4, 0.5)), (width, height), interpolation=cv2.INTER_LINEAR)


def cut(image, window):
    """창(왼쪽, 위, 너비, 높이)만큼 자른다. 화면 밖은 서버(focus.py)처럼 가장자리 화소로 채운다."""
    left, top, width, height = window
    rows = np.clip(np.arange(top, top + height), 0, image.shape[0] - 1)
    return image[rows][:, np.clip(np.arange(left, left + width), 0, image.shape[1] - 1)]


def ellipse(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(round(radius), 1) + 1,) * 2)


def fill(image, hole):
    """hole 자리를 가장 가까운 바깥 화소의 색으로 메운다. 그림자나 빛의 경계가 그대로 이어지고, 이음매가 보이지 않게 메운 곳만 조금 흐린다."""
    if hole.all() or not hole.any():
        return image
    far, nearest = cv2.distanceTransformWithLabels(hole.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    places = np.zeros(nearest.max() + 1, np.int64)
    places[nearest[~hole]] = np.flatnonzero(~hole)
    filled = image.reshape(-1, 3)[places[nearest]]
    height = hole.shape[0]
    return image + (blur(filled, 0.008 * height) - image) * np.clip(far / (0.004 * height), 0, 1)[..., None]


def prepare(original, generated, person, before, after, foreign=0.0, grow=0.02, tone=0.06):
    """생성 화면의 배경색을 원본에 맞추고, 인물이 확실한 자리와 달라진 정도를 함께 돌려준다. before, after는 원본과 결과의 인물 마스크.

    grow, tone은 창 높이에 대한 비율. 달라진 정도는 1/4 크기이고, 흐린 화면끼리 빼므로 무늬가 조금 어긋난 것은 세지 않는다.
    모델은 배경만 통째로 밝게 그릴 때가 있다(인물은 거의 그대로). 그래서 색은 인물 바깥에서만 고친다.
    foreign(0-1)은 배경을 아예 다르게 그린 정도. 1이면 모델의 배경을 쓰지 않고, 원래 인물을 지운 원본 위에 새 인물만 오려 얹는다.
    """
    height, width = person.shape
    small = width // 4, height // 4
    wide = cv2.dilate(person.astype(np.uint8), ellipse(grow * height))     # 머리카락·움직임 번짐까지 담는다
    original, generated = original.astype(np.float32), generated.astype(np.float32)

    def smooth(image):
        return cv2.GaussianBlur(cv2.resize(image, small, interpolation=cv2.INTER_AREA), (0, 0), max(0.012 * height / 4, 0.8))

    goal, now = smooth(original), smooth(generated)
    gap, free = goal - now, cv2.resize(wide, small, interpolation=cv2.INTER_AREA) == 0
    usual = np.median(gap[free], axis=0) if free.any() else np.zeros(3, np.float32)   # 화면 전체가 밝아진 만큼
    for _ in range(2):                                                     # 소품이나 반사처럼 새로 생긴 것은 배경색 계산에서 뺀다
        plain = (free & (np.abs(gap - usual).max(axis=2) < 24)).astype(np.float32)
        near = cv2.GaussianBlur(plain, (0, 0), 0.15 * height / 4)[..., None]
        usual = (cv2.GaussianBlur(gap * plain[..., None], (0, 0), 0.15 * height / 4) + 0.02 * usual) / (near + 0.02)
    new = cv2.dilate(1 - plain, ellipse(0.01 * height / 4))
    background = (1 - np.maximum(wide, cv2.resize(new, (width, height), interpolation=cv2.INTER_NEAREST))).astype(np.float32)
    usual = cv2.resize(usual, (width, height), interpolation=cv2.INTER_LINEAR)
    lost = (original - generated) * background[..., None]
    near = blur(background, tone * height)[..., None]
    shift = (blur(lost, tone * height) + 0.02 * usual) / (near + 0.02)
    close = blur(background, tone / 3 * height)[..., None]                 # 배경에 바로 붙은 자리는 그 옆의 색을 따른다
    shift += (blur(lost, tone / 3 * height) / (close + 1e-3) - shift) * np.clip(close * 4, 0, 1)
    # 인물의 가장자리 화소는 인물색과 배경색이 섞여 있다. 섞인 비율을 구해 배경의 몫만 고쳐야 밝거나 어두운 테가 남지 않는다
    edge = max(0.003 * height, 0.8)
    solid = after.astype(np.uint8)
    if foreign > 0:                                                        # 맞닿은 두 사람 사이의 가는 틈은 배경이 아니다
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, ellipse(0.008 * height))
    core = cv2.erode(solid, ellipse(edge))
    body = blur(core.astype(np.float32), 0.015 * height)[..., None]
    paint = blur(generated * core[..., None].astype(np.float32), 0.015 * height) / (body + 1e-3)
    behind = (blur(generated * background[..., None], tone * height) + 0.02 * (original - usual)) / (near + 0.02)
    behind += (blur(generated * background[..., None], tone / 3 * height) / (close + 1e-3) - behind) * np.clip(close * 4, 0, 1)
    around = cv2.dilate(solid, ellipse(3 * edge)) > 0
    rim = around & (core == 0)
    if foreign > 0:
        behind += foreign * (fill(generated, around) - behind)             # 모델이 그린 빛의 경계 옆에서도 바로 뒤의 색을 알 수 있게
    line = (paint[rim] - behind[rim]) * (body[rim] > 0.01)
    inside = core.astype(np.float32)
    inside[rim] = np.clip(((generated[rim] - behind[rim]) * line).sum(axis=1) / ((line * line).sum(axis=1) + 200), 0, 1)
    inside = cv2.GaussianBlur(inside, (0, 0), 0.7)
    inside = inside[..., None]
    placed = generated + shift * (1 - inside)
    if foreign > 0:
        clean = fill(original, cv2.dilate(before.astype(np.uint8), ellipse(0.015 * height)) > 0)
        body = np.where(rim[..., None], paint + (generated - paint) * inside, generated)   # 가장자리는 인물 안쪽의 색을 쓴다
        placed += foreign * (clean + (body - clean) * inside - placed)
    generated = placed
    return generated, wide, np.abs(goal - smooth(generated)).max(axis=2)


def reach(wide, change, off, above=(28, 48), below=(10, 22), far=(0.1, 0.3)):
    """인물과 이어진 채 크게 달라진 곳(소품, 옷자락, 그림자, 바닥 반사)까지 넓힌 마스크(1/4 크기, 0-1).

    above, below는 달라진 정도(0-255)의 (시작, 확실한 값). 그림자와 반사는 옅지만 발 근처와 그 아래에만 생기므로
    그쪽만 민감하게 보고, 위쪽은 안개나 조명의 작은 차이를 잡지 않게 엄격하게 본다.
    off는 배경이 원본과 다르게 그려진 정도. 빛의 경계를 다른 자리에 그린 장면(대개 50 이상, 잘 맞으면 30 이하)에서는
    그 차이를 그림자로 잘못 옮겨 얼룩이 되므로 그만큼 더 엄격하게 본다.
    far는 인물에서 떨어질 수 있는 거리(위쪽, 발 아래쪽. 창 높이에 대한 비율). 끝으로 갈수록 옅어진다.
    """
    height, width = change.shape
    core = cv2.resize(wide, (width, height), interpolation=cv2.INTER_AREA) > 0
    rows = np.nonzero(core.any(axis=1))[0]
    if not len(rows):
        return np.zeros_like(change)
    tall = rows[-1] - rows[0] + 1
    down = np.clip((np.arange(height) - rows[-1]) / (0.1 * tall) + 1.5, 0, 1)[:, None]   # 종아리 위 0, 발 둘레부터 1
    low, high = (u + (d - u) * down + 2 * max(off - 30, 0) for u, d in zip(above, below))
    body = core | (change > (low + high) / 2)
    body = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, ellipse(0.012 * height)) | core.astype(np.uint8)   # 가는 연결은 끊는다
    _, parts = cv2.connectedComponents(body)
    joined = np.isin(parts, np.unique(parts[core])) & (parts > 0)
    limit = (far[0] + (far[1] - far[0]) * down) * height
    joined = cv2.dilate(joined.astype(np.uint8), ellipse(0.01 * height)).astype(np.float32)
    joined *= np.clip(2 - 2 * cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5) / limit, 0, 1)
    return np.maximum(joined * np.clip((change - low) / (high - low), 0, 1), core).astype(np.float32)


def blend(original, generated, keep, wide, extra, open_sides, feather=0.012):
    """원본 위에 인물(wide)과 함께 달라진 곳(extra)을 얹고 keep은 원본으로 둔다. open_sides(왼, 위, 오른, 아래)는 창이 화면 끝이 아닌 쪽."""
    height, width = wide.shape
    soft = max(feather * height, 1.0)
    alpha = cv2.GaussianBlur(cv2.dilate(wide, ellipse(2 * soft)).astype(np.float32), (0, 0), soft)   # wide 안쪽은 거의 1을 지킨다
    more = cv2.GaussianBlur(cv2.resize(extra, (width, height), interpolation=cv2.INTER_LINEAR), (0, 0), soft)
    ramp = max(0.06 * height, 1)                                           # 창 끝에서 그림자·반사가 잘려 보이지 않게 옅어지게 한다
    x, y = np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    ends = [x, y, x[::-1], y[::-1]]
    fade = [np.clip(e / ramp, 0, 1) if is_open else np.ones_like(e) for e, is_open in zip(ends, open_sides)]
    alpha = np.maximum(alpha, more * (fade[0] * fade[2])[None] * (fade[1] * fade[3])[:, None])
    if keep is not None:
        alpha = alpha * (1 - keep)
    mixed = np.clip(original + (generated - original) * alpha[..., None] + 0.5, 0, 255).astype(np.uint8)
    return mixed, alpha > 1 / 255


def planes(frame):
    """yuv420p 배열의 밝기(Y)와 색(U, V) 판."""
    height, width = frame.shape[0] * 2 // 3, frame.shape[1]
    flat, n = frame.reshape(-1), height * width
    half = height // 2, width // 2
    return flat[:n].reshape(height, width), flat[n:n + n // 4].reshape(half), flat[n + n // 4:].reshape(half)


def tidy(mask, others):
    """고른 인물의 마스크(0/1)에서, 다른 사람으로 잘못 나뉜 작은 조각은 되찾고 인물과 떨어진 티끌은 버린다."""
    height, width = mask.shape
    count, parts, stats, _ = cv2.connectedComponentsWithStats(others, connectivity=8)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area > 0.003 * height * width:
            continue
        near = round(0.015 * height) + 1
        spot = np.s_[max(y - near, 0):y + h + near, max(x - near, 0):x + w + near]
        part = (parts[spot] == i).astype(np.uint8)
        ring = cv2.dilate(part, ellipse(0.014 * height)) > cv2.dilate(part, ellipse(0.006 * height))   # 조각과 인물 사이의 가는 틈은 빼고 본다
        if mask[spot][ring].mean() > 0.55:                                 # 둘레가 거의 고른 인물이다. 사이의 가는 틈까지 메운다
            whole = cv2.morphologyEx(mask[spot] | part, cv2.MORPH_CLOSE, ellipse(0.008 * height))
            mask[spot] |= whole & cv2.dilate(part, ellipse(0.01 * height))
    count, parts, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count > 2:
        areas = stats[:, cv2.CC_STAT_AREA].copy()
        areas[0] = 0
        mask &= (areas > 0.003 * areas.max())[parts].astype(np.uint8)
    return mask


def pick_people(folder, k):
    """여러 사람이 색으로 나뉜 s<k>_mask_all.mp4에서 바꾼 사람(mask_in)의 자리에 있는 새 인물만 골라 s<k>_mask_out.mp4로 쓴다."""
    bits = np.array([-1, 0, 2, 4, 1, 3, 5, -1], np.int8)                   # 색의 순서는 서버의 focus.py와 같다
    labels, inside, total = [], np.zeros(6), np.zeros(6)
    with av.open(str(folder / f"s{k}_mask_all.mp4")) as every, av.open(str(folder / f"s{k}_mask_in.mp4")) as before:
        rate = every.streams.video[0].average_rate
        for colors, m0 in zip(every.decode(video=0), before.decode(video=0)):
            high, m0 = to_rgb(colors) > 127, to_rgb(m0)[..., 0]
            label = bits[high[..., 0] * 4 + high[..., 1] * 2 + high[..., 2]]
            around = cv2.dilate(cv2.resize(m0, label.shape[::-1]), ellipse(0.03 * len(label))) > 127
            total += np.bincount(label[label >= 0], minlength=6)
            inside += np.bincount(label[(label >= 0) & around], minlength=6)
            labels.append(label)
    share = inside / np.maximum(total, 1)
    chosen = [i for i in range(6) if share[i] > 0.6 or inside[i] and i == int(inside.argmax())]
    part = folder / f"s{k}_mask_out.mp4.{secrets.token_hex(4)}.part"
    with av.open(str(part), "w", format="mp4") as dst:
        out = add_video(dst, rate, labels[0].shape[::-1], crf="5", preset="veryfast")
        for label in labels:
            mask, others = np.isin(label, chosen), label >= 0
            mask = tidy(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, ellipse(2)), (others & ~mask).astype(np.uint8)) * 255
            dst.mux(out.encode(to_frame(np.repeat(mask[..., None], 3, axis=2))))
        dst.mux(out.encode())
    os.replace(part, folder / f"s{k}_mask_out.mp4")


def ahead(work, items, threads=4):
    """items마다 work를 몇 개씩 동시에 돌리고 순서대로 낸다."""
    with ThreadPoolExecutor(threads) as pool:
        waiting = deque()
        for item in items:
            waiting.append(pool.submit(work, *item))
            if len(waiting) > threads:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def pieces(folder, k, shot):
    """장면 k의 화면마다 (원본 프레임, 창 안의 원본, 생성 화면(만든 크기), 인물 마스크 세 장: 원본, 결과, 고르지 않은 사람(없으면 None))."""
    left, top, width, height = shot["window"]
    with contextlib.ExitStack() as stack:
        films = [stack.enter_context(av.open(str(folder / name))).decode(video=0)
                 for name in ("driving.mp4", f"s{k}_generated.mp4", f"s{k}_mask_in.mp4", f"s{k}_mask_out.mp4")]
        films[0] = itertools.islice(films[0], shot["start"], shot["start"] + shot["count"])
        others = folder / f"s{k}_mask_other.mp4"
        films.append(stack.enter_context(av.open(str(others))).decode(video=0) if others.exists() else itertools.repeat(None))
        films[1:] = (itertools.islice(film, shot.get("lead", 0), None) for film in films[1:])   # 버리려고 앞에 붙인 화면
        for frame, made, *masks in zip(*films):
            masks = [None if m is None else cv2.resize(to_rgb(m)[..., 0], (width, height), interpolation=cv2.INTER_LINEAR) for m in masks]
            yield frame, to_rgb(frame)[top:top + height, left:left + width], to_rgb(made), masks


def spread_out(size):
    """화면의 자리마다 (가로 -1~1, 세로 -1~1, 1)."""
    x, y = np.meshgrid(np.linspace(-1, 1, size[0]), np.linspace(-1, 1, size[1]))
    return np.stack([x, y, np.ones_like(x)], -1)


def drift(original, made, person, spread=0.06):
    """모델이 그린 배경이 원본에서 밀린 만큼(원본의 자리 → 생성 화면의 자리, 높이에 대한 비율). 높이 SMALL로 줄여서 잰다.

    모델은 화면을 1-2% 줄이거나 몇 화소 옆으로 그리곤 한다. 그대로 합치면 인물 둘레의 창틀이나 기둥이 끊겨 보인다.
    화면 전체의 이동과 배율(3x2 행렬)을 먼저 구하고, 거기서 벗어난 만큼은 무게와 함께 인물 쪽으로 부드럽게 이어서 돌려준다.
    """
    size = round(person.shape[1] * SMALL / person.shape[0]), SMALL
    even = cv2.createCLAHE(3, (4, 4))                                      # 색과 밝기가 달라도 무늬로 견준다
    a, b = (even.apply(cv2.cvtColor(cv2.resize(x, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)) for x in (original, made))
    finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow, back = finder.calc(a, b, None), finder.calc(b, a, None)
    grid = np.stack(np.meshgrid(np.arange(size[0]), np.arange(size[1])), -1).astype(np.float32)
    returned = np.linalg.norm(flow + cv2.remap(back, grid + flow, None, cv2.INTER_LINEAR), axis=2)
    steep = [np.abs(cv2.Sobel(a.astype(np.float32), 5, *way)) for way in ((1, 0), (0, 1))]
    trust = np.clip(cv2.GaussianBlur(sum(steep), (0, 0), 2) / 60, 0, 1)    # 밋밋한 벽에서는 이동을 알 수 없다
    trust *= (returned < 1) & (np.linalg.norm(flow, axis=2) < 0.05 * SMALL)   # 갔다가 제자리로 돌아오는 곳만 믿는다
    trust *= cv2.dilate(cv2.resize(person.astype(np.uint8), size, interpolation=cv2.INTER_AREA), ellipse(4)) == 0
    flow, places, sure = flow / SMALL, spread_out(size), trust.copy()
    for _ in range(4):                                                     # 움직이는 다른 사람처럼 따로 노는 곳은 무게를 줄여 가며 맞춘다
        weighed = places * sure[..., None]
        whole = np.linalg.solve(np.einsum("yxi,yxj->ij", weighed, places) + np.diag([0.02, 0.02, 0.002]) * sure.size,
                                np.einsum("yxi,yxj->ij", weighed, flow))
        sure = trust / (1 + (np.linalg.norm(flow - places @ whole, axis=2) * SMALL / 1.5) ** 2)
    rest = (flow - places @ whole) * trust[..., None]
    return whole, *(cv2.GaussianBlur(x.astype(np.float32), (0, 0), spread * SMALL) for x in (rest, trust))


def veil(original, made, person):
    """생성 화면의 검정이 원본보다 뜬 정도(0-255). 화면에서 가장 어두운 1%가 원본보다 밝고 배경도 그만큼 밝아졌을 때만 뜬 것으로 본다."""
    size = person.shape[1] // 4, person.shape[0] // 4
    a, b = (cv2.cvtColor(cv2.resize(x, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (original, made))
    free = cv2.resize(person.astype(np.uint8), size, interpolation=cv2.INTER_AREA) == 0
    if not free.any():
        return 0.0
    return float(np.clip(min(np.percentile(b, 1) - np.percentile(a, 1), np.median(((b - a) * 255 / (255 - np.minimum(a, 250)))[free])), 0, 40))   # 밝은 곳일수록 덜 뜬다


def mismatch(original, made, person):
    """인물 둘레의 배경이 원본과 다르게 그려진 정도(0-255). 화면 전체가 밝아진 만큼은 빼고, 많이 다른 쪽 10%의 값을 쓴다.
    전체가 밝아지기만 한 것은 색으로 고칠 수 있으므로 70쯤 되어야 다른 배경으로 본다."""
    size = person.shape[1] // 8, person.shape[0] // 8
    a, b = (cv2.GaussianBlur(cv2.resize(x, size, interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 1) for x in (original, made))
    spot = cv2.resize(person.astype(np.uint8), size, interpolation=cv2.INTER_AREA)
    free = cv2.dilate(spot, ellipse(0.03 * size[1])) == 0
    near = free & (cv2.dilate(spot, ellipse(0.15 * size[1])) > 0)
    if not near.any():
        return 0.0
    gap = a - b
    usual = np.median(gap[free], axis=0)
    return float(max(np.percentile(np.abs(gap[near] - usual).max(axis=1), 90), 0.65 * np.abs(usual).max()))


def foreign(off):
    """mismatch로 잰 값을 0(원본과 같은 배경)-1(다른 배경)로. 시험한 장면 23개에서 같은 배경은 30 아래, 다른 배경은 대개 50 위였다."""
    return float(np.clip((off - 30) / 15, 0, 1))


def box(mask):
    """인물이 차지한 (왼쪽, 위, 오른쪽, 아래). 인물이 없거나 창 끝에 잘렸으면 None. 얼룩 몇 화소에 흔들리지 않게 끝의 0.3%는 버린다."""
    height, width = mask.shape
    total = mask.sum()
    if total < 0.002 * height * width:
        return None
    ends = []
    for axis in (0, 1):
        run = np.cumsum(mask.sum(axis=axis)) / total
        ends.append((np.searchsorted(run, 0.003), np.searchsorted(run, 0.997)))
    (left, right), (top, bottom) = ends
    edge = 0.01 * height
    return None if min(left, top) < edge or right > width - edge or bottom > height - edge else np.array([left, top, right, bottom], np.float32)


def refit(boxes, size):
    """인물만 오려 얹을 때, 새 인물의 키와 발 자리를 원래 인물에 맞추는 화면마다의 3x2 행렬(drift의 whole과 같은 꼴).
    잴 수 없거나, 크기와 발 자리가 거의 맞으면 None(이때는 배경으로 잰 drift가 더 정확하다)."""
    width, height = size
    known = [(i, a, b) for i, (a, b) in enumerate(boxes) if a is not None and b is not None]
    if len(known) < max(len(boxes) / 2, 1):
        return None
    grow = 1 / np.clip(np.median([(a[3] - a[1]) / (b[3] - b[1]) for _, a, b in known]), 0.85, 1.18)   # 배율은 장면 내내 하나로 둔다
    middle = np.array([((a[0] + a[2]) / 2, a[3], (b[0] + b[2]) / 2, b[3]) for _, a, b in known])
    if abs(grow - 1) < 0.04 and np.abs(np.median(middle[:, 2:] - middle[:, :2], axis=0)).max() < 0.03 * height:
        return None
    frames = np.arange(len(boxes))
    x, y, to_x, to_y = (np.interp(frames, [i for i, *_ in known], column) for column in middle.T)
    out = np.zeros((len(boxes), 3, 2), np.float32)
    out[:, 0, 0], out[:, 1, 1] = width / 2 * (grow - 1), height / 2 * (grow - 1)
    out[:, 2, 0], out[:, 2, 1] = (width / 2 - x) * (grow - 1) + to_x - x, (height / 2 - y) * (grow - 1) + to_y - y
    return out / height


def measure(folder, k, shot):
    """장면 k의 화면마다 생성 화면을 옮길 거리, 검정이 뜬 정도, 배경이 다르게 그려진 정도. 화면마다 떨리지 않게 앞뒤로도 고르게 한다."""
    def look(_, original, made, masks):
        person = (masks[0] > 127) | (masks[1] > 127)
        return *drift(original, made, person), veil(original, made, person), mismatch(original, made, person), [box(m > 127) for m in masks[:2]]

    *found, boxes = zip(*ahead(look, pieces(folder, k, shot)))
    wholes, flows, weights, veils, offs = found
    away = np.array([foreign(off) for off in offs], np.float32)[:, None, None]
    fit = refit(boxes, shot["window"][2:]) if away.any() else None
    if fit is not None:
        wholes, flows = np.stack(wholes) * (1 - away) + fit * away, np.stack(flows) * (1 - away[..., None])
    # 긴 장면을 이어 만들면 뒤로 갈수록 뿌옇게 뜰 때가 있다. 처음부터 밝은 것은 새 인물의 옷 색일 수 있으므로 장면 앞부분보다 더 뜬 만큼만 고친다
    veils = np.array(veils) - np.median(veils[:max(min(len(veils) // 3, 24), 1)])
    veils = np.where(veils > 2, veils, 0)
    values = (np.stack(x).astype(np.float32) for x in (wholes, flows, weights, veils, offs))
    wholes, flows, weights, veils, offs = (cv2.GaussianBlur(x.reshape(len(x), -1), (1, 9), 0, sigmaY=2, borderType=cv2.BORDER_REPLICATE).reshape(x.shape)
                                           for x in values)
    veils = veils * np.clip((45 - offs) / 15, 0, 1)                        # 배경 자체가 다르게 그려졌으면 뜬 것인지 알 수 없다
    places = spread_out(flows.shape[2:0:-1])
    return [(places @ whole).astype(np.float32) + flow / (weight[..., None] + 0.02) for whole, flow, weight in zip(wholes, flows, weights)], veils, offs


def moved(image, move, how, before=None):
    """measure가 잰 만큼 그림을 옮긴다. 옮기면서 드러난 창 바깥은 가장자리 화소로 채운다.
    인물 마스크를 옮길 때는 원본의 인물 마스크(before)를 함께 준다. 원본 인물이 닿지 않은 쪽의 바깥에는 인물이 없다."""
    height, width = image.shape[:2]
    grid = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1).astype(np.float32)
    grid += cv2.resize(move, (width, height), interpolation=cv2.INTER_LINEAR) * height
    out = cv2.remap(image, grid, None, how, borderMode=cv2.BORDER_REPLICATE)
    if before is not None:
        edge = max(round(0.01 * height), 2)
        for strip, outside in ((before[:, :edge], grid[..., 0] < 0), (before[:, -edge:], grid[..., 0] > width - 1),
                               (before[:edge], grid[..., 1] < 0), (before[-edge:], grid[..., 1] > height - 1)):
            if not (strip > 127).any():
                out[outside] = 0
    return out


def layers(folder, k, shot, moves, veils, offs):
    """장면 k의 화면마다 dict: frame 원본 프레임, original 창 안의 원본, generated 자리와 색을 맞춘 생성, wide 인물 자리, extra 인물과 함께 달라진 곳,
    masks 원본과 결과의 인물(창 크기), keep 고르지 않은 다른 사람이 있어 원본을 남길 자리(0-1. 새 인물이 그 앞을 가린 곳은 뺀다. 없으면 None)."""
    width, height = shot["window"][2:]

    def one(piece, move, lift, off):
        frame, original, made, masks = piece
        made, masks[1] = moved(made, move, cv2.INTER_LANCZOS4), moved(masks[1], move, cv2.INTER_LINEAR, masks[0])   # 만든 크기에서 옮긴 뒤 줄여야 덜 흐려진다
        if lift > 0:
            made = np.clip((made.astype(np.float32) - lift) * (255 / (255 - lift)) + 0.5, 0, 255).astype(np.uint8)
        before, after, rest = (None if m is None else m > 127 for m in masks)
        person, keep = before | after, None
        if rest is not None and rest.any():
            keep = (cv2.dilate(rest.astype(np.uint8), ellipse(0.008 * height)) > 0) & ~after
            person &= ~keep
            keep = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), max(0.003 * height, 0.8))
        how = cv2.INTER_AREA if made.shape[1] > width else cv2.INTER_CUBIC
        generated, wide, change = prepare(original, cv2.resize(made, (width, height), interpolation=how), person, before, after, foreign(off))
        if keep is not None:
            change = change * (1 - cv2.resize(keep, change.shape[::-1], interpolation=cv2.INTER_AREA))
        return {"frame": frame, "original": original, "generated": generated, "wide": wide, "extra": reach(wide, change, off),
                "masks": (before, after), "keep": keep}

    yield from ahead(one, zip(pieces(folder, k, shot), moves, veils, offs))


def steady(images, sigma=1.2, span=4):
    """함께 달라진 곳이 화면마다 켜졌다 꺼졌다 하지 않게 앞뒤 span장과 섞는다. (화면, 고르게 한 extra)를 낸다."""
    weights = np.exp(-0.5 * (np.arange(-span, span + 1) / sigma) ** 2)
    weights /= weights.sum()
    near = deque(maxlen=2 * span + 1)
    for x in itertools.chain(images, [None] * span):                       # 처음과 끝에서는 그 장을 되풀이한다
        near.extend([x or near[-1]] * (1 if near else span + 1))
        if len(near) == near.maxlen:
            yield near[span], sum(w * y["extra"] for w, y in zip(weights, near)).astype(np.float32)


def merged_frames(folder, k, shot, size):
    """장면 k를 원본 위에 합친 yuv420p 배열과, 화면 전체 크기의 인물 마스크 두 장(원본, 결과)을 차례로 낸다."""
    left, top, width, height = shot["window"]
    if (folder / f"s{k}_mask_all.mp4").exists():
        pick_people(folder, k)
    fixes = measure(folder, k, shot)
    area = np.s_[top:top + height, left:left + width]
    half = np.s_[top // 2:(top + height) // 2, left // 2:(left + width) // 2]   # 창의 위치와 크기는 짝수다
    sides = left > 0, top > 0, left + width < size[0], top + height < size[1]
    for x, extra in steady(layers(folder, k, shot, *fixes)):
        mixed, touched = blend(x["original"], x["generated"], x["keep"], x["wide"], extra, sides)
        whole = x["frame"].to_ndarray(format="yuv420p").copy()
        small = touched.reshape(height // 2, 2, width // 2, 2).any((1, 3))
        for old, new, where in zip(planes(whole), planes(to_frame(mixed).to_ndarray()), (touched, small, small)):
            spot = old[area if where is touched else half]
            spot[where] = new[where]
        masks = []
        for mask in x["masks"]:
            masks.append(np.zeros((size[1], size[0]), np.uint8))
            masks[-1][area] = mask * np.uint8(255)
        yield whole, *masks


def copy_track(source, kind, target, track):
    """영상이나 소리 트랙 하나를 다시 압축하지 않고 옮긴다."""
    with av.open(str(source)) as src:
        for packet in src.demux(**{kind: 0}):
            if packet.dts is not None:
                packet.stream = track
                target.mux(packet)


def add_sound(folder):
    """서버가 만든 소리 없는 영상(generated.mp4)에 원본의 소리를 붙여 result.mp4를 만든다. 화면도 소리도 다시 압축하지 않는다."""
    folder = Path(folder)
    part = folder / f"result.mp4.{secrets.token_hex(4)}.part"
    try:
        with av.open(str(folder / "generated.mp4")) as made, av.open(str(folder / "driving.mp4")) as src, av.open(str(part), "w", format="mp4") as out:
            picture = out.add_stream_from_template(made.streams.video[0])
            sound = out.add_stream_from_template(src.streams.audio[0]) if src.streams.audio else None
            copy_track(folder / "generated.mp4", "video", out, picture)
            if sound:
                copy_track(folder / "driving.mp4", "audio", out, sound)
        os.replace(part, folder / "result.mp4")
    finally:
        part.unlink(missing_ok=True)


def composite(folder):
    """장면마다 합쳐 한 편으로 잇는다. 사람이 없는 장면은 원본을 그대로 쓴다. 평가용 mask_in.mp4, mask_out.mp4(화면 전체 크기)도 만든다."""
    folder = Path(folder)
    shots = json.loads((folder / "result.json").read_text(encoding="utf-8"))["focus"]["shots"]
    parts = {name: folder / f"{name}.mp4.{secrets.token_hex(4)}.part" for name in ("mask_in", "mask_out", "result")}
    try:
        with contextlib.ExitStack() as stack:
            src = stack.enter_context(av.open(str(folder / "driving.mp4")))
            files = {name: stack.enter_context(av.open(str(part), "w", format="mp4")) for name, part in parts.items()}
            video = src.streams.video[0]
            size = video.codec_context.width, video.codec_context.height
            tracks = {name: add_video(file, video.average_rate, size, crf="14" if name == "result" else "10", preset="medium" if name == "result" else "veryfast")
                      for name, file in files.items()}
            sound = files["result"].add_stream_from_template(src.streams.audio[0]) if src.streams.audio else None
            film = src.decode(video=0)
            for k, shot in enumerate(shots):
                plain = itertools.islice(film, shot["count"])
                if shot["window"]:
                    ready = merged_frames(folder, k, shot, size)
                    for _ in plain:                                        # merged_frames가 원본을 따로 읽으므로 그만큼 건너뛴다
                        pass
                else:
                    blank = np.zeros((size[1], size[0]), np.uint8)
                    ready = ((frame.to_ndarray(format="yuv420p"), blank, blank) for frame in plain)
                for whole, before, after in ready:
                    whole = av.VideoFrame.from_ndarray(whole, format="yuv420p")
                    whole.colorspace, whole.color_range = BT709, 1
                    files["result"].mux(tracks["result"].encode(whole))
                    for name, mask in (("mask_in", before), ("mask_out", after)):
                        files[name].mux(tracks[name].encode(to_frame(np.repeat(mask[..., None], 3, axis=2))))
            for name, file in files.items():
                file.mux(tracks[name].encode())
            if sound:
                copy_track(folder / "driving.mp4", "audio", files["result"], sound)
        for name, part in parts.items():                                   # result.mp4를 마지막에 바꾼다
            os.replace(part, folder / f"{name}.mp4")
    finally:
        for part in parts.values():
            part.unlink(missing_ok=True)


if __name__ == "__main__":
    composite(sys.argv[1])
