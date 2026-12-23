"""인물 주변만 잘라 크게 만들 준비를 한다(worker.py가 ComfyUI의 가상환경 파이썬으로 부른다).

  venv130/bin/python focus.py jobs/<id>          요청은 표준 입력, 답은 JSON 한 줄
  venv130/bin/python focus.py jobs/<id> <장면>   다 만든 장면에서 새 인물의 자리가 원본 인물의 자리와 겹치는 정도(0-1)

SCAIL-2는 원본 영상을 생성 크기의 절반으로 줄여서 본다. 멀리 찍힌 인물은 얼굴과 손이 몇 화소밖에 남지 않으므로,
장면마다 인물이 지나간 자리만 잘라 화면을 가득 채워 넣는다. replace의 배경은 PC가 원본 위에 합쳐서 되살리고,
animate의 배경은 새 인물 그림의 것을 쓴다.

읽는 파일(앞 단계에서 SAM 3.1이 만든 것. k는 장면, j는 새 인물의 번호)
  out/mask_s<k>_find_*.mp4   원본의 인물들(사람마다 다른 색, 흰 바탕)     out/mask_s<k>_head_*.mp4  원본의 머리들
  out/mask_s<k>_who<j>_*.mp4 people[j].who로 찾은 한 사람                out/mask_ref<j>_*.mp4, mask_refhead<j>_*.mp4  새 인물과 그 머리
  out/mask_view<j>_<v>_*.mp4, mask_viewhead<j>_<v>_*.mp4  새 인물의 추가 그림(다른 각도, 얼굴 확대)에서 찾은 사람들과 머리
만드는 파일(장면마다): in/s<k>_crop.mp4, in/s<k>_canvas.png, in/s<k>_canvas_mask.png, in/s<k>_plain.png(relight일 때),
  in/s<k>_view<n>.png, in/s<k>_view<n>_mask.png  추가 참조. SCAIL-2의 규칙대로 검은 바탕에 인물만 두고 그 인물의 색으로 칠한다
사람을 골랐을 때(person_index, who) 더 만드는 파일(모두 같은 창)
  in/s<k>_crop_mask.mp4, in/s<k>_colors.png  원본의 사람과 그 자리에 들어갈 새 인물을 같은 색으로 칠한 것(SCAIL-2 입력)
  out/s<k>_mask_in_*.mp4, out/s<k>_mask_other_*.mp4  바꿀 사람들, 나머지 사람(PC가 합칠 때 쓴다)
"""
import contextlib
import itertools
import json
import math
import re
import sys
from pathlib import Path

import av
import numpy as np
from av.video.reformatter import Interpolation
from PIL import Image, ImageOps
from scipy import ndimage

EXACT = Interpolation.BICUBIC | Interpolation.ACCURATE_RND | Interpolation.FULL_CHR_H_INT   # 기본 변환은 조금 어두워진다
COLORS = np.array([(0, 0, 255), (255, 0, 0), (0, 255, 0), (255, 0, 255), (0, 255, 255), (255, 255, 0)], np.uint8)   # SCAIL2ColoredMask의 색 순서
LEAD = 4   # 앞에 붙였다가 버리는 화면 수
folder = Path(sys.argv[1])


def people_seen(name):
    """마스크 영상을 1/4 크기로 줄여 세 장마다 하나씩, 사람이 있는 자리를 낸다."""
    with av.open(str(folder / name)) as src:
        for frame in itertools.islice(src.decode(video=0), 0, None, 3):
            yield frame.reformat(width=frame.width // 4, height=frame.height // 4, format="rgb24").to_ndarray().max(axis=2) > 127


if len(sys.argv) > 2:
    k = sys.argv[2]
    drawn = people_seen(f"s{k}_mask_{'all' if (folder / f's{k}_mask_all.mp4').exists() else 'out'}.mp4")
    rest = people_seen(f"s{k}_mask_other.mp4") if (folder / f"s{k}_mask_other.mp4").exists() else itertools.repeat(False)
    same = [(a & b).sum() / max((a | b).sum(), 1) for a, b in ((old | other, new) for old, other, new in zip(people_seen(f"s{k}_mask_in.mp4"), rest, drawn)) if a.any()]
    print(json.dumps(round(float(np.median(same)), 3) if same else 1.0))
    sys.exit()
request = json.load(sys.stdin)
people = request["people"]
picked = [int(v) for v in request["person_index"].split(",") if v]       # 번호로 고른 사람. 비어 있으면 모두
named = any(p["who"] for p in people)                                    # 글로 고른 사람. 새 인물마다 한 명
choose = bool(picked) or named


def frames_of(name):
    with av.open(str(next((folder / "out").glob(f"{name}_*.mp4")))) as src:
        for frame in src.decode(video=0):
            yield frame.reformat(format="rgb24", interpolation=EXACT).to_ndarray()


def people_of(frame):
    """사람마다 다른 색으로 칠한 화면을 번호로 바꾼다. 흰 바탕은 -1이다."""
    high = frame > 127
    label = np.array([-1, 0, 2, 4, 1, 3, 5, -1])[high[..., 0] * 4 + high[..., 1] * 2 + high[..., 2]]
    solid = np.full_like(label, -1)
    for i in np.unique(label[label >= 0]):                              # 압축 때문에 가장자리에 낀 얇은 다른 색은 사람이 아니다
        solid[ndimage.binary_opening(label == i, iterations=2)] = i
    if (solid < 0).all():
        return solid
    near = solid[tuple(ndimage.distance_transform_edt(solid < 0, return_distances=False, return_indices=True))]
    return np.where(frame.min(axis=2) < 128, near, -1)                  # 그 자리는 가까운 사람의 번호로 돌린다


def box_of(mask):
    """조각 몇 개가 멀리 튀어도 흔들리지 않게 양 끝 0.5%는 버린 상자(왼쪽, 위, 오른쪽, 아래)."""
    y, x = np.nonzero(mask)
    if len(x) < 30:
        return None
    return np.percentile(x, 0.5), np.percentile(y, 0.5), np.percentile(x, 99.5) + 1, np.percentile(y, 99.5) + 1


def fail(message):
    print(json.dumps({"error": message}))
    sys.exit()


def clean_edges(image, mask):
    """오려 낸 인물의 가장자리와 머리카락 틈에 남은 배경색을 지운다. 고친 그림과 마스크를 돌려준다.

    밝은 배경이 한두 화소라도 남으면 모델이 그것을 옷의 흰 테두리로 보고 그대로 그린다.
    image는 RGB 배열, mask는 참·거짓 배열이고 크기가 같다. 인물 밖도 가까운 안쪽 색으로 채운다.
    """
    def nearest(where, picture):
        return picture[tuple(ndimage.distance_transform_edt(~where, return_distances=False, return_indices=True))]

    tall = np.ptp(np.nonzero(mask.any(axis=1))[0]) + 1
    rim, band = max(round(0.004 * tall), 2), 0.05 * tall
    depth = ndimage.distance_transform_edt(mask)                        # 가장자리에서 안쪽으로 들어온 거리
    color = image.astype(np.float32)
    behind = nearest(ndimage.distance_transform_edt(~mask) > rim * 2, ndimage.uniform_filter(color, (9, 9, 1)))   # 바로 뒤의 배경색
    sure = (depth > rim) & ((depth > band) | (np.linalg.norm(color - behind, axis=2) > 45))
    if sure.sum() < 0.3 * mask.sum():                                   # 인물과 배경의 색이 비슷하면 가장자리만 다듬는다
        return nearest(depth > rim, image), mask
    own = nearest(sure, ndimage.uniform_filter(color, (3, 3, 1)))       # 가까운 인물의 색
    span = own - behind
    reach = (span ** 2).sum(2)
    share = np.where(reach > 60 ** 2, ((color - behind) * span).sum(2) / np.maximum(reach, 1), 1.0)   # 인물의 몫(1이면 온전한 인물)
    # 배경색과 비슷하고 인물 바깥과 이어진 곳만 도려낸다. 옷 주름처럼 안에 갇힌 밝은 곳은 그대로 둔다
    seen = mask & (depth <= band) & (share <= 0.5) & (np.linalg.norm(color - behind, axis=2) < 60)
    kept = ~ndimage.binary_propagation(~mask, mask=~mask | seen)
    parts, count = ndimage.label(kept)
    if count > 1:                                                       # 떨어져 나온 점은 지운다
        sizes = np.bincount(parts.ravel())
        kept &= (sizes > 0.002 * sizes[1:].sum())[parts]
    solid = sure & kept & ((depth > band) | (share > 0.85) | (ndimage.distance_transform_edt(kept) > 2 * rim))
    return nearest(solid, image), kept


def with_belongings(image, mask):
    """SAM이 빠뜨린 소품처럼, 인물에 둘러싸여 있고 배경과 색이 다른 자리를 더한 마스크(참·거짓)."""
    size = max(round(0.06 * mask.shape[0]), 4)
    edge = np.pad(mask, size, mode="edge")                              # 그림 끝에서 잘린 끈도 둘러싸인 것으로 본다
    wide = ndimage.distance_transform_edt(~edge) <= size
    hull = (ndimage.distance_transform_edt(wide) > size)[size:-size, size:-size]
    outside = ndimage.distance_transform_edt(~mask) > size
    if not outside.any():
        return mask
    color = ndimage.uniform_filter(image.astype(np.float32), (5, 5, 1))
    behind = color[tuple(ndimage.distance_transform_edt(~outside, return_distances=False, return_indices=True))]
    thin = max(round(0.004 * mask.shape[0]), 1)
    extra = ndimage.binary_opening(hull & ~mask & (np.linalg.norm(color - behind, axis=2) > 60), iterations=thin)
    parts, count = ndimage.label(extra)
    for i, spot in enumerate(ndimage.find_objects(parts), 1):
        spot = tuple(slice(max(s.start - 3 * thin, 0), s.stop + 3 * thin) for s in spot)
        part = parts[spot] == i
        ring = ndimage.binary_dilation(part, iterations=2 * thin) & ~part
        if mask[spot][ring].mean() < 0.6:                               # 한쪽만 닿은 것은 뺀다
            extra[spot] &= ~part
    return mask | ndimage.binary_dilation(extra, iterations=2 * thin) & hull


def head_of(heads, mask):
    """마스크 안에 있는 머리의 (가로 가운데, 세로 가운데, 크기). 없으면 None. 크기는 넓이의 제곱근이다."""
    parts, count = ndimage.label(heads)
    if not count:
        return None
    sizes = np.bincount(parts[mask & heads], minlength=count + 1)
    sizes[0] = 0
    if sizes.max() < 60:
        return None
    y, x = np.nonzero(parts == sizes.argmax())
    return x.mean(), y.mean(), math.sqrt(len(x))


def toned(pixels, text):
    """화소(개수, 3) 가운데 글에 적힌 색(red robot, blue robot 등)으로 보이는 비율. 색이 적혀 있지 않으면 None."""
    rgb = pixels.astype(np.float32) / 255
    high, span = rgb.max(axis=1), np.ptp(rgb, axis=1)
    vivid = span / np.maximum(high, 1e-6)
    r, g, b = (rgb / np.maximum(span, 1e-6)[:, None]).T
    hue = np.where(rgb.argmax(axis=1) == 0, (g - b) % 6, np.where(rgb.argmax(axis=1) == 1, b - r + 2, r - g + 4)) * 60
    looks_like = {
        "black": high < 0.25, "white": (vivid < 0.15) & (high > 0.7), "gray|grey|silver": (vivid < 0.15) & (high >= 0.25) & (high <= 0.7),
        "red": (vivid > 0.5) & (high > 0.25) & ((hue < 12) | (hue > 345)), "orange": (vivid > 0.5) & (high > 0.5) & (hue >= 12) & (hue < 42),
        "brown|beige": (vivid > 0.2) & (high <= 0.65) & (hue >= 10) & (hue < 50), "yellow|gold": (vivid > 0.35) & (hue >= 42) & (hue < 70),
        "green": (vivid > 0.2) & (hue >= 70) & (hue < 170), "blue|navy": (vivid > 0.2) & (hue >= 170) & (hue < 255),
        "purple|violet": (vivid > 0.2) & (hue >= 255) & (hue < 295), "pink": (vivid > 0.1) & (high > 0.6) & ((hue >= 295) | (hue < 20) & (vivid < 0.5))}
    named_tones = [spots for words, spots in looks_like.items() if re.search(rf"\b({words})\b", text.lower())]
    return float(np.logical_or.reduce(named_tones).mean()) if named_tones else None


def assign(k, clip):
    """장면 k에서 원본 사람의 번호마다 새 인물의 번호를 정한다. {원본 번호: 새 인물 번호}와 찾은 원본 번호를 돌려준다."""
    area, shared = np.zeros(6), np.zeros((6, len(people)))
    names = [frames_of(f"mask_s{k}_who{j}") if named else itertools.repeat(None) for j in range(len(people))]
    for frame, *hits in zip(frames_of(f"mask_s{k}_find"), *names):
        label = people_of(frame)
        inside = label >= 0
        area += np.bincount(label[inside], minlength=6)
        for j, hit in enumerate(hits):
            if hit is not None:
                shared[:, j] += np.bincount(label[inside & (hit[..., 0] > 127)], minlength=6)
    seen = [i for i in range(6) if area[i] > 0]
    if not named:
        return {i: 0 for i in seen if i in picked}, seen
    share = shared / np.maximum(area, 1)[:, None]
    pairs, order = {}, share.copy()
    for i in seen:
        # 팔이나 뒷모습만 나온 장면에서는 여러 이름이 한 사람을 가리킨다. 이름에 적힌 색이 그 사람에게 뚜렷이 많은 쪽을 앞세운다
        rivals = [j for j in range(len(people)) if share[i, j] > max(0.5, share[i].max() - 0.3)]
        if len(rivals) > 1:
            pixels = np.concatenate([image[::6, ::6][people_of(frame)[::6, ::6] == i]
                                     for image, frame in itertools.islice(zip(clip, frames_of(f"mask_s{k}_find")), 0, None, 5)])
            tones = {j: toned(pixels, people[j]["who"]) for j in rivals} if len(pixels) else {}
            if tones and None not in tones.values():
                first, second = sorted(rivals, key=tones.get, reverse=True)[:2]
                if tones[first] > max(0.15, 1.5 * tones[second]):
                    order[i, first] += 1
    # 잘 맞는 짝부터 정한다. 한 사람을 두 이름이 함께 가리키면 더 많이 겹친 쪽이 갖고, 남은 이름은 남은 사람을 찾는다
    for i, j in sorted(itertools.product(seen, range(len(people))), key=lambda p: -order[p]):
        if share[i, j] > 0.5 and i not in pairs and j not in pairs.values():
            pairs[i] = j
    for i, j in itertools.product(seen, range(len(people))):              # 따라가기가 끊겨 번호가 나뉜 사람
        if share[i, j] > 0.7 and i not in pairs and order[i].argmax() == j:
            pairs[i] = j
    return pairs, seen


def masks_of(k, pairs):
    """장면 k의 화면마다 (새 인물별 자리 목록, 나머지 사람 자리)."""
    for frame in frames_of(f"mask_s{k}_find"):
        if not choose:
            yield [frame.min(axis=2) < 128], None
            continue
        label = people_of(frame)
        chosen = [np.isin(label, [i for i, owner in pairs.items() if owner == j]) for j in range(len(people))]
        yield chosen, (label >= 0) & ~np.logical_or.reduce(chosen)


def place(j, v, scale, x, y):
    """새 인물 j의 v번째 그림을 scale배로 바꿔 그림의 (0, 0)이 캔버스의 (x, y)에 오게 놓은 그림과 마스크(참·거짓)."""
    source, mask = looks[j][v][:2]
    size = round(source.width * scale), round(source.height * scale)
    images = []
    for image, blank in ((source, "white"), (mask, "black")):
        canvas = Image.new("RGB", (gen_w, gen_h), blank)
        canvas.paste(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), (round(x), round(y)))
        images.append(np.asarray(canvas))
    marked = images[1][..., 0] > 127
    return clean_edges(images[0], marked) if request["clean"] and marked.any() else (images[0], marked)


def save_view(name, j, picture, mask, scale, anchor, at):
    """새 인물 j의 다른 그림을 추가 참조로 저장한다. 그림의 anchor 화소가 화면의 at(0-1) 자리에 오게 scale배로 놓는다."""
    w, h = gen_w / scale, gen_h / scale
    left, top = anchor[0] - at[0] * w, anchor[1] - at[1] * h
    box = round(left), round(top), round(left + w), round(top + h)         # 그림 밖은 검게 채워진다
    image, marked = (np.asarray(x.crop(box).resize((gen_w, gen_h), Image.Resampling.LANCZOS)) for x in (picture, mask))
    marked = marked > 127
    if request["clean"] and marked.any():
        image, marked = clean_edges(image, marked)
    soft = ndimage.gaussian_filter(marked.astype(np.float32), 1.0)[..., None]
    Image.fromarray((image * soft + 0.5).astype(np.uint8)).save(folder / f"in/{name}.png")
    Image.fromarray(marked[..., None] * COLORS[j]).save(folder / f"in/{name}_mask.png")


# 1. 새 인물 그림: 인물과 머리의 자리. looks[j]는 그림마다 (그림, 마스크, 상자, 머리)이고 첫째가 기본 그림이다
looks = []
for j in range(len(people)):
    picture = Image.open(folder / ("in/reference.png" if j == 0 else f"in/reference{j}.png")).convert("RGB")
    mask = Image.fromarray((next(frames_of(f"mask_ref{j}")).max(axis=2) > 127).astype(np.uint8) * 255).resize(picture.size)
    mask = with_belongings(np.asarray(picture), np.asarray(mask) > 127)
    box = box_of(mask)
    if box is None:
        fail(f"새 인물 그림{f' {j + 1}번' if len(people) > 1 else ''}에서 인물을 찾지 못했습니다. subject_in_image를 바꿔 보세요.")
    head = np.asarray(Image.fromarray(next(frames_of(f"mask_refhead{j}"))).resize(picture.size))[..., 0] > 127
    looks.append([(picture, Image.fromarray(mask.astype(np.uint8) * 255), box, head_of(head, mask))])
    for v in range(people[j]["views"]):
        picture = Image.open(folder / f"in/view{j}_{v}.png").convert("RGB")
        label = people_of(next(frames_of(f"mask_view{j}_{v}")))
        if (label < 0).all():
            fail(f"새 인물{f' {j + 1}번' if len(people) > 1 else ''}의 추가 그림 {v + 1}번째에서 인물을 찾지 못했습니다. 그 그림을 빼거나 바꿔 보세요.")
        biggest = np.bincount(label[label >= 0]).argmax()                   # 옆 사람이 걸린 그림에서는 가장 크게 나온 사람을 쓴다
        mask = np.asarray(Image.fromarray((label == biggest).astype(np.uint8) * 255).resize(picture.size)) > 127
        head = np.asarray(Image.fromarray(next(frames_of(f"mask_viewhead{j}_{v}"))).resize(picture.size))[..., 0] > 127
        looks[j].append((picture, Image.fromarray(mask.astype(np.uint8) * 255), box_of(mask), head_of(head, mask)))

driving = av.open(str(folder / "in/driving.mp4"))
rate = driving.streams.video[0].average_rate
height, width = driving.streams.video[0].codec_context.height, driving.streams.video[0].codec_context.width
film = driving.decode(video=0)
report, noticed = [], set()

for k, (start, count) in enumerate(request["shots"]):
    clip = [frame.reformat(format="rgb24", interpolation=EXACT).to_ndarray() for frame in itertools.islice(film, count)]
    pairs, seen = assign(k, clip) if choose else ({}, [])
    noticed |= set(seen)
    found, tracks = [], [[] for _ in people]                              # 화면마다 바꿀 사람 모두의 상자, 새 인물마다 (상자, 머리)
    steps, last = [[] for _ in people], [None] * len(people)              # 새 인물마다 바로 앞 화면과 자리가 겹친 비율
    for (chosen, _), skulls in zip(masks_of(k, pairs), frames_of(f"mask_s{k}_head")):
        whole = box_of(np.logical_or.reduce(chosen))
        if whole:
            found.append(whole)
        for j, mask in enumerate(chosen):
            box = box_of(mask) if whole else None
            if box:
                tracks[j].append((box, head_of(skulls[..., 0] > 127, mask)))
                if last[j] is not None:
                    steps[j].append((mask & last[j]).sum() / (mask | last[j]).sum())
            last[j] = mask if box else None
    shot = {"start": start, "count": count, "window": None, "people": []}
    report.append(shot)
    # 사람 없는 그림 화면에서 얼룩을 사람으로 찾을 때가 있다. 얼룩은 잠깐만, 화면마다 다른 자리에서 잡힌다
    present = [j for j, track in enumerate(tracks) if len(track) >= max(3, count // 10)
               and (len(track) > count / 2 or steps[j] and np.median(steps[j]) > 0.3)]
    if not present:                                                       # 사람이 없는 장면은 원본을 그대로 쓴다
        continue
    found = np.array(found)
    talls = {j: float(np.percentile([b[3] - b[1] for b, _ in tracks[j]], 80)) for j in present}
    tall = max(talls.values())
    if tall < 0.04 * height:
        continue
    x0, y0, x1, y1 = found[:, 0].min(), found[:, 1].min(), found[:, 2].max(), found[:, 3].max()

    if request["mode"] == "animate":
        reference, person, box, _ = looks[0][0]
        # 2. 새 인물 그림이 배경까지 그대로 화면이 된다. 원본에서는 인물이 그림 속 인물과 비슷한 크기와 자리에 오도록 창을 잡는다
        gen_w, gen_h = request["width"], request["height"]                # PC가 그림의 비율로 정한 크기
        canvas = ImageOps.fit(reference, (gen_w, gen_h), Image.Resampling.LANCZOS)
        canvas_mask = ImageOps.fit(person, (gen_w, gen_h), Image.Resampling.NEAREST).convert("RGB")
        box = box_of(np.asarray(canvas_mask)[..., 0] > 127)
        margin = 0.04 * tall
        h = max(tall * gen_h / (box[3] - box[1]), y1 - y0 + 2 * margin, (x1 - x0 + 2 * margin) * gen_h / gen_w)   # 지나간 자리를 모두 담는다
        w = h * gen_w / gen_h
        first, foot = found[0], float(np.percentile(found[:, 3], 80))
        left = (first[0] + first[2]) / 2 - (box[0] + box[2]) / 2 / gen_w * w
        top = foot - box[3] / gen_h * h
        low, high = [x1 + margin - w, y1 + margin - h], [x0 - margin, y0 - margin]
        if w <= width:                                                    # 원본 화면 안에 들어가면 벗어나지 않게 한다
            low[0], high[0] = min(max(low[0], 0), width - w), min(high[0], width - w)
        if h <= height:
            low[1], high[1] = min(max(low[1], 0), height - h), min(high[1], height - h)
        left, top = (int(min(max(v, a), max(a, b))) for v, a, b in zip((left, top), low, high))
        w, h = int(w), int(h)
        # 그림 속 인물이 원본의 인물보다 크면 뻗은 손발이 화면 밖으로 나간다. 배경의 위와 양옆이 밋밋하면 그림을 줄이고 가장자리를 늘린다
        shrink = (tall / h) / ((box[3] - box[1]) / gen_h)
        picture, marked = np.asarray(canvas), np.asarray(canvas_mask)[..., 0] > 127
        sides = [(picture[:8].mean(0), marked[:8]), (picture[:, :8].mean(1), marked[:, :8]), (picture[:, -8:].mean(1), marked[:, -8:])]
        if shrink < 0.97 and not any(m.any() or np.abs(line - ndimage.gaussian_filter1d(line, 12, axis=0)).mean() > 2 for line, m in sides):
            # 가장자리 화소를 그대로 늘리면 모델이 화면 밖의 띠로 보고 다른 색을 칠한다. 인물을 지운 배경을 거울처럼 이어 붙이고 그림의 거친 결을 얹는다
            small = round(gen_w * shrink), round(gen_h * shrink)
            gap = round((gen_w - small[0]) * (box[0] + box[2]) / 2 / gen_w)
            pad = (gen_h - small[1], 0), (gap, gen_w - small[0] - gap)
            inner = np.asarray(canvas.resize(small, Image.Resampling.LANCZOS)).astype(np.float32)
            inside = np.asarray(canvas_mask.resize(small, Image.Resampling.NEAREST))[..., 0] > 127
            near = ndimage.binary_dilation(inside, iterations=max(gen_h // 25, 2))   # 마스크에 안 잡힌 가장자리까지 지운다
            plate = inner[tuple(ndimage.distance_transform_edt(near, return_distances=False, return_indices=True))]
            plate = np.where(near[..., None], ndimage.gaussian_filter(plate, (gen_h / 20, gen_h / 20, 0)), plate)   # 지운 자리에만 얼룩이 없게 넓게 흐린다
            plate = ndimage.gaussian_filter(plate, (gen_h / 60, gen_h / 60, 0), mode="reflect")
            grain = 1.48 * float(np.median(np.abs(inner - ndimage.gaussian_filter(inner, (1.5, 1.5, 0)))[~near]))
            wide = np.pad(plate, (*pad, (0, 0)), mode="symmetric") + np.random.default_rng(0).normal(0, grain, (gen_h, gen_w, 1))
            soft = np.pad(np.ones((small[1] - 1, small[0] - 2), np.float32), ((1, 0), (1, 1)))
            soft = np.clip(ndimage.distance_transform_edt(np.pad(soft, ((0, 1), (0, 0)), mode="edge"))[:-1] / 12, 0, 1)   # 이음매를 12화소에 걸쳐 섞는다
            soft = np.pad(np.where(inside, 1, soft), pad)[..., None]
            wide = np.pad(inner, (*pad, (0, 0))) * soft + wide * (1 - soft)
            canvas = Image.fromarray(np.clip(wide + 0.5, 0, 255).astype(np.uint8))
            canvas_mask = Image.fromarray((np.pad(inside, pad) * 255).astype(np.uint8)).convert("RGB")
        canvas_mask = np.asarray(canvas_mask)[..., 0] > 127
    else:
        margin = request["focus_margin"] * tall
        y1 = min(y1 + request["focus_below"] * tall, height)              # 바닥 반사나 긴 그림자까지 담을 때
        w, h = x1 - x0 + 2 * margin, y1 - y0 + 2 * margin
        w, h = max(w, h * 0.5), max(h, w * 0.5)                         # 모델이 익숙한 비율(1:2-2:1) 안에 둔다
        grow = max(1, math.sqrt(request["area"] / request["focus_zoom"] ** 2 / (w * h)))   # 지나치게 확대하지 않는다
        w, h = min(w * grow, width), min(h * grow, height)
        gen_w, gen_h = (max(256, round(math.sqrt(v) / 32) * 32) for v in (request["area"] * w / h, request["area"] * h / w))
        # 창의 비율을 생성 크기의 비율에 맞춘다. 화면 끝에 걸리면 창을 줄이지 않고 2% 안팎 눌러 그린다(합칠 때 도로 펴진다)
        w, h = min(max(w, h * gen_w / gen_h), width), min(max(h, w * gen_h / gen_w), height)
        w, h = int(w) // 2 * 2, int(h) // 2 * 2
        left = int(min(max((x0 + x1 - w) / 2, 0), width - w)) // 2 * 2
        top = int(min(max((y0 + y1 - h) / 2, 0), height - h)) // 2 * 2

        # 2. 새 인물 그림의 크기와 자리. 전신이 보이면 키를, 화면 아래에서 잘렸으면 머리 크기를 원본에 맞춘다
        spots = {}
        for j in present:
            (picture, _, box, face), v, zoom, across = looks[j][0], 0, gen_h / h, gen_w / w
            sight = [head for _, head in tracks[j] if head]
            # 머리가 키의 15%를 넘게 차지하면서 아래 끝에 닿으면 몸이 잘린 것이다(온몸이면 11-13%)
            cropped = np.mean([bool(head) and b[3] >= height - 3 and head[2] > 0.15 * (b[3] - b[1]) for b, head in tracks[j]]) > 0.4 \
                or bool(face) and box[3] >= picture.height - 3 and face[2] > 0.2 * (box[3] - box[1])
            middle = (np.median([(b[0] + b[2]) / 2 for b, _ in tracks[j]]) - left) * across
            if cropped and face and len(sight) > 0.2 * len(tracks[j]):
                size = np.median([s for *_, s in sight]) * zoom
                sharpest = max(range(len(looks[j])), key=lambda n: looks[j][n][3][2] if looks[j][n][3] else 0)
                if size > 1.3 * face[2] and looks[j][sharpest][3][2] > 1.3 * face[2]:   # 온몸 그림의 얼굴을 흐리게 키우느니 얼굴이 크게 나온 그림을 쓴다
                    v, face = sharpest, looks[j][sharpest][3]
                scale = size / face[2] * request["reference_scale"]
                x, y = ((np.median([v[i] for v in sight]) - edge) * ratio for i, edge, ratio in ((0, left, across), (1, top, zoom)))
                y = min(max(y, size * 0.8), gen_h * 0.75)
                spots[j] = ["head", scale, x - face[0] * scale, y - face[1] * scale, v]
            else:
                scale = min(talls[j] * zoom * request["reference_scale"], gen_h * 0.96) / (box[3] - box[1])
                if len(present) == 1:
                    scale, middle, foot = min(scale, gen_w * 0.96 / (box[2] - box[0])), gen_w / 2, gen_h * 0.98
                else:
                    foot = min((np.percentile([b[3] for b, _ in tracks[j]], 80) - top) * zoom, gen_h * 0.98)
                spots[j] = ["foot", scale, middle - (box[0] + box[2]) / 2 * scale, foot - box[3] * scale, v]
        shape = {j: looks[j][spots[j][4]][2] for j in present}               # 이 장면에 쓰는 그림에서 인물의 상자
        # 새 인물끼리 겹치면 가려진 쪽의 모습을 모델이 알 수 없다. 왼쪽부터 순서를 지키며 떼어 놓는다
        order = sorted(present, key=lambda j: spots[j][2] + (shape[j][0] + shape[j][2]) / 2 * spots[j][1])
        if len(order) > 1:
            gap = 0.015 * gen_w
            wides = {j: (shape[j][2] - shape[j][0]) * spots[j][1] for j in order}
            fit = min(1, (gen_w * 0.98 - gap * (len(order) - 1)) / sum(wides.values()))
            edge = gen_w * 0.01
            free = gen_w * 0.98 - gap * (len(order) - 1) - fit * sum(wides.values())
            for n, j in enumerate(order):
                kind, scale, x, y, v = spots[j]
                anchor = looks[j][v][3] if kind == "head" else ((shape[j][0] + shape[j][2]) / 2, shape[j][3])
                x, y = x + anchor[0] * scale * (1 - fit), y + anchor[1] * scale * (1 - fit)   # 머리나 발의 자리를 지키며 줄인다
                scale *= fit
                want = x + shape[j][0] * scale
                start_x = min(max(want, edge), edge + free)
                free -= start_x - edge
                spots[j] = [kind, scale, start_x - shape[j][0] * scale, y, v]
                edge = start_x + fit * wides[j] + gap
        placed = {j: place(j, spots[j][4], *spots[j][1:4]) for j in present}
        if not all(mask.any() for _, mask in placed.values()):
            fail(f"장면 {k + 1}에서 새 인물을 놓을 자리를 정하지 못했습니다.")
        owner = np.argmin([ndimage.distance_transform_edt(~mask) for _, mask in placed.values()], axis=0)
        canvas = np.choose(owner[..., None], [image for image, _ in placed.values()])
        canvas_mask = np.logical_or.reduce([mask for _, mask in placed.values()])
        if request["relight"]:                                            # 밋밋한 바탕에 선 새 인물
            soft = ndimage.gaussian_filter(canvas_mask.astype(np.float32), 1.0)[..., None]
            Image.fromarray((canvas * soft + 150 * (1 - soft) + 0.5).astype(np.uint8)).save(folder / f"in/s{k}_plain.png")
        canvas = Image.fromarray(canvas.astype(np.uint8))
        shot["spots"] = {j: spots[j][0] for j in present}
    # 추가 참조: 받은 그림들과, 온몸 그림을 줄이면서 뭉개진 얼굴을 되살릴 얼굴 확대
    extra = 0
    for j in present:
        used = spots[j][4] if request["mode"] == "replace" else 0
        for v, (picture, mask, box, _) in enumerate(looks[j]):
            if v == used or v == 0 and spots[j][0] == "head":              # 기본 참조로 쓴 그림과, 얼굴 장면에서 쓸모없는 온몸 그림은 뺀다
                continue
            cut = box[3] >= picture.height - 3                             # 상반신 그림은 화면 아래에 붙인다
            scale = 0.96 * min(gen_w / (box[2] - box[0]), gen_h / (box[3] - box[1]))
            save_view(f"s{k}_view{extra}", j, picture, mask, scale, ((box[0] + box[2]) / 2, box[3]), (0.5, 1.0 if cut else 0.98))
            extra += 1
        shown = 1.0 if request["mode"] == "animate" else spots[j][1]
        picture, mask, _, face = looks[j][used]
        if request["face_view"] and len(looks[j]) == 1 and face and face[2] >= 24:   # 받은 추가 그림이 없을 때
            scale = min(gen_w, gen_h) / (3.0 * face[2])
            if scale > 1.5 * shown:
                save_view(f"s{k}_view{extra}", j, picture, mask, scale, face[:2], (0.5, 0.36))
                extra += 1
    canvas.save(folder / f"in/s{k}_canvas.png")
    Image.fromarray(canvas_mask.astype(np.uint8) * 255).convert("RGB").save(folder / f"in/s{k}_canvas_mask.png")

    # 3. 인물 둘레를 잘라 생성 크기로 키운 영상. 모델이 받는 4n+1 프레임이 되게 끝 화면을 되풀이한다
    # 새 인물의 바탕색이 첫 두세 화면에 새어 나온다. 첫머리를 거꾸로 LEAD장 붙여 만들고 합칠 때 버린다
    lead = LEAD if request["mode"] == "replace" else 0
    length = max((lead + count + 2) // 4 * 4 + 1, 5)
    rows, columns = np.clip(np.arange(top, top + h), 0, height - 1), np.clip(np.arange(left, left + w), 0, width - 1)   # 화면 밖은 가장자리 화소로 채운다
    behind = 255 if request["mode"] == "replace" and not request["relight"] else 0   # 교체 방식은 흰 바탕, 움직임 옮기기 방식은 검은 바탕
    writers = {}
    with contextlib.ExitStack() as stack:
        for name in ["in/s{}_crop.mp4"] + (["in/s{}_crop_mask.mp4", "out/s{}_mask_in_00001_.mp4", "out/s{}_mask_other_00001_.mp4"] if choose else []):
            file = stack.enter_context(av.open(str(folder / name.format(k)), "w"))
            out = file.add_stream("libx264", rate=rate, options={"crf": "5", "preset": "veryfast"})
            out.codec_context.width, out.codec_context.height, out.codec_context.pix_fmt = gen_w, gen_h, "yuv420p"
            out.codec_context.colorspace = out.codec_context.color_range = 1   # BT.709. 들어온 영상(driving.mp4)도 같다
            writers[name] = file, out
        pages = zip(clip, masks_of(k, pairs) if choose else itertools.repeat((None, None)))
        opening = list(itertools.islice(pages, lead + 1))
        for image, (chosen, others) in itertools.chain((opening[min(i, len(opening) - 1)] for i in range(lead, 0, -1)), opening, pages):
            if choose:
                every = np.logical_or.reduce(chosen)
                rest = ndimage.binary_dilation(others, iterations=max(height // 90, 2)) & ~every
                if request["mode"] == "animate" and rest[rows][:, columns].any():   # 움직임을 옮길 때 다른 사람이 창에 걸리면 모델이 함께 그린다. 가까운 배경색으로 지운다
                    fill = image[tuple(ndimage.distance_transform_edt(others | every | rest, return_distances=False, return_indices=True))]
                    image = np.where(rest[..., None], ndimage.uniform_filter(fill, (height // 30, height // 30, 1)), image).astype(np.uint8)
                # 창 안의 마스크를 생성 크기로 키운다. 계단이 지지 않게 부드럽게 키운 뒤 반으로 가른다
                large = [np.asarray(Image.fromarray(m[rows][:, columns].astype(np.uint8) * 255).resize((gen_w, gen_h), Image.Resampling.BICUBIC)) > 127
                         for m in (*chosen, others)]
                painted = np.full((gen_h, gen_w, 3), behind, np.uint8)
                for j, mask in enumerate(large[:-1]):
                    painted[mask] = COLORS[j]
                views = [None, painted, np.logical_or.reduce(large[:-1])[..., None] * np.full(3, 255, np.uint8), large[-1][..., None] * np.full(3, 255, np.uint8)]
            else:
                views = [None]
            views[0] = np.asarray(Image.fromarray(image[rows][:, columns]).resize((gen_w, gen_h), Image.Resampling.LANCZOS))
            ready = [av.VideoFrame.from_ndarray(np.ascontiguousarray(v), format="rgb24").reformat(format="yuv420p", dst_colorspace=1, interpolation=EXACT) for v in views]
            for (file, out), frame in zip(writers.values(), ready):
                file.mux(out.encode(frame))
        for file, out in writers.values():
            for _ in range(length - lead - count):
                again = ready[list(writers.values()).index((file, out))]
                again.pts = None
                file.mux(out.encode(again))
            file.mux(out.encode())
    if choose:
        colors = np.full((gen_h, gen_w, 3), 255 - behind, np.uint8)
        for j, mask in ({0: canvas_mask} if request["mode"] == "animate" else {j: mask for j, (_, mask) in placed.items()}).items():
            colors[mask] = COLORS[j]
        Image.fromarray(colors).save(folder / f"in/s{k}_colors.png")
    shot |= {"window": [left, top, w, h], "width": gen_w, "height": gen_h, "length": length, "lead": lead, "people": present, "views": extra,
             "person_height": round(tall), "found": round(len(found) / count, 3),
             "steady": {j: round(float(np.median(steps[j])), 2) for j in present if steps[j]}}

if not any(shot["window"] for shot in report):
    if picked and noticed:
        fail(f"person_index {request['person_index']}번 인물을 찾지 못했습니다. 찾은 번호: {sorted(noticed)}(먼저 나온 순서, 같이 나왔으면 왼쪽부터 0).")
    if named and noticed:
        fail("people의 who로 가리킨 인물을 찾지 못했습니다. 원본 인물의 옷 색이나 머리 모양으로 다시 적어 보세요.")
    fail("원본 영상에서 인물을 찾지 못했습니다. subject_in_video를 바꿔 보세요.")
print(json.dumps({"source": [width, height], "shots": report}))
