"""영상에서 장면이 바뀌는 곳을 찾는다. 장면마다 인물의 크기와 자리가 달라 따로 만들어야 한다."""
import cv2
import numpy as np

SHORTEST = 5    # 모델이 받는 가장 짧은 길이. 이보다 짧은 토막(번쩍임, 한두 프레임짜리 컷)은 옆 장면에 붙인다
REACH = 10      # 한 프레임 사이에 움직였다고 보는 거리(가로 128화소로 줄인 화면에서)
# 앞 화면으로 설명되지 않는 정도(값)와, 그것이 앞뒤 화면의 평소 값보다 몇 배인지(배율)를 함께 본다.
# 화면이 21번 바뀌는 영상 두 편과 한 장면짜리 여섯 편에서 값 x 배율은 진짜 전환이 1.3 이상, 장면 안의 빠른 움직임이 0.8 이하였다.
# 배율이 낮은 것은 계속 어지러운 화면(그림 효과)이다.
PRODUCT, TIMES = 1.0, 4.0


def describe(rgb):
    """프레임 하나를 견주기 쉬운 작은 흑백 그림으로 줄인다."""
    small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (128, 72), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small.astype(np.float32), (0, 0), 0.8)


def unexplained(before, after):
    """앞 화면의 조각들을 조금씩 움직여도 만들 수 없는 정도. 움직임은 0에 가깝고, 색과 구도가 비슷해도 다른 장면이면 크다."""
    wide = cv2.copyMakeBorder(before, REACH, REACH, REACH, REACH, cv2.BORDER_REPLICATE)
    height, width = after.shape
    best = np.full((height // 8, width // 8), np.inf, np.float32)
    for dy in range(0, 2 * REACH + 1, 2):
        for dx in range(0, 2 * REACH + 1, 2):
            left = np.abs(after - wide[dy:dy + height, dx:dx + width])
            best = np.minimum(best, cv2.resize(left, best.shape[::-1], interpolation=cv2.INTER_AREA))   # 8x8 조각마다의 평균
    return float(best.mean() / (after.std() + 4))


def find_shots(looks):
    """describe 결과의 목록을 받아 [(시작 프레임, 프레임 수), ...]을 돌려준다."""
    n = len(looks)
    jump = np.array([0.0] + [unexplained(a, b) for a, b in zip(looks, looks[1:])])
    cuts = [0]
    for k in range(1, n):
        near = np.r_[jump[max(k - 6, 1):k], jump[k + 1:k + 7]]
        times = jump[k] / max(np.median(near), 1e-3) if len(near) else 0
        if times > TIMES and jump[k] * times > PRODUCT:
            cuts.append(k)
    shots = []
    for start, end in zip(cuts, cuts[1:] + [n]):
        if shots and (end - start < SHORTEST or shots[-1][1] < SHORTEST):
            shots[-1][1] += end - start
        else:
            shots.append([start, end - start])
    return [tuple(s) for s in shots]
