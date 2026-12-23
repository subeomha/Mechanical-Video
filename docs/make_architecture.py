# Mechanical-Video README 아키텍처 그림. 계층 구조에 이름과 큰 흐름만 넣고 기능 설명은 넣지 않는다(설명은 README 본문).
# 양식: 가로 7.1 in, 글자 3단(9.0 / 8.0 / 7.2 pt), 회색 머리띠 계층, 직각 꺾은 화살, 번호 붙은 흐름. 다른 Mechanical 저장소의 그림과 같은 색을 쓴다.
# 상자의 파일 이름은 실제로 있는지 확인한 뒤 그린다. 함수 정의 없이 인라인.
# 사용: uv run --with matplotlib python -X utf8 docs/make_architecture.py [출력.png]
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "architecture.png")
plt.rcParams.update({"font.family": ["Arial", "Malgun Gothic"], "axes.unicode_minus": False})

FH, FB, FS = 9.0, 8.0, 7.2
INK, INK2, EDGE, FRAME, BAND, BG = "#1F1F1F", "#595959", "#404040", "#808080", "#D9D9D9", "#F2F2F2"
OCH, OCH_L, PUR, PUR_L = "#B8860B", "#F3E6C4", "#6B4C8A", "#E4DDEC"
W, H = 100.0, 82.0
fig = plt.figure(figsize=(7.1, 7.1 * H / W))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

# ── 계층 틀: (x0, y0, x1, y1, 이름, 덧붙임) ──
TEXT = []; BH = 3.4
LAYER = [(2, 67.5, 62, 80.5, "입력", ""), (66, 67.5, 98, 80.5, "결과 폴더", ""), (2, 44.5, 98, 59.0, "내 컴퓨터", ""),
         (2, 18.5, 98, 36.0, "GPU 서버", "영상과 그림은 메모리에만 두고 끝나면 지움"), (2, 4.0, 98, 13.0, "공개 모델", "")]
for (x0, y0, x1, y1, t, more) in LAYER:
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec=FRAME, lw=0.8, zorder=1))
    ax.add_patch(Rectangle((x0, y1 - BH), x1 - x0, BH, fc=BAND, ec=FRAME, lw=0.8, zorder=1.1))
    TEXT.append(ax.text(x0 + 1.0, y1 - BH / 2 - 0.1, t, fontsize=FH, fontweight="bold", color=INK, ha="left", va="center", zorder=9))
    if more: TEXT.append(ax.text(x0 + 19.0, y1 - BH / 2 - 0.1, more, fontsize=FS, color=INK2, ha="left", va="center", zorder=9))

# ── 상자: 이름 → (열, y0, y1, 면, 테두리, 굵은 이름, 파일 이름) ──
COL = [(5, 27), (37, 59), (71, 93)]
SPEC = {
    "원본": (1, 69.3, 75.3, PUR_L, PUR, "원본 영상", ""), "그림": (0, 69.3, 75.3, PUR_L, PUR, "새 인물 그림, 설명 글", ""),
    "결과": (2, 69.3, 75.3, PUR_L, PUR, "완성 영상", ""),
    "MCP": (0, 46.6, 53.6, OCH_L, OCH, "MCP 서버", "mcp_server.py"), "장면": (1, 46.6, 53.6, OCH_L, OCH, "장면 나누기", "shots.py"),
    "합성": (2, 46.6, 53.6, OCH_L, OCH, "합치기", "composite.py"),
    "실행기": (0, 23.6, 30.6, OCH_L, OCH, "작업 실행기", "server/worker.py"), "초점": (1, 23.6, 30.6, OCH_L, OCH, "인물 찾기와 배치", "server/focus.py"),
    "생성": (2, 23.6, 30.6, BG, EDGE, "영상 생성", "ComfyUI"),
}
BOX = {k: (COL[v[0]][0], v[1], COL[v[0]][1], v[2], *v[3:]) for k, v in SPEC.items()}
lost = [v[7] for v in BOX.values() if v[7].endswith(".py") and not os.path.exists(os.path.join(HERE, "..", v[7]))]
assert not lost, lost
for k, (x0, y0, x1, y1, fc, ec, nm, sub) in BOX.items():
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, lw=1.0, zorder=2))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.1
    TEXT.append(ax.text(cx, cy + (1.45 if sub else 0), nm, fontsize=FB, fontweight="bold", color=PUR if fc == PUR_L else INK, ha="center", va="center", zorder=9))
    if sub: TEXT.append(ax.text(cx, cy - 1.6, sub, fontsize=FS, color=INK2, ha="center", va="center", zorder=9))
for x, t in ((16.0, "SAM 3.1 (인물 찾기)"), (48.0, "SCAIL-2, Wan 2.1 (영상 생성)"), (82.0, "SeedVR2 (크게 키우기)")):
    TEXT.append(ax.text(x, 6.7, t, fontsize=FS, color=INK, ha="center", va="center", zorder=9))

# ── 흐름: (점 목록, 종류, 번호, 이름, 번호 원의 가운데) ──
CX = {k: (v[0] + v[2]) / 2 for k, v in BOX.items()}; CY = {k: (v[1] + v[3]) / 2 for k, v in BOX.items()}
FLOW = [
    ([(CX["MCP"], 67.5), (CX["MCP"], 53.6)], "run", 1, "제출", (CX["MCP"] + 2.4, 63.2)),
    ([(27, CY["MCP"]), (37, CY["장면"])], "run", 2, "", (32.0, CY["MCP"] + 2.4)),
    ([(CX["장면"], 46.6), (CX["장면"], 40.2), (CX["실행기"], 40.2), (CX["실행기"], 30.6)], "run", 3, "보내기", (28.0, 40.2)),
    ([(27, CY["실행기"]), (37, CY["초점"])], "run", 4, "", (32.0, CY["실행기"] + 2.4)),
    ([(59, CY["초점"]), (71, CY["생성"])], "run", 5, "", (65.0, CY["초점"] + 2.4)),
    ([(CX["생성"], 23.6), (CX["생성"], 20.8), (CX["초점"], 20.8), (CX["초점"], 23.6)], "again", 6, "어긋나면 다시", (57.5, 20.8)),
    ([(CX["생성"], 30.6), (CX["합성"], 46.6)], "run", 7, "받기", (CX["생성"] + 2.4, 40.2)),
    ([(55, 67.5), (55, 63.2), (75, 63.2), (75, 53.6)], "run", 0, "배경과 소리", (59.0, 63.2)),
    ([(86, 53.6), (86, 67.5)], "run", 8, "완성", (88.4, 63.2)),
    ([(CX["초점"], 13.0), (CX["초점"], 18.5)], "run", 0, "", None),
]
for (pts, kd, n, nm, at) in FLOW:
    ls = "-" if kd == "run" else (0, (4, 2.2))
    if len(pts) > 2: ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=EDGE, lw=1.1, ls=ls, solid_joinstyle="miter", zorder=5)
    p, q = np.array(pts[-2], float), np.array(pts[-1], float)
    tail = p if kd == "run" else q - (q - p) / np.hypot(*(q - p)) * 1.3          # 점선은 화살촉 바로 앞까지만 긋는다
    if kd != "run": ax.plot([p[0], tail[0]], [p[1], tail[1]], color=EDGE, lw=1.1, ls=ls, zorder=5)
    an = ax.annotate("", xy=pts[-1], xytext=tuple(tail), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.1, ls="-", mutation_scale=9, shrinkA=0, shrinkB=0), zorder=6); an.set_gid("꺾은 화살")
    if at is None: continue
    x, y = at; over = any(a[1] == b[1] == y for a, b in zip(pts[:-1], pts[1:]))   # 가로 선 위에 놓이는 이름은 흰 바탕으로 쓴다
    if n: ax.add_patch(Circle((x, y), 1.25, fc=EDGE, ec="none", zorder=8)); ax.text(x, y - 0.08, str(n), fontsize=FS, fontweight="bold", color="white", ha="center", va="center", zorder=9)
    if nm: TEXT.append(ax.text(x + (2.0 if n else 0), y - 0.1, nm, fontsize=FS, fontweight="bold", color=INK, ha="left", va="center", bbox=dict(fc="white", ec="none", pad=1.8) if over else None, zorder=8.5))

# ── 범례 ──
for (x, fc, ec, t) in ((2.0, OCH_L, OCH, "이 저장소의 코드"), (24.0, PUR_L, PUR, "사용자 자료"), (42.0, BG, EDGE, "공개 프로그램")):
    ax.add_patch(FancyBboxPatch((x, 0.75), 3.0, 1.4, boxstyle="round,pad=0,rounding_size=0.3", fc=fc, ec=ec, lw=0.9)); TEXT.append(ax.text(x + 3.8, 1.4, t, fontsize=FS, color=INK2, ha="left", va="center"))
for (x, ls, t) in ((62.0, "-", "기본 흐름"), (78.0, (0, (4, 2.2)), "어긋난 장면만")):
    ax.plot([x, x + 4], [1.45, 1.45], color=EDGE, lw=1.1, ls=ls); TEXT.append(ax.text(x + 4.8, 1.4, t, fontsize=FS, color=INK2, ha="left", va="center"))

# ── 점검: 글자 겹침, 상자 밖 글자, 화살과 겹친 글자 ──
fig.canvas.draw(); rd = fig.canvas.get_renderer(); inv = ax.transData.inverted()
BB = [(t.get_text()[:20], t.get_window_extent(rd).transformed(inv)) for t in TEXT]
print("글자 겹침", [(a[0], b[0]) for i, a in enumerate(BB) for b in BB[i + 1:] if a[1].x0 < b[1].x1 and b[1].x0 < a[1].x1 and a[1].y0 < b[1].y1 and b[1].y0 < a[1].y1])
print("상자보다 넓은 글자", [t for (t, b) in BB for v in BOX.values() if v[0] < (b.x0 + b.x1) / 2 < v[2] and v[1] < (b.y0 + b.y1) / 2 < v[3] and (b.x0 < v[0] + 0.5 or b.x1 > v[2] - 0.5)])
SEG = [(min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]), f[3]) for f in FLOW for p, q in zip(f[0][:-1], f[0][1:])]
print("화살과 겹친 글자", [(t, s[:4]) for (t, b) in BB for s in SEG if b.x0 < s[2] + 0.1 and s[0] - 0.1 < b.x1 and b.y0 < s[3] + 0.1 and s[1] - 0.1 < b.y1 and s[4] != t])
SHS_TARGET = "paper"; SF_OPTS = {"target": "paper", "keep": []}
SF = os.path.expanduser(os.path.join("~", ".claude", "skills", "mechanical-pen", "figures", "scripts", "schematic_finish.py"))
if os.path.exists(SF): exec(open(SF, encoding="utf-8").read())   # mechanical-pen이 설치돼 있으면 마감 진단도 돈다
fig.savefig(OUT, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06); print("저장", OUT)
