"""Generate detailed, editable draw.io and PNG execution routes for Simple3D.

The shown path is the MiniShift capsule baseline: FPFH/MSND, LFSA, 4096
feature centers, 1024 smoothing centers, 5% coreset, and top-80 object score.
No detector code or experiment result is modified by this script.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parents[1] / "markdown" / "images" / "simple3d_flow"
FONT_PATH = Path("C:/Windows/Fonts/malgun.ttf")
WIDTH = 1600
MAIN_X, MAIN_W, SIDE_X, SIDE_W = 64, 870, 1035, 495
BOX_H, FIRST_Y, GAP = 113, 195, 182
INK, MUTED, LINE = "#203142", "#536677", "#5A6D80"
PALETTE = {
    "point": ("#EAF3FC", "#427DA8"),
    "feature": ("#E7F5EC", "#438A64"),
    "memory": ("#FFF0D9", "#B57927"),
    "score": ("#F8E9F5", "#A5649B"),
    "metric": ("#EDF0F3", "#6C7885"),
}


@dataclass(frozen=True)
class State:
    key: str
    title: str
    detail: str
    kind: str
    row: int
    side: bool = False

    @property
    def x(self) -> int:
        return SIDE_X if self.side else MAIN_X

    @property
    def y(self) -> int:
        return FIRST_Y + self.row * GAP

    @property
    def w(self) -> int:
        return SIDE_W if self.side else MAIN_W


@dataclass(frozen=True)
class Transition:
    source: str
    target: str
    operation: str
    side: bool = False


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size)


def add_cell(root: ET.Element, key: str, value: str, style: str,
             x: int, y: int, w: int, h: int) -> None:
    cell = ET.SubElement(root, "mxCell", {"id": key, "value": value,
                         "style": style, "vertex": "1", "parent": "1"})
    ET.SubElement(cell, "mxGeometry", {"x": str(x), "y": str(y),
                  "width": str(w), "height": str(h), "as": "geometry"})


def build_training():
    states = [
        State("normal", "1  정상 학습 점군", "정상 샘플마다 XYZ 좌표 N×3 입력", "point", 0),
        State("valid", "2  유효 점 좌표", "필요한 데이터셋은 0 패딩 제거 → N′×3", "point", 1),
        State("fpfh", "3  점별 기하 특징", "각 점의 FPFH/MSND 특징 → N′×132", "feature", 2),
        State("center", "4  특징 집계 중심점", "좌표에서 FPS로 4,096점 선택 → 4,096×3", "point", 3),
        State("local", "5  중심점별 지역 특징", "각 중심점 주변 128점의 FPFH 평균 → 4,096×132", "feature", 4),
        State("pool", "6  정상 특징 풀", "모든 정상 샘플의 지역 특징 연결 → M×132", "feature", 5),
        State("selected", "7  대표 특징 인덱스", "임시 투영 공간에서 farthest-first로 5% 선택", "memory", 6),
        State("bank", "8  정상 메모리뱅크", "선택 인덱스로 원래 132차원 특징만 보관", "memory", 7),
    ]
    edges = [
        Transition("normal", "valid", "데이터 로딩·전처리"),
        Transition("valid", "fpfh", "법선 추정 → FPFH 40·80·120"),
        Transition("fpfh", "center", "좌표 기반 FPS 4,096"),
        Transition("center", "local", "kNN 128 → LFSA 평균"),
        Transition("local", "pool", "정상 샘플마다 반복·연결"),
        Transition("pool", "selected", "희소 무작위 투영 → coreset 5%"),
        Transition("selected", "bank", "원본 특징에 인덱스 적용"),
    ]
    notes = [
        "N′: 전처리 후 점 수. M = 정상 샘플 수 × 4,096.",
        "임시 투영값은 대표 인덱스를 고를 때만 씀; 뱅크 특징을 128차원으로 저장하지 않음.",
        "공식 MSND=2 코드는 40·80·120을 계산하되 80 특징을 중복 결합해 132차원임.",
        "이 ‘학습’에는 역전파·가중치 갱신이나 실제 결함 마스크 사용이 없음.",
    ]
    return states, edges, notes


def build_evaluation():
    states = [
        State("query", "1  테스트 점군", "정상 또는 결함 샘플의 XYZ 좌표 N×3", "point", 0),
        State("valid", "2  유효 점 좌표", "학습과 동일한 데이터 전처리 → N′×3", "point", 1),
        State("fpfh", "3  점별 기하 특징", "같은 법선·FPFH/MSND 계산 → N′×132", "feature", 2),
        State("local", "4  테스트 지역 특징", "FPS 4,096점 + 주변 128점 LFSA → 4,096×132", "feature", 3),
        State("center_score", "5  중심점 이상 점수", "각 특징의 가장 가까운 정상 특징까지 거리 → 4,096개", "score", 4),
        State("dense1", "6  전체 점의 1차 점수", "가까운 중심점 3개 점수의 거리 가중 보간 → N′개", "score", 5),
        State("smooth", "7  평활화 중심점 점수", "원본 점 FPS 1,024개 → 각 주변 12개 점수 평균", "score", 6),
        State("map", "8  최종 포인트 이상 맵", "평활화 1,024점에서 전체 점으로 3-NN 재보간", "score", 7),
        State("object", "9  물체 이상 점수", "MiniShift: 최종 점수 중 높은 80개 평균", "score", 8),
        State("metric", "10  성능 지표", "물체 AUROC · 포인트 AUROC", "metric", 9),
        State("bank", "정상 메모리뱅크", "학습에서 만든 5% 원본 특징", "memory", 4, True),
        State("gt", "정답 라벨·마스크", "탐지 입력 아님; 지표 계산에만 사용", "metric", 9, True),
    ]
    edges = [
        Transition("query", "valid", "데이터 로딩·전처리"),
        Transition("valid", "fpfh", "법선 추정 → FPFH 40·80·120"),
        Transition("fpfh", "local", "FPS 4,096 → kNN 128 → LFSA"),
        Transition("local", "center_score", "모든 뱅크 특징과 거리 → 최솟값"),
        Transition("bank", "center_score", "정상 기준", True),
        Transition("center_score", "dense1", "3-NN 거리 가중 보간"),
        Transition("dense1", "smooth", "FPS 1,024 → 12-NN 평균"),
        Transition("smooth", "map", "3-NN 2차 보간"),
        Transition("map", "object", "높은 80개 점수 평균"),
        Transition("object", "metric", "예측 점수와 정답 비교"),
        Transition("gt", "metric", "평가용", True),
    ]
    notes = [
        "이상 점수가 클수록 정상 메모리뱅크의 특징과 멀다는 뜻임.",
        "1차·2차 보간은 모두 가까운 중심점 3개의 거리 가중 점수로 전체 점을 채움.",
        "정답 마스크는 이상 맵 생성에 쓰지 않음; AUROC는 여러 샘플의 점수·정답을 모아 계산.",
        "이 경로는 MiniShift 기준. 데이터셋에 따라 평활화·물체 점수 방식은 다름.",
    ]
    return states, edges, notes


def render(name: str, heading: str, subtitle: str, states: list[State],
           edges: list[Transition], notes: list[str]) -> None:
    height = max(s.y + BOX_H for s in states) + 320
    png, drawio = OUT / f"{name}.png", OUT / f"{name}.drawio"
    img = Image.new("RGB", (WIDTH, height), "#FFFFFF")
    d = ImageDraw.Draw(img)
    d.text((MAIN_X, 38), heading, font=font(42), fill=INK)
    d.text((MAIN_X, 101), subtitle, font=font(22), fill=MUTED)
    d.line((MAIN_X, 149, WIDTH - MAIN_X, 149), fill="#D8E0E7", width=2)
    lookup = {s.key: s for s in states}

    root_file = ET.Element("mxfile", {"host": "app.diagrams.net", "agent": "Codex",
                                      "version": "24.7.17", "type": "device"})
    page = ET.SubElement(root_file, "diagram", {"id": name, "name": heading})
    model = ET.SubElement(page, "mxGraphModel", {"dx": str(WIDTH), "dy": str(height),
        "grid": "1", "gridSize": "10", "guides": "1", "tooltips": "1",
        "connect": "1", "arrows": "1", "fold": "1", "page": "1",
        "pageScale": "1", "pageWidth": str(WIDTH), "pageHeight": str(height),
        "math": "0", "shadow": "0"})
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})
    add_cell(root, "heading", escape(heading),
             "text;html=1;align=left;fillColor=none;strokeColor=none;"
             "fontSize=42;fontStyle=1;fontColor=#203142;", MAIN_X, 32, 1450, 65)
    add_cell(root, "subtitle", escape(subtitle),
             "text;html=1;align=left;fillColor=none;strokeColor=none;"
             "fontSize=22;fontColor=#536677;", MAIN_X, 101, 1450, 40)

    for i, s in enumerate(states):
        fill, stroke = PALETTE[s.kind]
        x, y, w = s.x, s.y, s.w
        d.rounded_rectangle((x, y, x + w, y + BOX_H), radius=17,
                            fill=fill, outline=stroke, width=3)
        d.text((x + 22, y + 18), s.title, font=font(27 if not s.side else 23), fill=INK)
        d.text((x + 22, y + 69), s.detail, font=font(20 if not s.side else 18), fill=MUTED)
        value = (f'<b>{escape(s.title)}</b><br><font style="font-size:18px;color:#536677">'
                 f'{escape(s.detail)}</font>')
        style = ("rounded=1;arcSize=15;whiteSpace=wrap;html=1;align=left;"
                 "verticalAlign=middle;spacingLeft=20;fontSize=27;"
                 f"fillColor={fill};strokeColor={stroke};strokeWidth=2;"
                 "fontColor=#203142;")
        add_cell(root, s.key, value, style, x, y, w, BOX_H)

    for i, e in enumerate(edges):
        a, b = lookup[e.source], lookup[e.target]
        if e.side:
            x1, x2 = a.x, b.x + b.w
            cy = b.y + BOX_H / 2
            d.line((x1 - 10, cy, x2 + 8, cy), fill=LINE, width=2)
            d.polygon([(x2 + 1, cy - 5), (x2 + 1, cy + 5), (x2 - 8, cy)], fill=LINE)
            style = ("edgeStyle=orthogonalEdgeStyle;endArrow=block;endFill=1;"
                     "strokeColor=#5A6D80;strokeWidth=1;exitX=0;exitY=0.5;"
                     "entryX=1;entryY=0.5;")
        else:
            cx = a.x + a.w / 2
            y1, y2 = a.y + BOX_H + 7, b.y - 12
            d.line((cx, y1, cx, y2), fill=LINE, width=2)
            d.polygon([(cx - 5, y2 - 3), (cx + 5, y2 - 3), (cx, y2 + 6)], fill=LINE)
            d.text((a.x + a.w + 31, (y1 + y2) / 2), e.operation,
                   font=font(20), fill=MUTED, anchor="lm")
            add_cell(root, f"operation_{i}", escape(e.operation),
                     "text;html=1;align=left;fillColor=none;strokeColor=none;"
                     "fontSize=20;fontColor=#536677;",
                     a.x + a.w + 30, a.y + BOX_H + 22, WIDTH - a.x - a.w - 65, 43)
            style = ("edgeStyle=orthogonalEdgeStyle;endArrow=block;endFill=1;"
                     "strokeColor=#5A6D80;strokeWidth=1;exitX=0.5;exitY=1;"
                     "entryX=0.5;entryY=0;")
        cell = ET.SubElement(root, "mxCell", {"id": f"edge_{i}", "style": style,
                             "edge": "1", "parent": "1", "source": e.source,
                             "target": e.target})
        ET.SubElement(cell, "mxGeometry", {"relative": "1", "as": "geometry"})

    foot = height - 225
    d.line((MAIN_X, foot - 22, WIDTH - MAIN_X, foot - 22), fill="#D8E0E7", width=2)
    d.text((MAIN_X, foot), "읽는 법: 상자=중간 데이터/점수 · 가는 화살표=그 사이의 연산", font=font(20), fill=INK)
    add_cell(root, "reading", "읽는 법: 상자=중간 데이터/점수 · 가는 화살표=그 사이의 연산",
             "text;html=1;align=left;fillColor=none;strokeColor=none;"
             "fontSize=20;fontColor=#203142;", MAIN_X, foot, 1450, 35)
    for i, note in enumerate(notes):
        y = foot + 39 + i * 35
        d.text((MAIN_X, y), f"• {note}", font=font(18), fill=MUTED)
        add_cell(root, f"note_{i}", escape(f"• {note}"),
                 "text;html=1;align=left;fillColor=none;strokeColor=none;"
                 "fontSize=18;fontColor=#536677;", MAIN_X, y, 1450, 31)
    img.save(png)
    ET.indent(root_file, space="  ")
    ET.ElementTree(root_file).write(drawio, encoding="utf-8", xml_declaration=True)
    print(png)
    print(drawio)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    training = build_training()
    evaluation = build_evaluation()
    render("Simple3D_training_detailed", "Simple3D 학습 단계 — 상세 실행 루트",
           "정상 점군 → FPFH → 지역 특징 → 대표 특징 선택 → 정상 메모리뱅크", *training)
    render("Simple3D_evaluation_detailed", "Simple3D 평가 단계 — 상세 실행 루트",
           "테스트 점군 → 정상 특징과 거리 비교 → 포인트 이상 맵·물체 점수 → AUROC", *evaluation)


if __name__ == "__main__":
    main()
