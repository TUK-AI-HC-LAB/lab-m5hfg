"""Render the editable W50 MiniShift comparison figure from its raw CSV.

The paper's 12-category scores and the three local ports are separate panels.
Local inference times have different measurement scopes and are not ranked.
"""

from __future__ import annotations

import csv
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw

from generate_simple3d_optimization_map import (
    BG, FPFH, FPFH_LIGHT, FPS, INK, LINE, MUTED, ORANGE, ORANGE_LIGHT,
    OUT, WHITE, box, label,
)


HERE = Path(__file__).resolve().parent
RAW = HERE / "results/minishift_fp_pm_r3dad_comparison_20261211/overall_comparison.csv"
PNG = OUT / "W50_MiniShift_three_method_comparison.png"
DRAWIO = OUT / "W50_MiniShift_three_method_comparison.drawio"
W, H = 1800, 1260
TEAL = FPFH
BLUE = FPS
PAPER = [
    ("PatchCore-FP", 65.1, 53.7),
    ("PatchCore-PM", 55.9, 54.1),
    ("R3D-AD", 53.6, 49.8),
    ("Simple3D", 68.6, 66.2),
]


def load() -> dict[str, dict[str, str]]:
    with RAW.open(newline="", encoding="utf-8") as stream:
        rows = {row["method"]: row for row in csv.DictReader(stream)}
    assert set(rows) == {"PatchCore-FP", "PatchCore-PM", "R3D-AD (cdist)"}
    assert all(int(row["categories"]) == 12 for row in rows.values())
    return rows


def page_root() -> tuple[ET.Element, ET.Element]:
    mx = ET.Element("mxfile", {"host": "app.diagrams.net", "agent": "Codex",
                               "version": "24.7.17", "type": "device"})
    page = ET.SubElement(mx, "diagram", {"id": "w50-minishift-three-local",
                                         "name": "MiniShift 논문·로컬 12범주 비교"})
    model = ET.SubElement(page, "mxGraphModel", {"dx": str(W), "dy": str(H),
        "grid": "1", "gridSize": "10", "page": "1", "pageWidth": str(W),
        "pageHeight": str(H), "pageScale": "1", "connect": "1", "arrows": "1"})
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})
    return mx, root


def bar(d: ImageDraw.ImageDraw, root: ET.Element, ident: str,
        x: int, y: int, value: float, scale: int, color: str,
        number_x: int, fontsize: int = 17) -> None:
    box(d, root, ident, x, y, max(3, round(scale * value / 100)), 22,
        color, color, 5)
    label(d, root, ident + "-number", f"{value:.2f}", number_x, y - 3,
          100, fontsize, color)


def main() -> None:
    rows = load()
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    mx, root = page_root()

    label(d, root, "title", "MiniShift: 논문 정확도와 이 PC의 12범주 실측 비교",
          50, 28, 1700, 40, INK, True)
    label(d, root, "subtitle", "위: 논문 Table 2 · 아래: 동일 8,192점 인덱스로 실행한 로컬 포트 · GLFM 제외",
          52, 91, 1680, 20, MUTED)

    # Same two-card, soft-background composition as the supplied reference.
    box(d, root, "paper-panel", 50, 150, 1160, 526, WHITE, "#C8D6E4", 18)
    label(d, root, "paper-heading", "① 논문 Table 2 · MiniShift 12범주 전체",
          82, 175, 1050, 26, INK, True)
    box(d, root, "paper-legend-object", 83, 226, 27, 18, BLUE, BLUE, 4)
    label(d, root, "paper-legend-object-text", "물체 AUROC (%)", 120, 225, 230, 18, INK)
    box(d, root, "paper-legend-point", 378, 226, 27, 18, TEAL, TEAL, 4)
    label(d, root, "paper-legend-point-text", "포인트 AUROC (%)", 415, 225, 240, 18, INK)
    label(d, root, "paper-unit", "막대 길이: 0~100%", 890, 225, 250, 17, MUTED)
    for i, (name, obj, point) in enumerate(PAPER):
        y = 280 + 96 * i
        if name == "Simple3D":
            box(d, root, "paper-simple3d-highlight", 75, y - 15, 1110, 82,
                FPFH_LIGHT, TEAL, 10)
        label(d, root, f"paper-method-{i}", name, 86, y + 18, 240, 20, INK, True)
        bar(d, root, f"paper-object-{i}", 332, y, obj, 740, BLUE, 1090)
        bar(d, root, f"paper-point-{i}", 332, y + 37, point, 740, TEAL, 1090)

    box(d, root, "speed-panel", 1240, 150, 510, 526, WHITE, "#D4CFB7", 18)
    label(d, root, "speed-heading", "② 로컬 시간은 같은 잣대인가?",
          1272, 175, 460, 25, INK, True)
    box(d, root, "speed-warning", 1280, 260, 430, 132,
        ORANGE_LIGHT, ORANGE, 14)
    label(d, root, "speed-warning-line1", "직접 속도 순위 비교 불가",
          1304, 279, 390, 22, ORANGE, True)
    label(d, root, "speed-warning-line2", "FP·PM: predict만 측정",
          1304, 321, 390, 18, INK)
    label(d, root, "speed-warning-line3", "R3D-AD: 복원 + 두 점수 평가",
          1304, 354, 390, 18, INK)
    label(d, root, "speed-note-1", "동일 12범주·샘플 수라도 측정 구간이",
          1280, 434, 435, 17, MUTED)
    label(d, root, "speed-note-2", "다르면 ms/샘플을 나란히 순위화할 수 없음",
          1280, 464, 435, 17, MUTED)
    label(d, root, "speed-note-3", "논문에는 동일 조건 속도 비교값 없음",
          1280, 533, 435, 17, MUTED)

    label(d, root, "divider", "비교 범위가 바뀜 ↓  논문 전체 범주 → 로컬 12범주 포트",
          51, 693, 1700, 18, MUTED)
    box(d, root, "local-panel", 50, 736, 1700, 440, WHITE, "#C8D6E4", 18)
    label(d, root, "local-heading", "③ 이 PC에서 실행한 3방법 · MiniShift 12범주",
          82, 760, 1590, 27, INK, True)
    box(d, root, "local-legend-object", 83, 813, 27, 18, BLUE, BLUE, 4)
    label(d, root, "local-legend-object-text", "물체 AUROC (%)", 120, 811, 220, 18, INK)
    box(d, root, "local-legend-point", 356, 813, 27, 18, TEAL, TEAL, 4)
    label(d, root, "local-legend-point-text", "포인트 AUROC (%)", 393, 811, 240, 18, INK)
    label(d, root, "local-bar-unit", "막대 길이: 0~100%", 870, 811, 240, 17, MUTED)
    label(d, root, "local-time-heading", "측정 시간 (ms/샘플)",
          1390, 811, 330, 17, MUTED)

    for i, key in enumerate(("PatchCore-FP", "PatchCore-PM", "R3D-AD (cdist)")):
        row = rows[key]
        obj = float(row["image_auroc_pct"])
        point = float(row["point_auroc_pct"])
        time = float(row["mean_time_ms_per_sample"])
        y = 864 + i * 96
        label(d, root, f"local-method-{i}", key, 84, y + 16, 250, 20, INK, True)
        bar(d, root, f"local-object-{i}", 355, y, obj, 725, BLUE, 1110)
        bar(d, root, f"local-point-{i}", 355, y + 37, point, 725, TEAL, 1110)
        box(d, root, f"time-card-{i}", 1372, y - 4, 320, 72,
            ORANGE_LIGHT if i == 2 else FPFH_LIGHT,
            ORANGE if i == 2 else TEAL, 10)
        label(d, root, f"time-{i}", f"{time:.1f} ms/샘플",
              1395, y + 10, 260, 21, ORANGE if i == 2 else TEAL, True)
        label(d, root, f"time-scope-{i}",
              "복원 + 두 점수 평가" if i == 2 else "predict만",
              1395, y + 40, 260, 15, MUTED)

    label(d, root, "local-caveat", "같은 데이터지만 논문 baseline 세부 설정과 동일 재현은 아님. Simple3D 로컬 50만 점 capsule 실험은 별도 범위이므로 이 표에 넣지 않음.",
          82, 1140, 1590, 16, MUTED)
    label(d, root, "footer-1", "원시 수치: method12/source/results/minishift_fp_pm_r3dad_comparison_20261211/overall_comparison.csv",
          52, 1200, 1690, 17, MUTED)
    label(d, root, "footer-2", "설명: method12/markdown/W50_MiniShift_3_methods_local_comparison.md · 막대는 AUROC 비율, 시간은 각 코드의 측정 범위",
          52, 1227, 1690, 16, MUTED)

    OUT.mkdir(parents=True, exist_ok=True)
    im.save(PNG)
    ET.indent(mx, space="  ")
    ET.ElementTree(mx).write(DRAWIO, encoding="utf-8", xml_declaration=True)
    print(PNG)
    print(DRAWIO)


if __name__ == "__main__":
    main()
