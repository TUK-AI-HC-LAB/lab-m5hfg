"""Editable draw.io: local MiniShift 3-method accuracy vs local capsule experiment.

The two scopes are deliberately separated; no cross-method speed is inferred.
"""

from __future__ import annotations

import csv
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw

from generate_simple3d_optimization_map import (
    BG, FPFH, FPFH_LIGHT, FPS, FPS_LIGHT, INK, LINE, MUTED,
    ORANGE, ORANGE_LIGHT, OUT, WHITE, box, cell, label,
)


W, H = 1800, 1260
PNG = OUT / "Simple3D_MiniShift_comparison_draft.png"
DRAWIO = OUT / "Simple3D_MiniShift_comparison_draft.drawio"
RESULT_CSV = Path(__file__).resolve().parent / "results/minishift_fp_pm_r3dad_comparison_20261211/overall_comparison.csv"


def local_accuracy() -> list[tuple[str, float, float]]:
    with RESULT_CSV.open(newline="", encoding="utf-8") as stream:
        rows = {row["method"]: row for row in csv.DictReader(stream)}
    names = ("PatchCore-FP", "PatchCore-PM", "R3D-AD (cdist)")
    assert set(rows) == set(names) and all(int(rows[name]["categories"]) == 12 for name in names)
    return [(name, float(rows[name]["image_auroc_pct"]), float(rows[name]["point_auroc_pct"]))
            for name in names]


def connector(d: ImageDraw.ImageDraw, root: ET.Element, id_: str,
              x1: int, y: int, x2: int, color: str = LINE) -> None:
    d.line((x1, y, x2, y), fill=color, width=4)
    d.polygon([(x2, y), (x2-15, y-8), (x2-15, y+8)], fill=color)
    e = ET.SubElement(root, "mxCell", {"id": id_, "value": "", "edge": "1",
        "parent": "1", "style": f"endArrow=block;endFill=1;strokeColor={color};strokeWidth=2;"})
    geom = ET.SubElement(e, "mxGeometry", {"relative": "1", "as": "geometry"})
    ET.SubElement(geom, "mxPoint", {"x": str(x1), "y": str(y), "as": "sourcePoint"})
    ET.SubElement(geom, "mxPoint", {"x": str(x2), "y": str(y), "as": "targetPoint"})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    mx = ET.Element("mxfile", {"host": "app.diagrams.net", "agent": "Codex",
                               "version": "24.7.17", "type": "device"})
    page = ET.SubElement(mx, "diagram", {
        "id": "simple3d-minishift-comparison", "name": "MiniShift 비교 초안"})
    model = ET.SubElement(page, "mxGraphModel", {
        "dx": str(W), "dy": str(H), "grid": "1", "gridSize": "10",
        "page": "1", "pageWidth": str(W), "pageHeight": str(H),
        "pageScale": "1", "connect": "1", "arrows": "1"})
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})

    label(d, root, "title", "MiniShift: 로컬 기존 방법 정확도와 Simple3D 최적화", 50, 28, 1700, 40, INK, True)
    label(d, root, "subtitle", "위: 로컬 12범주·8,192점 포트 · 아래: 로컬 capsule 한 범주·50만 점 · 서로 직접 수치 비교하지 않음",
          50, 88, 1690, 21, MUTED)

    # Local 12-category ports: paired editable bars for the two AUROC metrics.
    box(d, root, "paper-panel", 50, 150, 1160, 680, WHITE, "#C8D6E4", 18)
    label(d, root, "paper-head", "① 이 PC의 PatchCore-FP·PM·R3D-AD · 12범주 평균",
          80, 171, 1090, 27, INK, True)
    box(d, root, "legend-o", 83, 230, 32, 22, FPS, FPS, 4)
    label(d, root, "legend-o-text", "물체 AUROC (%)", 125, 228, 240, 18, INK)
    box(d, root, "legend-p", 377, 230, 32, 22, FPFH, FPFH, 4)
    label(d, root, "legend-p-text", "포인트 AUROC (%)", 419, 228, 280, 18, INK)
    label(d, root, "scale", "막대 길이: 0~100%", 886, 231, 270, 17, MUTED)

    bar_x, scale = 335, 8.7
    for i, (name, object_auc, point_auc) in enumerate(local_accuracy()):
        y = 312 + i*150
        label(d, root, f"method-{i}", name, 85, y+21, 240, 20, INK, True)
        for metric, value, color, offset in (
            ("object", object_auc, FPS, 0), ("point", point_auc, FPFH, 38)):
            width = round(value*scale)
            box(d, root, f"bar-{metric}-{i}", bar_x, y+offset,
                width, 24, color, color, 4)
            label(d, root, f"value-{metric}-{i}", f"{value:.2f}",
                  bar_x+width+13, y+offset-2, 90, 18, color, True)

    label(d, root, "paper-caveat", "GLFM은 제외 · Simple3D의 동일 8,192점·12범주 로컬 값은 없음",
          82, 770, 1080, 17, MUTED)

    # Timing scopes of the three local ports differ.
    box(d, root, "speed-panel", 1240, 150, 510, 680, WHITE, "#D4CFB7", 18)
    label(d, root, "speed-head", "② 로컬 속도는 직접 비교 가능?", 1271, 172, 445, 27, INK, True)
    box(d, root, "speed-missing", 1282, 271, 425, 136, ORANGE_LIGHT, ORANGE, 16)
    label(d, root, "speed-dash", "—", 1451, 286, 100, 52, ORANGE, True)
    label(d, root, "speed-missing-text", "측정 범위가 달라 순위화 불가", 1303, 355, 391, 18, INK, True)
    label(d, root, "speed-note-1", "FP·PM: predict만 측정", 1280, 461, 445, 20, ORANGE, True)
    label(d, root, "speed-note-2", "R3D-AD: 복원과 두 점수 평가 포함", 1280, 509, 445, 18, MUTED)
    label(d, root, "speed-note-3", "세 방법과 Simple3D의 입력 점 수도", 1280, 604, 445, 18, MUTED)
    label(d, root, "speed-note-4", "같지 않아 속도를 직접 비교할 수 없음", 1280, 640, 445, 18, MUTED)

    # Distinct local experiment; no connecting performance arrow from the 12-category panel.
    label(d, root, "scope-break", "비교 범위가 바뀜 ↓  로컬 12범주·8,192점 ≠ 로컬 capsule 한 범주·50만 점",
          51, 841, 1650, 19, MUTED)
    box(d, root, "local-panel", 50, 883, 1700, 291, WHITE, "#C8D6E4", 18)
    label(d, root, "local-head", "③ 로컬 MiniShift capsule · 같은 데이터·장치에서 Simple3D 기준선과 수정본 비교",
          80, 901, 1620, 24, INK, True)

    for i, (name, time_ms, object_auc, point_auc, x, color, fill) in enumerate((
        ("GPU KD-tree 기준선", 2797.33, 91.250, 80.747, 82, ORANGE, ORANGE_LIGHT),
        ("STEP + M + A + P + C + K", 1210.14, 95.417, 81.352, 1030, FPFH, FPFH_LIGHT),
    )):
        box(d, root, f"local-card-{i}", x, 954, 667, 169, fill, color, 13)
        label(d, root, f"local-title-{i}", name, x+19, 969, 625, 21, INK, True)
        label(d, root, f"local-time-{i}", f"{time_ms:,.2f} ms/샘플", x+19, 1012, 600, 26, color, True)
        box(d, root, f"local-timebar-{i}", x+19, 1057,
            round(time_ms/2797.33*540), 18, color, color, 4)
        label(d, root, f"local-auroc-{i}",
              f"물체 / 포인트 AUROC: {object_auc:.3f} / {point_auc:.3f}%",
              x+19, 1084, 625, 17, INK)
    connector(d, root, "local-arrow", 762, 1040, 1014, LINE)
    label(d, root, "speed-delta", "추론 -56.7%", 816, 1000, 195, 18, FPFH, True)
    label(d, root, "footer", "위 3방법은 로컬 포트 12범주 · 아래 Simple3D는 capsule 단일 실행 · 서로 프로토콜이 달라 정확도·속도 우위 주장 불가",
          50, 1202, 1710, 18, MUTED)

    im.save(PNG)
    ET.indent(mx, space="  ")
    ET.ElementTree(mx).write(DRAWIO, encoding="utf-8", xml_declaration=True)
    print(PNG)
    print(DRAWIO)


if __name__ == "__main__":
    main()
