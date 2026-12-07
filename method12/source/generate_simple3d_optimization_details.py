"""Create two editable Simple3D optimization explainer diagrams (STEP, FPS)."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw

from generate_simple3d_optimization_map import (
    BG, FPFH, FPFH_LIGHT, FPS, FPS_LIGHT, INK, LINE, MUTED,
    ORANGE, ORANGE_LIGHT, OUT, WHITE, box, cell, label,
)


W, H = 1680, 1120


def canvas(page_id: str, page_name: str) -> tuple[Image.Image, ImageDraw.ImageDraw, ET.Element, ET.Element]:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    mx = ET.Element("mxfile", {"host": "app.diagrams.net", "agent": "Codex",
                               "version": "24.7.17", "type": "device"})
    page = ET.SubElement(mx, "diagram", {"id": page_id, "name": page_name})
    model = ET.SubElement(page, "mxGraphModel", {"dx": str(W), "dy": str(H),
        "grid": "1", "gridSize": "10", "page": "1", "pageWidth": str(W),
        "pageHeight": str(H), "pageScale": "1", "connect": "1", "arrows": "1"})
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})
    return im, d, mx, root


def dot(d: ImageDraw.ImageDraw, root: ET.Element, id_: str,
        x: int, y: int, r: int, fill: str) -> None:
    d.ellipse((x-r, y-r, x+r, y+r), fill=fill)
    cell(root, id_, x-r, y-r, r*2, r*2,
         f"ellipse;fillColor={fill};strokeColor={fill};strokeWidth=1;")


def connector(d: ImageDraw.ImageDraw, root: ET.Element, id_: str,
              x1: int, y1: int, x2: int, y2: int, color: str = LINE) -> None:
    d.line((x1, y1, x2, y2), fill=color, width=3)
    if x1 == x2:
        d.polygon([(x2, y2), (x2-7, y2-12), (x2+7, y2-12)], fill=color)
    else:
        d.polygon([(x2, y2), (x2-12, y2-7), (x2-12, y2+7)], fill=color)
    edge = ET.SubElement(root, "mxCell", {"id": id_, "value": "", "edge": "1",
        "parent": "1", "style": "endArrow=block;endFill=1;"
        f"strokeColor={color};strokeWidth=2;"})
    geom = ET.SubElement(edge, "mxGeometry", {"relative": "1", "as": "geometry"})
    ET.SubElement(geom, "mxPoint", {"x": str(x1), "y": str(y1), "as": "sourcePoint"})
    ET.SubElement(geom, "mxPoint", {"x": str(x2), "y": str(y2), "as": "targetPoint"})


def save(im: Image.Image, mx: ET.Element, stem: str) -> None:
    png = OUT / f"{stem}.png"
    drawio = OUT / f"{stem}.drawio"
    im.save(png)
    ET.indent(mx, space="  ")
    ET.ElementTree(mx).write(drawio, encoding="utf-8", xml_declaration=True)
    print(png)
    print(drawio)


def point_cluster(d: ImageDraw.ImageDraw, root: ET.Element, prefix: str,
                  x: int, y: int, color: str, count: int = 12) -> None:
    for i in range(count):
        px = x + (i % 4)*32 + ((i//4) % 2)*9
        py = y + (i // 4)*27
        dot(d, root, f"{prefix}-{i}", px, py, 5, color)


def draw_step() -> None:
    im, d, mx, root = canvas("simple3d-step-detail", "STEP Morton AABB 상세")
    label(d, root, "title", "FPFH의 120-NN: STEP 안에서 Morton·AABB가 바꾸는 것",
          50, 27, 1580, 37, INK, True)
    label(d, root, "subtitle", "대상은 점마다 가까운 120점을 찾는 계산 · 특징 벡터나 최종 거리 공식 자체를 바꾸는 그림이 아님",
          50, 83, 1580, 20, MUTED)

    box(d, root, "pipeline", 50, 145, 1580, 154, WHITE, "#C8D6E4", 16)
    label(d, root, "pipeline-head", "FPFH 입력과 출력", 74, 159, 350, 23, INK, True)
    steps = [
        ("질의점 q + 점군 XYZ", 82, 245),
        ("각각 40·80·120-NN 계산", 400, 350),
        ("FPFH 40|80|80|120 연결", 826, 365),
        ("점별 132차원", 1270, 310),
    ]
    for i, (name, x, width) in enumerate(steps):
        fill = FPFH_LIGHT if i in (1, 2) else FPS_LIGHT
        stroke = FPFH if i in (1, 2) else FPS
        box(d, root, f"pipe-{i}", x, 207, width, 62, fill, stroke, 9)
        label(d, root, f"pipe-t-{i}", name, x+15, 224, width-22,
              18, INK, True)
        if i:
            prevx = steps[i-1][1] + steps[i-1][2]
            connector(d, root, f"pipe-edge-{i}", prevx+6, 238, x-8, 238)
    label(d, root, "pipeline-note", "이번 실험에서는 120-NN 호출만 STEP으로 교체. 40·80-NN은 그대로 두고 80 특징은 연결할 때 한 번 더 사용함.",
          75, 278, 1490, 16, MUTED)

    labels = [
        ("1", "M · 점 묶음을 만드는 법", "기존: Lloyd 50회", "변경: Morton 순서 → 512묶음",
         "M은 STEP의 인덱스를 만드는 방법만 변경", 50),
        ("2", "A · 묶음의 경계를 표시", "기존: 구로 묶음을 감쌈", "변경: AABB 상자로 감쌈",
         "이번 실험의 A는 M·STEP과 함께 적용", 595),
        ("3", "STEP · 살펴볼 묶음 선택", "질의점 q와 묶음 경계 비교", "가능성 없는 묶음 건너뜀",
         "남은 후보는 실제 좌표 거리를 확인해 120-NN 선택", 1140),
    ]
    for i, (num, head, before, after, note, x) in enumerate(labels):
        y = 360
        box(d, root, f"detail-card-{i}", x, y, 490, 444, WHITE, "#C9D7E5", 16)
        box(d, root, f"detail-badge-{i}", x+20, y+19, 44, 44, FPFH, FPFH, 8)
        label(d, root, f"detail-num-{i}", num, x+33, y+23, 22, 22, WHITE, True)
        label(d, root, f"detail-head-{i}", head, x+77, y+21, 395, 23, INK, True)
        if i==0:
            for g, xx in enumerate((x+54, x+201, x+348)):
                box(d, root, f"group-{g}", xx-19, y+104, 122, 113,
                    [FPFH_LIGHT, FPS_LIGHT, ORANGE_LIGHT][g],
                    [FPFH, FPS, ORANGE][g], 13)
                point_cluster(d, root, f"group-dot-{g}", xx, y+127,
                              [FPFH, FPS, ORANGE][g], 9)
            label(d, root, "m-icon", "좌표가 비슷한 점을 순서대로 묶음", x+35, y+235, 415, 18, MUTED)
        elif i==1:
            for j, xx in enumerate((x+66, x+288)):
                if j==0:
                    d.ellipse((xx-24,y+110,xx+130,y+230),outline=FPFH,width=3)
                    cell(root,"sphere-outline",xx-24,y+110,154,120,
                         f"ellipse;fillColor=none;strokeColor={FPFH};strokeWidth=2;")
                else:
                    box(d, root, "aabb-outline", xx-24, y+110, 156, 120,
                        WHITE, ORANGE, 2)
                point_cluster(d, root, f"bound-dot-{j}", xx, y+137,
                              FPFH if j==0 else ORANGE, 9)
            label(d, root, "a-icon", "묶음의 바깥 범위를 검사하는 모양", x+35, y+235, 425, 18, MUTED)
        else:
            for g, xx in enumerate((x+34, x+181, x+328)):
                color = FPFH if g==0 else LINE
                box(d, root, f"search-group-{g}", xx, y+112, 117, 109,
                    FPFH_LIGHT if g==0 else WHITE, color, 13)
                point_cluster(d, root, f"search-dot-{g}", xx+19, y+137,
                              color, 9)
            label(d, root, "search-icon", "가까울 수 없는 묶음은 거리 계산 생략", x+24, y+235, 450, 18, MUTED)
        label(d, root, f"detail-before-{i}", before, x+27, y+293, 440, 18, INK)
        label(d, root, f"detail-after-{i}", after, x+27, y+329, 440, 18, FPFH, True)
        label(d, root, f"detail-note-{i}", note, x+27, y+384, 440, 16, MUTED)
        if i:
            connector(d, root, f"detail-edge-{i}", x-49, y+174, x-12, y+174)

    box(d, root, "unchanged", 50, 846, 1580, 185, WHITE, "#C8D6E4", 15)
    label(d, root, "unchanged-head", "여기까지 적용해도 바뀌지 않는 계산", 75, 863, 1300, 22, INK, True)
    unchanged = [
        ("FPFH 40·80-NN", 75, 380),
        ("LFSA 지역 특징용 128-NN", 478, 499),
        ("평활화 주변 점수용 12-NN", 1000, 540),
    ]
    for i,(value,x,width) in enumerate(unchanged):
        box(d,root,f"unchanged-{i}",x,916,width,71,FPFH_LIGHT,FPFH,9)
        label(d,root,f"unchanged-t-{i}",value,x+18,936,width-25,19,INK,True)
    label(d, root, "footer", "주의: M은 Morton 거리로 k-NN을 대신하지 않음. A는 독립 조건으로 측정되지 않았음.",
          50, 1062, 1580, 18, MUTED)
    save(im, mx, "Simple3D_STEP_Morton_AABB_detail")


def draw_fps() -> None:
    im, d, mx, root = canvas("simple3d-fps-detail", "P C K FPS 상세")
    label(d, root, "title", "FPS 호출 두 곳: P·C·K는 무엇을 어떻게 바꾸나",
          50, 27, 1580, 38, INK, True)
    label(d, root, "subtitle", "특징용 4,096점 FPS는 학습·평가에 모두 있음 · 평활화용 1,024점 FPS는 평가에만 있음",
          50, 83, 1580, 20, MUTED)

    box(d, root, "flow", 50, 145, 1580, 171, WHITE, "#C8D6E4", 16)
    flow = [
        ("원본 점군",75,185,FPS_LIGHT,FPS),
        ("특징용 FPS 4,096",324,300,FPS_LIGHT,FPS),
        ("지역 특징·점수",704,280,WHITE,LINE),
        ("평활화용 FPS 1,024",1063,320,ORANGE_LIGHT,ORANGE),
        ("최종 맵",1441,160,ORANGE_LIGHT,ORANGE),
    ]
    for i,(name,x,width,fill,stroke) in enumerate(flow):
        box(d,root,f"flow-{i}",x,185,width,70,fill,stroke,10)
        label(d,root,f"flow-t-{i}",name,x+17,205,width-25,20,INK,True)
        if i:
            prevx=flow[i-1][1]+flow[i-1][2]
            connector(d,root,f"flow-edge-{i}",prevx+7,220,x-10,220)
    label(d,root,"p-tag","P · K",421,267,180,20,FPS,True)
    label(d,root,"c-tag","C · K (C가 꺼졌을 때)",1113,267,345,20,ORANGE,True)

    cards = [
        ("P · 4,096점 선택 방식 변경", "기존: 원본 모든 점에서 FPS 4,096개",
         "변경: 시드 42로 25% 후보 추림", "후보 안에서 FPS 2,048개", "남은 후보에서 무작위 2,048개 추가",
         FPS, FPS_LIGHT, 50),
        ("C · 1,024점 FPS 호출 제거", "기존: 평가 시 원본 전체에서 새 FPS",
         "변경: 특징용 4,096점 결과 재사용", "그중 앞 1,024점만 평활화 중심", "P가 4,096점을 바꾸면 C의 입력도 바뀜",
         ORANGE, ORANGE_LIGHT, 595),
        ("K · FPS의 거리 갱신 생략", "기존: 매 반복에 점별 거리 갱신",
         "변경: 공간상 128점씩 묶어 관리", "다음 선택을 못 바꿀 묶음은 건너뜀", "같은 조건의 FPS 선택 인덱스 일치 검사함",
         FPS, FPS_LIGHT, 1140),
    ]
    for i,(head,old,new,mid,note,color,light,x) in enumerate(cards):
        y=365
        box(d,root,f"card-{i}",x,y,490,490,WHITE,"#C9D7E5",16)
        box(d,root,f"badge-{i}",x+20,y+19,44,44,color,color,8)
        label(d,root,f"num-{i}",str(i+1),x+33,y+23,22,22,WHITE,True)
        label(d,root,f"head-{i}",head,x+77,y+22,400,22,INK,True)
        # A miniature point-cloud drawing makes the change visible without a table.
        for j in range(24):
            xx=x+54+(j%8)*48
            yy=y+108+(j//8)*44
            if i==0:
                fill=FPS if j in (1,5,12,15,20,23) else LINE
            elif i==1:
                fill=ORANGE if j<8 else LINE
            else:
                fill=FPS if j//8==1 else LINE
            dot(d,root,f"pts-{i}-{j}",xx,yy,7 if fill in (FPS,ORANGE) else 4,fill)
        label(d,root,f"old-{i}",old,x+28,y+282,440,18,MUTED)
        connector(d,root,f"down-{i}",x+45,y+318,x+45,y+359,color)
        label(d,root,f"new-{i}",new,x+28,y+366,440,19,color,True)
        label(d,root,f"mid-{i}",mid,x+28,y+406,440,17,INK)
        label(d,root,f"note-{i}",note,x+28,y+451,440,16,MUTED)

    box(d,root,"relation",50,896,1580,146,WHITE,"#C8D6E4",15)
    label(d,root,"relation-head","조합해서 실행할 때의 관계",75,911,1500,22,INK,True)
    label(d,root,"relation-one","P → 특징용 4,096점의 위치·순서가 달라질 수 있음 → C가 재사용하는 앞 1,024점도 달라짐",
          76,952,1510,18,FPS)
    label(d,root,"relation-two","C 켬 → 평활화 FPS 호출 없음 → K는 그 호출에 적용할 자리가 없음 (특징용 FPS에는 계속 적용 가능)",
          76,987,1510,18,ORANGE)
    label(d,root,"footer","P·C는 중심점 분포를 바꿀 수 있음. K는 같은 FPS 조건에서 불필요한 갱신만 줄이는 실험임.",
          50,1064,1580,18,MUTED)
    save(im,mx,"Simple3D_P_C_K_FPS_detail")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    draw_step()
    draw_fps()


if __name__ == "__main__":
    main()
