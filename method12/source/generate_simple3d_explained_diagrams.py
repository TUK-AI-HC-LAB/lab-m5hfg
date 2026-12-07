"""Generate editable, explanatory Simple3D training/evaluation flow diagrams.

The drawings describe the original MiniShift-Simple3D implementation, not
the locally modified GPU KD-tree / STEP / FlashFPS variants.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parents[1] / "markdown/images/simple3d_flow"
FONT = "C:/Windows/Fonts/malgun.ttf"
W, H = 1680, 1170
BG, WHITE, INK, MUTED = "#F2F6FB", "#FFFFFF", "#20344C", "#526A83"
XYZ, XYZ_LIGHT = "#2865A7", "#DDECFB"
FEAT, FEAT_LIGHT = "#348579", "#DEF3ED"
SCORE, SCORE_LIGHT = "#C17A2A", "#FFF0DC"
METRIC, METRIC_LIGHT = "#8453A6", "#F0E5F7"
LINE = "#8298AF"
CW, CH = 490, 274
POS = {
    1: (50, 145), 2: (595, 145), 3: (1140, 145),
    4: (1140, 465), 5: (595, 465), 6: (50, 465),
    7: (50, 785), 8: (595, 785), 9: (1140, 785),
}

TRAIN = [
    ("정상 점군만 입력", "정상 샘플 여러 개 · 점마다 XYZ 좌표", "결함/정답 마스크는 메모리뱅크 구성에 사용하지 않음", XYZ),
    ("표면 법선 추정", "각 점의 주변 좌표로 표면 방향 계산", "공식 코드: Open3D 법선 추정, 최대 이웃 10", XYZ),
    ("FPFH 세 번 계산", "40·80·120 이웃 설정을 각각 호출", "스케일마다 점별 33차원 특징", FEAT),
    ("점별 특징 연결", "40 | 80 | 80 | 120  →  132차원", "80 특징은 다시 계산하지 않고 한 번 더 연결", FEAT),
    ("중심점 4,096개 선택", "원본 XYZ 좌표에 FPS 적용", "특징값이 아니라 점의 공간 위치로 중심 선택", XYZ),
    ("지역 특징 4,096개", "중심마다 공간상 가까운 128점 선택", "128점의 132차원 FPFH를 평균해 지역 특징 생성", FEAT),
    ("정상 특징 합치기", "모든 정상 샘플의 지역 특징을 결합", "샘플마다 4,096개씩 쌓은 후보 벡터", FEAT),
    ("대표 벡터 5% 선택", "임시 랜덤 투영 → farthest-first", "투영 공간은 인덱스 선택에만 사용", SCORE),
    ("정상 메모리뱅크 저장", "선택 인덱스로 원본 132차원 특징 저장", "학습 = 신경망 가중치 갱신이 아님", SCORE),
]

EVAL = [
    ("테스트 점군 입력", "정상 또는 결함 점군의 XYZ 좌표", "정답 마스크는 탐지 계산에 넣지 않음", XYZ),
    ("동일한 특징 추출", "법선 → FPFH 40·80·120 개별 계산", "공식 코드대로 40 | 80 | 80 | 120 연결", FEAT),
    ("테스트 지역 특징", "XYZ로 FPS 4,096점 · 각 중심 128점 평균", "중심마다 132차원 특징 하나씩", FEAT),
    ("특징 거리로 이상 점수", "각 테스트 특징 ↔ 정상 메모리뱅크", "특징 공간에서 가장 가까운 정상 벡터까지 거리", SCORE),
    ("1차 점수 보간", "4,096개 중심 점수 → 원본 모든 점", "XYZ상 가까운 중심 3개 점수를 거리 제곱의 역수로 가중", XYZ),
    ("평활화 중심 1,024개", "원본 XYZ 전체에서 FPS를 다시 실행", "기존 4,096개의 앞부분을 재사용하지 않음", XYZ),
    ("주변 12개 점수 평균", "1,024개 중심마다 공간상 12개 점", "이 점들의 1차 보간 점수를 평균해 평활화", SCORE),
    ("2차 점수 보간", "1,024개 평활화 점수 → 원본 모든 점", "XYZ상 가까운 3개로 최종 포인트 이상 맵", XYZ),
    ("물체 점수·성능 평가", "최종 포인트 점수 상위 80개 평균 → 물체 점수", "정답 마스크/라벨은 AUROC 계산에만 사용", METRIC),
]


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size)


def shape(root: ET.Element, id_: str, x: int, y: int, w: int, h: int,
          style: str, value: str = "") -> None:
    item = ET.SubElement(root, "mxCell", {"id": id_, "value": value,
                         "style": style, "vertex": "1", "parent": "1"})
    ET.SubElement(item, "mxGeometry", {"x": str(x), "y": str(y),
                  "width": str(w), "height": str(h), "as": "geometry"})


def text(d: ImageDraw.ImageDraw, root: ET.Element, id_: str, value: str,
         x: int, y: int, w: int, size: int, color: str = INK,
         bold: bool = False) -> None:
    d.text((x, y), value, font=font(size), fill=color)
    shape(root, id_, x, y - 3, w, size + 16,
          "text;html=1;whiteSpace=wrap;align=left;verticalAlign=middle;"
          "strokeColor=none;fillColor=none;"
          f"fontSize={size};fontColor={color};" + ("fontStyle=1;" if bold else ""),
          value)


def box(d: ImageDraw.ImageDraw, root: ET.Element, id_: str,
        x: int, y: int, w: int, h: int, fill: str, stroke: str,
        radius: int = 12) -> None:
    d.rounded_rectangle((x, y, x+w, y+h), radius=radius,
                        fill=fill, outline=stroke, width=2)
    shape(root, id_, x, y, w, h,
          f"rounded=1;arcSize={radius};fillColor={fill};"
          f"strokeColor={stroke};strokeWidth=1;")


def circle(d: ImageDraw.ImageDraw, root: ET.Element, id_: str,
           x: int, y: int, r: int, fill: str) -> None:
    d.ellipse((x-r, y-r, x+r, y+r), fill=fill)
    shape(root, id_, x-r, y-r, r*2, r*2,
          f"ellipse;fillColor={fill};strokeColor={fill};")


def arrow(d: ImageDraw.ImageDraw, root: ET.Element, src: int, dst: int) -> None:
    x1, y1 = POS[src]
    x2, y2 = POS[dst]
    if y1 == y2:
        if x2 > x1:
            start, end = (x1+CW+5, y1+CH//2), (x2-10, y2+CH//2)
            head = [(end[0],end[1]),(end[0]-13,end[1]-7),(end[0]-13,end[1]+7)]
            exits = "exitX=1;exitY=0.5;entryX=0;entryY=0.5;"
        else:
            start, end = (x1-5, y1+CH//2), (x2+CW+10, y2+CH//2)
            head = [(end[0],end[1]),(end[0]+13,end[1]-7),(end[0]+13,end[1]+7)]
            exits = "exitX=0;exitY=0.5;entryX=1;entryY=0.5;"
    else:
        start, end = (x1+CW//2, y1+CH+5), (x2+CW//2, y2-10)
        head = [(end[0],end[1]),(end[0]-7,end[1]-13),(end[0]+7,end[1]-13)]
        exits = "exitX=0.5;exitY=1;entryX=0.5;entryY=0;"
    d.line((start, end), fill=LINE, width=4)
    d.polygon(head, fill=LINE)
    edge = ET.SubElement(root, "mxCell", {"id": f"edge-{src}-{dst}",
                         "value": "", "edge": "1", "parent": "1",
                         "source": f"card-{src}", "target": f"card-{dst}",
                         "style": "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;"
                                  "endArrow=block;endFill=1;strokeColor=#8298AF;"
                                  f"strokeWidth=2;{exits}"})
    ET.SubElement(edge, "mxGeometry", {"relative": "1", "as": "geometry"})


def pictogram(d: ImageDraw.ImageDraw, root: ET.Element, mode: str,
              n: int, x: int, y: int, color: str) -> None:
    """Small, editable icon group that communicates the data transformation."""
    px, py = x + 30, y + 80
    if (mode, n) in {("train",1),("eval",1)}:
        for j in range(3):
            box(d,root,f"{mode}-{n}-tile-{j}",px+j*112,py+10,88,72,XYZ_LIGHT,XYZ,8)
            for k in range(6):
                circle(d,root,f"{mode}-{n}-pt-{j}-{k}",px+18+j*112+(k%3)*21,
                       py+30+(k//3)*23,4,XYZ)
        text(d,root,f"{mode}-{n}-icon-label","좌표 데이터  (N × 3)",px,py+91,380,18,MUTED)
    elif mode == "train" and n == 2:
        for j in range(8):
            circle(d,root,f"{mode}-{n}-pt-{j}",px+35+(j%4)*34,py+26+(j//4)*34,5,XYZ)
        d.line((px+86,py+50,px+155,py+3),fill=SCORE,width=4)
        text(d,root,f"{mode}-{n}-icon-label","이웃 좌표 → 표면 방향",px+190,py+30,270,20,XYZ)
    elif (mode == "train" and n in (3,4)) or (mode == "eval" and n == 2):
        tags = ["40", "80", "120"] if n != 4 else ["40", "80", "80", "120"]
        for j, tag in enumerate(tags):
            xx = px+j*(84 if len(tags)==4 else 111)
            box(d,root,f"{mode}-{n}-tag-{j}",xx,py+18,70,57,FEAT_LIGHT,FEAT,8)
            text(d,root,f"{mode}-{n}-tagtext-{j}",tag,xx+16,py+27,52,23,FEAT,True)
        text(d,root,f"{mode}-{n}-icon-label",
             "각 33차원" if n != 4 else "연결 후 132차원",px,py+91,400,18,MUTED)
    elif (mode == "train" and n == 5) or (mode == "eval" and n == 6):
        for j in range(18):
            xx = px+(j%9)*37
            yy = py+18+(j//9)*42
            circle(d,root,f"{mode}-{n}-pt-{j}",xx,yy,7 if j in (2,11,16) else 4,
                   SCORE if j in (2,11,16) else XYZ)
        text(d,root,f"{mode}-{n}-icon-label","먼 위치를 중심으로 선택",px,py+91,400,18,MUTED)
    elif (mode == "train" and n == 6) or (mode == "eval" and n == 3):
        for j in range(12):
            circle(d,root,f"{mode}-{n}-near-{j}",px+22+(j%6)*37,
                   py+18+(j//6)*36,5,XYZ)
        box(d,root,f"{mode}-{n}-feat",px+275,py+11,93,75,FEAT_LIGHT,FEAT,8)
        text(d,root,f"{mode}-{n}-sigma","평균",px+288,py+29,74,23,FEAT,True)
        text(d,root,f"{mode}-{n}-icon-label","128점 → 지역 특징 1개",px,py+91,400,18,MUTED)
    elif mode == "train" and n in (7,8,9):
        count = 7 if n != 9 else 4
        for j in range(count):
            xx = px+j*49
            box(d,root,f"{mode}-{n}-vec-{j}",xx,py+16,34,70,
                SCORE_LIGHT if n==8 else FEAT_LIGHT,SCORE if n==8 else FEAT,5)
        text(d,root,f"{mode}-{n}-icon-label",
             {7:"정상 특징 후보",8:"임시 투영은 선택용",9:"원본 132차원 저장"}[n],
             px,py+91,400,18,MUTED)
    elif mode == "eval" and n == 4:
        box(d,root,f"{mode}-{n}-query",px,py+18,100,65,FEAT_LIGHT,FEAT,8)
        text(d,root,f"{mode}-{n}-query-t","테스트",px+17,py+34,80,18,FEAT)
        text(d,root,f"{mode}-{n}-dist","특징 거리",px+124,py+36,125,18,SCORE,True)
        box(d,root,f"{mode}-{n}-bank",px+269,py+18,103,65,SCORE_LIGHT,SCORE,8)
        text(d,root,f"{mode}-{n}-bank-t","정상 bank",px+275,py+34,98,18,SCORE)
        text(d,root,f"{mode}-{n}-icon-label","메모리뱅크는 학습 단계 결과",px,py+91,420,18,MUTED)
    elif mode == "eval" and n in (5,8):
        for j,(dx,dy) in enumerate([(0,40),(70,8),(143,44)]):
            circle(d,root,f"{mode}-{n}-c-{j}",px+dx+25,py+dy,12,SCORE)
        for j in range(7):
            circle(d,root,f"{mode}-{n}-p-{j}",px+217+j*22,py+45+(j%2)*16,4,XYZ)
        text(d,root,f"{mode}-{n}-icon-label","좌표상 3-NN · 점수 전달",px,py+91,420,18,MUTED)
    elif mode == "eval" and n == 7:
        for j in range(12):
            circle(d,root,f"{mode}-{n}-score-{j}",px+(j%6)*46,
                   py+14+(j//6)*43,10,SCORE_LIGHT if j%3 else SCORE)
        text(d,root,f"{mode}-{n}-icon-label","12개는 특징이 아니라 점수",px,py+91,420,18,MUTED)
    elif mode == "eval" and n == 9:
        box(d,root,f"{mode}-{n}-map",px,py+16,160,70,SCORE_LIGHT,SCORE,8)
        text(d,root,f"{mode}-{n}-map-t","점별 이상 맵",px+13,py+34,145,18,SCORE)
        box(d,root,f"{mode}-{n}-gt",px+218,py+16,151,70,METRIC_LIGHT,METRIC,8)
        text(d,root,f"{mode}-{n}-gt-t","정답 → AUROC",px+228,py+34,138,18,METRIC)
        text(d,root,f"{mode}-{n}-icon-label","연속 점수 ≠ 이진 불량 판정",px,py+91,420,18,MUTED)


def render(mode: str) -> None:
    data = TRAIN if mode == "train" else EVAL
    base = "Simple3D_training_explained" if mode == "train" else "Simple3D_evaluation_explained"
    im = Image.new("RGB", (W,H), BG)
    d = ImageDraw.Draw(im)
    mx = ET.Element("mxfile", {"host":"app.diagrams.net", "agent":"Codex",
                               "version":"24.7.17", "type":"device"})
    page = ET.SubElement(mx,"diagram",{"id":base,"name":"학습" if mode=="train" else "평가"})
    model = ET.SubElement(page,"mxGraphModel",{"dx":str(W),"dy":str(H),
        "grid":"1","gridSize":"10","page":"1","pageWidth":str(W),
        "pageHeight":str(H),"pageScale":"1","connect":"1","arrows":"1"})
    root = ET.SubElement(model,"root")
    ET.SubElement(root,"mxCell",{"id":"0"})
    ET.SubElement(root,"mxCell",{"id":"1","parent":"0"})
    title = "Simple3D 학습: 정상 메모리뱅크 구성" if mode=="train" else "Simple3D 평가: 점별 이상 맵과 물체 점수"
    text(d,root,"title",title,50,28,1570,40,INK,True)
    text(d,root,"subtitle","공식 MiniShift-Simple3D 코드 기준 · 숫자는 한 샘플 기준(학습은 정상 샘플 반복)"
         if mode=="train" else "공식 MiniShift-Simple3D 코드 기준 · 테스트 점군 한 개의 처리 순서",
         50,84,1570,21,MUTED)
    for n, (head, body, note, color) in enumerate(data,1):
        x,y = POS[n]
        box(d,root,f"card-{n}",x,y,CW,CH,WHITE,"#C8D6E4",18)
        box(d,root,f"badge-{n}",x+20,y+18,43,43,color,color,9)
        text(d,root,f"num-{n}",str(n),x+33,y+22,30,22,WHITE,True)
        text(d,root,f"head-{n}",head,x+76,y+20,CW-90,24,INK,True)
        pictogram(d,root,mode,n,x,y,color)
        text(d,root,f"body-{n}",body,x+29,y+207,CW-55,18,INK)
        text(d,root,f"note-{n}",note,x+29,y+238,CW-55,16,MUTED)
    for a,b in zip(range(1,9),range(2,10)):
        arrow(d,root,a,b)
    text(d,root,"legend","파랑: 좌표·공간 이웃     초록: FPFH·지역 특징     주황: 정상 기준·이상 점수     보라: 정답 기반 평가",
         50,1091,1570,18,MUTED)
    text(d,root,"caveat","이 그림은 공식 구현 흐름임. GPU KD-tree·STEP·FlashFPS 등 실험 수정본과 구별해야 함.",
         50,1122,1570,17,MUTED)
    png, drawio = OUT/f"{base}.png", OUT/f"{base}.drawio"
    im.save(png)
    ET.indent(mx,space="  ")
    ET.ElementTree(mx).write(drawio,encoding="utf-8",xml_declaration=True)
    print(png)
    print(drawio)


def main() -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    render("train")
    render("eval")


if __name__ == "__main__":
    main()
