"""Draw an editable map of the six switches in the Simple3D 15-way ablation.

These switches are local experiments, not six methods from the Simple3D paper.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parents[1] / "markdown/images/simple3d_flow"
FONT = "C:/Windows/Fonts/malgun.ttf"
W, H = 1680, 1170
BG, WHITE, INK, MUTED = "#F2F6FB", "#FFFFFF", "#20344C", "#526A83"
FPFH, FPFH_LIGHT = "#348579", "#DEF3ED"
FPS, FPS_LIGHT = "#2865A7", "#DDECFB"
ORANGE, ORANGE_LIGHT = "#C17A2A", "#FFF0DC"
LINE = "#8298AF"
CW, CH = 490, 290

CARDS = [
    ("STEP", "FPFH · 120-NN 이웃 탐색", "GPU KD-tree 탐색", "512묶음 경계로 탐색",
     "40·80-NN, LFSA 128-NN, 평활화 12-NN은 대상 아님", FPFH, FPFH_LIGHT, 50, 360),
    ("M · Morton", "STEP 내부 · 512묶음 구성", "Lloyd 50회", "Morton 정렬 후 묶음",
     "좌표 정리 방식만 변경 · 거리나 FPFH값 대체 아님", FPFH, FPFH_LIGHT, 595, 360),
    ("A · AABB", "STEP 내부 · 묶음 경계", "구 경계 검사", "상자 경계 검사",
     "이 실험에서는 STEP + Morton과 함께 사용", FPFH, FPFH_LIGHT, 1140, 360),
    ("P · 혼합 FPS", "학습·평가 · 특징용 4,096점", "전체점 FPS 4,096개", "후보 25% → 2,048 FPS",
     "나머지 2,048개는 후보에서 무작위로 채움", FPS, FPS_LIGHT, 50, 750),
    ("C · 중심점 재사용", "평가 · 평활화용 1,024점", "원본점 FPS 재실행", "4,096점의 앞 1,024점",
     "FPS 호출은 제거 · 중심점 위치는 바뀔 수 있음", ORANGE, ORANGE_LIGHT, 595, 750),
    ("K · skip128", "실행되는 FPS의 거리 갱신", "모든 점 거리 갱신", "안전한 128점 묶음 생략",
     "특징용 FPS에 적용 · C를 끄면 평활화 FPS에도 적용", FPS, FPS_LIGHT, 1140, 750),
]


def ft(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size)


def cell(root: ET.Element, id_: str, x: int, y: int, w: int, h: int,
         style: str, value: str = "") -> None:
    item = ET.SubElement(root, "mxCell", {"id": id_, "value": value,
                         "style": style, "vertex": "1", "parent": "1"})
    ET.SubElement(item, "mxGeometry", {"x": str(x), "y": str(y),
                  "width": str(w), "height": str(h), "as": "geometry"})


def label(d: ImageDraw.ImageDraw, root: ET.Element, id_: str,
          value: str, x: int, y: int, w: int, size: int,
          color: str = INK, bold: bool = False) -> None:
    d.text((x,y),value,font=ft(size),fill=color)
    cell(root,id_,x,y-3,w,size+17,
         "text;html=1;whiteSpace=wrap;align=left;verticalAlign=middle;"
         "strokeColor=none;fillColor=none;"
         f"fontSize={size};fontColor={color};"+("fontStyle=1;" if bold else ""),value)


def box(d: ImageDraw.ImageDraw, root: ET.Element, id_: str,
        x: int, y: int, w: int, h: int, fill: str, stroke: str,
        radius: int = 12) -> None:
    d.rounded_rectangle((x,y,x+w,y+h),radius=radius,fill=fill,outline=stroke,width=2)
    cell(root,id_,x,y,w,h,
         f"rounded=1;arcSize={radius};fillColor={fill};strokeColor={stroke};strokeWidth=1;")


def arrow(d: ImageDraw.ImageDraw, root: ET.Element, id_: str,
          src: str, dst: str, x1: int, y1: int, x2: int, y2: int,
          color: str = LINE) -> None:
    d.line((x1,y1,x2,y2),fill=color,width=3)
    d.polygon([(x2,y2),(x2-12,y2-7),(x2-12,y2+7)],fill=color)
    e = ET.SubElement(root,"mxCell",{"id":id_,"value":"","edge":"1",
        "parent":"1","source":src,"target":dst,
        "style":f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;"
                f"endArrow=block;endFill=1;strokeColor={color};strokeWidth=2;"
                "exitX=1;exitY=0.5;entryX=0;entryY=0.5;"})
    ET.SubElement(e,"mxGeometry",{"relative":"1","as":"geometry"})


def main() -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    im = Image.new("RGB",(W,H),BG)
    d = ImageDraw.Draw(im)
    mx = ET.Element("mxfile",{"host":"app.diagrams.net","agent":"Codex",
                              "version":"24.7.17","type":"device"})
    page = ET.SubElement(mx,"diagram",{"id":"simple3d-six-optimization-switches",
                                        "name":"Simple3D 최적화 6개 변경 지점"})
    model = ET.SubElement(page,"mxGraphModel",{"dx":str(W),"dy":str(H),
        "grid":"1","gridSize":"10","page":"1","pageWidth":str(W),
        "pageHeight":str(H),"pageScale":"1","connect":"1","arrows":"1"})
    root = ET.SubElement(model,"root")
    ET.SubElement(root,"mxCell",{"id":"0"})
    ET.SubElement(root,"mxCell",{"id":"1","parent":"0"})

    label(d,root,"title","Simple3D: 여섯 변경이 실제로 들어간 곳",50,28,1570,39,INK,True)
    label(d,root,"subtitle","15조건 최적화 실험의 수정 지점 · Simple3D 원 논문의 여섯 기법이 아님",
          50,87,1570,21,MUTED)

    # A compact pipeline gives the cards an unambiguous anchor.
    stages = [
        ("원본 점군",50,FPFH_LIGHT,FPFH),
        ("FPFH 40·80·120-NN",245,FPFH_LIGHT,FPFH),
        ("특징용 FPS 4,096",525,FPS_LIGHT,FPS),
        ("LFSA 128-NN",815,WHITE,LINE),
        ("정상 bank·점수",1030,ORANGE_LIGHT,ORANGE),
        ("평활화 FPS 1,024",1290,ORANGE_LIGHT,ORANGE),
    ]
    widths = [160,245,255,180,225,340]
    for i,(name,x,fill,stroke) in enumerate(stages):
        box(d,root,f"stage-{i}",x,157,widths[i],66,fill,stroke,10)
        label(d,root,f"stage-label-{i}",name,x+17,174,widths[i]-25,
              17 if i==1 else 19,INK,True)
        if i:
            prev_x=stages[i-1][1]+widths[i-1]
            d.line((prev_x+7,190,x-10,190),fill=LINE,width=3)
            d.polygon([(x-10,190),(x-21,184),(x-21,196)],fill=LINE)
    label(d,root,"pipeline-note","학습: FPFH·특징용 FPS → 정상 메모리뱅크   |   평가: 동일 특징 추출 → 이상 점수 → 평활화용 FPS → 이상 맵",
          50,246,1570,19,MUTED)

    box(d,root,"fpfh-group",50,310,1580,361,WHITE,"#BBD9D1",18)
    label(d,root,"fpfh-group-label","① FPFH 이웃 찾기 계열 — M·A는 STEP 내부 변경",73,318,1520,21,FPFH,True)
    box(d,root,"fps-group",50,700,1580,361,WHITE,"#C7D8EA",18)
    label(d,root,"fps-group-label","② FPS 선택·재사용 계열 — P·C·K의 적용 위치는 서로 다름",73,708,1520,21,FPS,True)

    for i,(name,where,before,after,note,color,light,x,y) in enumerate(CARDS):
        box(d,root,f"card-{i}",x,y,CW,CH,WHITE,"#C9D7E5",16)
        box(d,root,f"badge-{i}",x+18,y+17,56,42,color,color,9)
        label(d,root,f"badge-label-{i}",str(i+1),x+35,y+21,25,22,WHITE,True)
        label(d,root,f"heading-{i}",name,x+88,y+18,CW-105,25,INK,True)
        label(d,root,f"where-{i}",where,x+25,y+67,CW-50,18,MUTED)
        box(d,root,f"before-{i}",x+25,y+111,202,75,WHITE,LINE,8)
        box(d,root,f"after-{i}",x+265,y+111,200,75,light,color,8)
        label(d,root,f"before-t-{i}","기존",x+38,y+116,180,15,MUTED)
        label(d,root,f"after-t-{i}","변경",x+278,y+116,180,15,color)
        label(d,root,f"before-v-{i}",before,x+38,y+142,180,17,INK,True)
        label(d,root,f"after-v-{i}",after,x+278,y+142,183,17,color,True)
        arrow(d,root,f"compare-{i}",f"before-{i}",f"after-{i}",x+231,y+148,x+259,y+148,color)
        label(d,root,f"note-{i}",note,x+25,y+219,CW-50,17,MUTED)

    label(d,root,"footer","읽는 법: STEP은 120-NN만 교체 · M/A는 STEP의 인덱스 내부 · P/K는 특징용 FPS · C는 평가 평활화용 FPS",
          50,1091,1580,18,MUTED)
    label(d,root,"caveat","K는 C가 켜져 평활화 FPS 호출이 사라지면 그 단계에는 적용되지 않음. P·C는 선택점 분포를 바꿀 수 있음.",
          50,1123,1580,17,MUTED)

    png = OUT/"Simple3D_optimization_six_changes.png"
    drawio = OUT/"Simple3D_optimization_six_changes.drawio"
    im.save(png)
    ET.indent(mx,space="  ")
    ET.ElementTree(mx).write(drawio,encoding="utf-8",xml_declaration=True)
    print(png)
    print(drawio)


if __name__ == "__main__":
    main()
