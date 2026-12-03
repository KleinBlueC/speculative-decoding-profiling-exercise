#!/usr/bin/env python3
"""Build the English academic-style report from archived RTX 4060 evidence."""
from __future__ import annotations

import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[4]
SWEEP = ROOT / "experiments" / "sd_algorithm_sweep"
RESULTS = SWEEP / "results" / "unified_30prompt_matrix" / "benchmark"
OUT = ROOT / "output" / "docx" / "Speculative_Decoding_When_Why_Profiling_Study.docx"
FIGDIR = ROOT / "output" / "docx" / "figures"
NAVY = (25, 45, 70)
BLUE = (38, 122, 164)
ORANGE = (238, 143, 48)
GREEN = (68, 153, 121)
RED = (204, 78, 94)
GRAY = (137, 151, 165)
PALE = (241, 245, 248)
GRID = (218, 226, 232)
INK = (38, 52, 68)
WHITE = (255, 255, 255)
STAGE_COLORS = [BLUE, RED, ORANGE, GRAY]
STAGE_COLS = ["drafting_ms", "verification_ms", "sampling_ms", "other_ms"]


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def font(size, bold=False, italic=False):
    name = "arialbi.ttf" if bold and italic else "arialbd.ttf" if bold else "ariali.ttf" if italic else "arial.ttf"
    path = Path("C:/Windows/Fonts") / name
    if path.exists():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def canvas(title, subtitle=""):
    im = Image.new("RGB", (1600, 900), WHITE)
    d = ImageDraw.Draw(im)
    d.text((80, 42), title, fill=NAVY, font=font(34, True))
    if subtitle:
        d.text((82, 92), subtitle, fill=(91, 108, 124), font=font(20))
    return im, d


def save(im, name):
    path = FIGDIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="PNG", optimize=True)
    return path


def chart_speedup(comp):
    im, d = canvas("Short drafts retain more of their advantage", "Throughput relative to paired AR   |   Horizontal rule marks 1.00×")
    batches = [1, 2, 4, 6, 8]
    cells = {(r["dataset"], int(r["concurrency"]), int(r["k"])): r for r in comp}
    series = [
        ("EAGLE3 k2", "eagle3_speedup_vs_paired_ar", 2, BLUE),
        ("EAGLE3 k8", "eagle3_speedup_vs_paired_ar", 8, GREEN),
        ("Ngram k8", "ngram_speedup_vs_paired_ar", 8, ORANGE),
    ]
    top, bottom = 250, 690
    def y(v):
        return bottom - (v - .6) / (1.5 - .6) * (bottom - top)
    for x0, ds, label in ((145, "instructcoder", "InstructCoder"), (860, "sharegpt", "ShareGPT")):
        x1 = x0 + 550
        xs = [x0 + i * (x1 - x0) / 4 for i in range(5)]
        d.text((x0, 174), label, fill=NAVY, font=font(28, True))
        for v in (.6, .8, 1.0, 1.2, 1.4):
            d.line((x0, y(v), x1, y(v)), fill=GRAY if v == 1 else GRID, width=3 if v == 1 else 2)
            d.text((x0-63, y(v)-13), f"{v:.1f}×", fill=INK, font=font(22))
        for x, b in zip(xs, batches):
            d.text((x, bottom+22), f"B{b}", fill=INK, font=font(21), anchor="mt")
        for name, key, k, color in series:
            values = [float(cells[ds, b, k][key]) for b in batches]
            points = [(x, y(v)) for x, v in zip(xs, values)]
            d.line(points, fill=color, width=5)
            for x, py in points:
                d.ellipse((x-8, py-8, x+8, py+8), fill=color, outline=WHITE, width=2)
            d.text((x1+13, points[-1][1]), f"{values[-1]:.2f}×", fill=INK, font=font(21, True), anchor="lm")
    for i,(name, _, _, color) in enumerate(series):
        x = 430 + i * 270
        d.line((x, 811, x+40, 811), fill=color, width=5)
        d.text((x+52, 811), name, fill=INK, font=font(22), anchor="lm")
    return save(im, "fig01_speedup_by_concurrency.png")


def chart_heatmaps(comp):
    im, d = canvas("Throughput speedup across the tested matrix", "Each tile is SD throughput divided by the paired AR throughput at the same dataset and B")
    panels=[("InstructCoder · EAGLE3","instructcoder","eagle3_speedup_vs_paired_ar"),
            ("ShareGPT · EAGLE3","sharegpt","eagle3_speedup_vs_paired_ar"),
            ("InstructCoder · Ngram","instructcoder","ngram_speedup_vs_paired_ar"),
            ("ShareGPT · Ngram","sharegpt","ngram_speedup_vs_paired_ar")]
    batches=[1,2,4,6,8]; ks=[1,2,4,6,8]
    for pi,(title,ds,key) in enumerate(panels):
        ox=150+(pi%2)*720; oy=190+(pi//2)*320
        d.text((ox,oy-40),title,fill=NAVY,font=font(23,True))
        cw,ch=105,47
        d.text((ox+80,oy-5),"k",fill=INK,font=font(16,True))
        for j,b in enumerate(batches): d.text((ox+145+j*cw,oy-5),f"B{b}",fill=INK,font=font(17,True))
        for i,k in enumerate(ks):
            y=oy+30+i*ch; d.text((ox+87,y+9),f"k{k}",fill=INK,font=font(17))
            for j,b in enumerate(batches):
                r=next(r for r in comp if r["dataset"]==ds and int(r["concurrency"])==b and int(r["k"])==k)
                v=float(r[key])
                neutral = (246, 248, 250)
                endpoint = (125, 191, 213) if v >= 1 else (240, 158, 131)
                intensity = min(1, abs(v-1)/.45)
                c = tuple(round(a+(b-a)*intensity) for a,b in zip(neutral,endpoint))
                x=ox+125+j*cw
                d.rounded_rectangle((x,y,x+cw-4,y+ch-3),radius=5,fill=c,outline=GRID)
                fg=INK
                d.text((x+24,y+10),f"{v:.2f}x",fill=fg,font=font(17,True))
    d.text((440,855),"Blue above AR throughput   ·   Orange below AR throughput",fill=(83,100,117),font=font(19))
    return save(im,"fig02_speedup_heatmaps.png")


def pure_decode_rows(path):
    return [r for r in read_csv(path) if int(r.get("new_requests") or 0)==0 and int(r.get("scheduled_tokens") or 0)>0]


def chart_phase_stacks():
    rows=pure_decode_rows(RESULTS/"eagle3"/"per_step_timing.csv")+pure_decode_rows(RESULTS/"ngram"/"per_step_timing.csv")
    groups=[]
    for ds,dslabel in (("instructcoder","IC"),("sharegpt","SG")):
      for alg in ("EAGLE3","Ngram"):
       for k in (2,8):
        rr=[r for r in rows if r["dataset"]==ds and int(r["concurrency"])==8 and r["method"].startswith(alg) and int(r["k"])==k]
        vals=[statistics.mean(float(r[c]) for r in rr) for c in STAGE_COLS]
        groups.append((f"{dslabel} {alg[0]} k{k}",vals))
    im,d=canvas("What a B8 decode step costs", "Decode events only; bars show mean milliseconds across measured steps and repeats")
    x0,x1,y0,y1=135,1495,715,205; ymax=82
    for v in range(0, 81, 20):
        y=y0-(v/ymax)*(y0-y1); d.line((x0,y,x1,y),fill=GRID,width=2); d.text((70,y-12),f"{v:.0f}",fill=INK,font=font(17))
    bw=98; gap=(x1-x0)/len(groups)
    for i,(label,vals) in enumerate(groups):
        x=x0+(i+.5)*gap-bw/2; y=y0
        for j,v in enumerate(vals):
            h=v/ymax*(y0-y1); y-=h; d.rectangle((x,y,x+bw,y+h),fill=STAGE_COLORS[j])
            if h>24: d.text((x+8,y+h/2-10),f"{v:.1f}",fill=WHITE,font=font(16,True))
        d.text((x+bw/2,y0+18),label,fill=INK,font=font(19),anchor="mt")
    for i,(name,c) in enumerate(zip(("Draft","Verification","Sampling / rejection","Other"),STAGE_COLORS)):
        x=340+i*260; d.rectangle((x,790,x+23,812),fill=c); d.text((x+32,790),name,fill=INK,font=font(16))
    return save(im,"fig03_decode_phase_stack.png")


def chart_phase_donuts():
    rows=pure_decode_rows(RESULTS/"eagle3"/"per_step_timing.csv")
    im,d=canvas("How draft width changes EAGLE3's cost mix", "InstructCoder, B8; each ring is normalized to 100% of decode-step time")
    for q,k in enumerate((2,8)):
        rr=[r for r in rows if r["dataset"]=="instructcoder" and int(r["concurrency"])==8 and int(r["k"])==k]
        vals=[statistics.mean(float(r[c]) for r in rr) for c in STAGE_COLS]
        shares=[v/sum(vals) for v in vals]
        box=(220+q*650,210,690+q*650,680); start=-90
        for value,color in zip(shares,STAGE_COLORS):
            end=start+360*value; d.pieslice(box,start,end,fill=color,outline=WHITE,width=3); start=end
        d.ellipse((350+q*650,340,560+q*650,550),fill=WHITE)
        d.text((405+q*650,397),f"k={k}",fill=NAVY,font=font(31,True))
        d.text((402+q*650,445),f"{sum(vals):.1f} ms",fill=INK,font=font(22))
        d.text((455+q*650,720),f"Draft {shares[0]:.1%}    Verify {shares[1]:.1%}",fill=NAVY,font=font(24,True),anchor="mt")
    for i,(name,c) in enumerate(zip(("Draft","Verification","Sampling","Other"),STAGE_COLORS)):
        x=340+i*245; d.rectangle((x,805,x+22,827),fill=c); d.text((x+30,803),name,fill=INK,font=font(17))
    return save(im,"fig04_phase_donut.png")


def chart_acceptance():
    accept=read_csv(RESULTS/"eagle3"/"acceptance_by_position.csv")+read_csv(RESULTS/"ngram"/"acceptance_by_position.csv")
    im,d=canvas("Proposal yield declines with requested draft width", "Accepted proposed positions / all proposed positions; B8 pooled across five repeats")
    x0,x1,y0,y1=170,1430,700,210; ymax=60
    for i in range(7):
        v=i*10; y=y0-v/ymax*(y0-y1); d.line((x0,y,x1,y),fill=GRID,width=2); d.text((95,y-12),f"{v}%",fill=INK,font=font(17))
    ks=[1,2,4,6,8]; xs=[x0+(k-1)*(x1-x0)/7 for k in ks]
    for x,k in zip(xs,ks): d.text((x-17,y0+18),str(k),fill=INK,font=font(19))
    styles=[("EAGLE3 · InstructCoder","instructcoder","EAGLE3",BLUE),("EAGLE3 · ShareGPT","sharegpt","EAGLE3",GREEN),("Ngram · InstructCoder","instructcoder","Ngram",ORANGE),("Ngram · ShareGPT","sharegpt","Ngram",(117,102,166))]
    for label,ds,method,color in styles:
        ys=[]
        for k in ks:
            rr=[r for r in accept if r["dataset"]==ds and int(r["concurrency"])==8 and int(r["method"].split("k")[-1])==k and r["method"].startswith(method)]
            v=100*statistics.mean(int(r["accepted"]) for r in rr) if rr else float("nan")
            ys.append(y0-v/ymax*(y0-y1))
        pts=list(zip(xs,ys)); d.line(pts,fill=color,width=4)
        for x,y in pts: d.ellipse((x-7,y-7,x+7,y+7),fill=color,outline=WHITE,width=2)
    for i,(label,_,_,c) in enumerate(styles):
        x=150+(i%2)*640; y=790+(i//2)*38; d.line((x,y+10,x+35,y+10),fill=c,width=4); d.text((x+45,y),label,fill=INK,font=font(16))
    d.text((x0,y0+64),"Requested draft length k",fill=INK,font=font(18))
    return save(im,"fig05_acceptance_yield.png")


def chart_memory():
    rows=read_csv(RESULTS/"eagle3"/"cell_summary.csv")
    ng=read_csv(RESULTS/"ngram"/"cell_summary.csv")
    data=[]
    for name,source,method in (("AR",rows,"AR"),("EAGLE3",rows,"EAGLE3 k2"),("Ngram",ng,"Ngram k2")):
        r=next(x for x in source if x["dataset"]=="instructcoder" and int(x["concurrency"])==1 and x["method"]==method)
        data.append((name,float(r["loaded_weights_gib"]),float(r["kv_capacity_tokens"])/1000))
    im,d=canvas("Static weights trade directly against KV headroom", "vLLM-reported load-time capacities at B1; KV capacity is a budget, not measured occupancy")
    colors=[BLUE,RED,ORANGE]; labels=[x[0] for x in data]
    for panel,(title,idx,maxv,unit) in enumerate((("Loaded weights (GiB)",1,8,"GiB"),("KV cache capacity (thousand tokens)",2,8,"k tokens"))):
        ox=170+panel*720; oy=220
        d.text((ox,oy-55),title,fill=NAVY,font=font(24,True))
        for i,(name,w,kv) in enumerate(data):
            y=oy+i*130; value=(w if idx==1 else kv); width=value/maxv*500
            d.rounded_rectangle((ox,y,ox+width,y+56),radius=9,fill=colors[i])
            d.text((ox+width+14,y+12),f"{value:.2f} {unit}",fill=INK,font=font(19,True))
            d.text((ox-100,y+14),name,fill=INK,font=font(18))
        d.text((ox+100,oy+470),"EAGLE3 adds ~0.74 GiB weights",fill=RED,font=font(18,True)) if idx==1 else d.text((ox+70,oy+470),"EAGLE3 leaves ~1.8k tokens vs ~7.4k for AR",fill=RED,font=font(17,True))
    return save(im,"fig06_memory_headroom.png")


def chart_fine_profile():
    data=[("AR",2.193,742.6,0,966.3),("EAGLE3 k2",1.733,552.6,463.9,1266.5)]
    im,d=canvas("EAGLE3 reduces sequential target work, not total kernel work", "Separate matched B1 diagnostic; one InstructCoder prompt, 48 output tokens, eager mode")
    # Latency panel
    d.text((160,180),"Generation latency (s)",fill=NAVY,font=font(23,True))
    for i,(name,lat,*_) in enumerate(data):
        y=240+i*105; w=lat/2.5*450; d.text((105,y+15),name,fill=INK,font=font(18)); d.rounded_rectangle((300,y,300+w,y+60),radius=8,fill=BLUE if i==0 else GREEN); d.text((310+w,y+14),f"{lat:.3f}",fill=INK,font=font(20,True))
    # Kernel duration grouped bars
    d.text((900,180),"Kernel-duration sum (ms)",fill=NAVY,font=font(23,True))
    metrics=[("Target",2,BLUE),("Draft",3,ORANGE),("Total",4,RED)]
    for j,(metric,idx,color) in enumerate(metrics):
        x=980+j*175; d.text((x,245),metric,fill=INK,font=font(18,True))
        for i,(name,row) in enumerate(((a[0],a) for a in data)):
            value=row[idx]; y=320+i*160; w=value/1400*145
            d.rectangle((x,y,x+w,y+62),fill=color)
            d.text((x,y+72),f"{value:.0f} ms",fill=INK,font=font(17))
            d.text((x,y-25),"AR" if i==0 else "E3",fill=INK,font=font(16))
    d.text((115,710),"Target forwards: 48 → 29 (−39.6%)",fill=NAVY,font=font(23,True))
    d.text((115,760),"Draft forwards: 0 → 58; total kernel sum rises 31.1%",fill=(85,101,119),font=font(20))
    d.text((115,820),"Kernel sums can overlap; they are GPU work, not wall time.",fill=RED,font=font(18,True))
    return save(im,"fig07_nsys_work_tradeoff.png")


def chart_layer_profile():
    rows=read_csv(ROOT/"experiments"/"qwen3_layer_kernel_profile"/"results"/"layer_gpu_breakdown.csv")
    im,d=canvas("Target-model work spans the decoder stack", "Nsight Systems GPU projection by layer in a matched single-prompt B1 case")
    vals={m:{int(r["layer"]):float(r["nvtx_gpu_projected_ms"]) for r in rows if r["method"]==m} for m in ("ar","eagle3")}
    layers=sorted(vals["ar"])
    x0,x1,y0,y1=130,1460,700,220; ymax=max(max(vals[m].values()) for m in vals)*1.1
    for i in range(6):
        v=ymax*i/5; y=y0-i*(y0-y1)/5; d.line((x0,y,x1,y),fill=GRID,width=2); d.text((55,y-10),f"{v:.0f}",fill=INK,font=font(16))
    xs=[x0+i*(x1-x0)/(len(layers)-1) for i in range(len(layers))]
    for layer,x in zip(layers,xs):
        if layer % 5 == 0:
            d.text((x-10,y0+8),str(layer),fill=INK,font=font(15))
    for method,color in (("ar",BLUE),("eagle3",GREEN)):
        pts=[(x,y0-vals[method][layer]/ymax*(y0-y1)) for x,layer in zip(xs,layers)]
        d.line(pts,fill=color,width=3)
    for i,(lab,c) in enumerate((("AR",BLUE),("EAGLE3 k2",GREEN))):
        x=560+i*260; d.line((x,790,x+45,790),fill=c,width=5); d.text((x+56,777),lab,fill=INK,font=font(18))
    d.text((x0,y0+40),"Decoder layer",fill=INK,font=font(18))
    return save(im,"fig08_layer_gpu_projection.png")


def chart_ncu():
    metrics=read_csv(ROOT/"experiments"/"qwen3_layer_kernel_profile"/"results"/"ncu_hot_kernel_metrics.csv")
    # In the checked-in selection, one matched Marlin launch per method.
    im,d=canvas("The matched target kernel is nearly unchanged", "One selected layer-0 AWQ Marlin launch per method; NCU counters are diagnostic, not distributions")
    metric_map={(r["method"],r["metric"]):float(r["value"]) for r in metrics}
    fields=[("Duration (µs)","gpu__time_duration.avg",60),
            ("SM throughput (%)","sm__throughput.avg.pct_of_peak_sustained_elapsed",30),
            ("Tensor HMMA (%)","sm__inst_executed_pipe_tensor_op_hmma_v2.avg.pct_of_peak_sustained_elapsed",10),
            ("DRAM BW (GB/s)","dram__bytes.avg.per_second",65)]
    for j,(label,key,maxv) in enumerate(fields):
        x0=150+(j%2)*720; y0=190+(j//2)*300
        d.text((x0,y0),label,fill=NAVY,font=font(22,True))
        for i,(method,name,color) in enumerate((("ar","AR",BLUE),("eagle3","EAGLE3",GREEN))):
            val=metric_map[(method,key)]
            y=y0+65+i*85; w=val/maxv*480
            d.text((x0,y+9),name,fill=INK,font=font(17)); d.rounded_rectangle((x0+135,y,x0+135+w,y+48),radius=6,fill=color); d.text((x0+145+w,y+10),f"{val:.2f}",fill=INK,font=font(16,True))
    d.text((245,820),"AR and EAGLE3 launch values are effectively the same within this one matched comparison.",fill=RED,font=font(18,True))
    return save(im,"fig09_ncu_matched_launch.png")


def make_figures(comp):
    return [chart_speedup(comp), chart_heatmaps(comp), chart_phase_stacks(), chart_phase_donuts(),
            chart_acceptance(), chart_memory(), chart_fine_profile(), chart_layer_profile(), chart_ncu()]


def shade(cell, fill):
    pr=cell._tc.get_or_add_tcPr(); shd=OxmlElement("w:shd"); shd.set(qn("w:fill"),fill); pr.append(shd)


def set_cell_text(cell, text, bold=False, color="243447", size=8.5):
    cell.text=""
    p=cell.paragraphs[0]; p.paragraph_format.space_after=Pt(1)
    r=p.add_run(str(text)); r.bold=bold; r.font.name="Arial"; r.font.size=Pt(size); r.font.color.rgb=RGBColor.from_string(color)


def add_table(doc, headers, rows, widths=None, font_size=8.5):
    t=doc.add_table(rows=1, cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style="Light Shading Accent 1"
    t.autofit=False
    for j,h in enumerate(headers):
        set_cell_text(t.rows[0].cells[j],h,True,"FFFFFF",font_size); shade(t.rows[0].cells[j],"19314A")
    trPr=t.rows[0]._tr.get_or_add_trPr(); repeat=OxmlElement("w:tblHeader"); repeat.set(qn("w:val"),"true"); trPr.append(repeat)
    for i,row in enumerate(rows):
        cells=t.add_row().cells
        for j,v in enumerate(row):
            set_cell_text(cells[j],v,size=font_size)
            if i%2==1: shade(cells[j],"F2F5F7")
    if widths:
        for row in t.rows:
            for i,w in enumerate(widths): row.cells[i].width=Inches(w)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
    return t


def add_equation(doc, text):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(5); p.paragraph_format.space_after=Pt(9)
    omathpara=OxmlElement("m:oMathPara"); omath=OxmlElement("m:oMath"); mr=OxmlElement("m:r"); mt=OxmlElement("m:t"); mt.text=text; mr.append(mt); omath.append(mr); omathpara.append(omath); p._p.append(omathpara)


def add_figure(doc, path, caption, width=6.65):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(path),width=Inches(width))
    cap=doc.add_paragraph(); cap.alignment=WD_ALIGN_PARAGRAPH.CENTER; cap.paragraph_format.keep_together=True; cap.paragraph_format.space_after=Pt(10)
    r=cap.add_run(caption); r.italic=True; r.font.size=Pt(8.5); r.font.color.rgb=RGBColor(88,104,120)


def add_page_number(paragraph):
    paragraph.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    run=paragraph.add_run("Speculative Decoding Study  ·  ")
    run.font.size=Pt(8); run.font.color.rgb=RGBColor(95,108,120)
    fld=OxmlElement("w:fldSimple"); fld.set(qn("w:instr"),"PAGE"); paragraph._p.append(fld)


def add_body(doc, text):
    p=doc.add_paragraph(text,style="Normal"); p.paragraph_format.widow_control=True
    return p


def build_document():
    comp=read_csv(RESULTS/"summary"/"algorithm_comparison.csv")
    figs=make_figures(comp)
    doc=Document()
    sec=doc.sections[0]; sec.top_margin=Inches(.78); sec.bottom_margin=Inches(.76); sec.left_margin=Inches(.88); sec.right_margin=Inches(.88)
    sec.header_distance=Inches(.35); sec.footer_distance=Inches(.35)
    styles=doc.styles
    normal=styles["Normal"]; normal.font.name="Arial"; normal.font.size=Pt(10.3); normal.font.color.rgb=RGBColor(36,52,68)
    normal.paragraph_format.line_spacing=1.13; normal.paragraph_format.space_after=Pt(6)
    for name,size in (("Heading 1",16),("Heading 2",12),("Heading 3",10.5)):
        st=styles[name]; st.font.name="Arial"; st.font.size=Pt(size); st.font.bold=True; st.font.color.rgb=RGBColor(25,49,74); st.paragraph_format.keep_with_next=True; st.paragraph_format.space_before=Pt(12); st.paragraph_format.space_after=Pt(5)
    title=styles["Title"]; title.font.name="Arial"; title.font.size=Pt(27); title.font.bold=True; title.font.color.rgb=RGBColor(0,0,0); title.paragraph_format.space_after=Pt(10)
    subtitle=styles["Subtitle"]; subtitle.font.name="Arial"; subtitle.font.size=Pt(13); subtitle.font.color.rgb=RGBColor(75,98,119)
    add_page_number(sec.footer.paragraphs[0])
    p=doc.add_paragraph(style="Title")
    pPr=p._p.get_or_add_pPr(); pBdr=OxmlElement("w:pBdr"); bottom=OxmlElement("w:bottom"); bottom.set(qn("w:val"),"nil"); pBdr.append(bottom); pPr.append(pBdr)
    p.add_run("Performance Limits of Speculative Decoding on the RTX 4060")
    p=doc.add_paragraph(style="Subtitle"); p.add_run("Throughput, Decode Step Timing, and GPU Profiling of EAGLE3 and Ngram")
    doc.add_heading("Abstract",level=1)
    add_body(doc,'Speculative decoding (SD) uses extra work within each decoding round to reduce the number of sequential calls to a language model. We ask when that exchange improves throughput on an 8 GiB RTX 4060 and which costs explain the crossover. We compare autoregressive decoding (AR), EAGLE3, and GPU Ngram with Qwen3-8B-AWQ in vLLM across two fixed prompt sets, five concurrency levels, and five draft lengths. We pair end-to-end throughput with decode-step timing, KV cache capacity, and separate Nsight profiles.')
    add_body(doc,'EAGLE3 with a draft length of two achieves 1.28–1.44× AR throughput across the tested concurrency levels. At concurrency eight, length eight falls to 0.79–0.80× for EAGLE3 and 0.67–0.70× for Ngram. On InstructCoder at that concurrency, increasing EAGLE3 draft length from two to eight raises mean decode-step time from 36.17 to 70.34 ms. Drafting and target verification account for most of the increase. For Ngram, verification accounts for roughly 74–83% of step time at those lengths, despite negligible drafting cost.')
    add_body(doc,'EAGLE3 adds about 0.74 GiB of weights, leaving roughly one-quarter of the AR KV capacity in the representative configuration. In a separate single-prompt Nsight comparison, EAGLE3 reduces target forward calls from 48 to 29 and the selected matched Marlin kernel takes about 57 microseconds in both runs. Together, these results identify three quantities that determine where speculation pays off: progress per target round, cost per round, and the memory available to sustain the workload.')
    p=doc.add_paragraph(); r=p.add_run("Keywords  "); r.bold=True; p.add_run("speculative decoding, EAGLE3, Ngram, vLLM, GPU profiling, KV cache")

    doc.add_heading("1. Introduction",level=1)
    add_body(doc,"Autoregressive decoding produces one token at a time. At each generation step, the target model processes the current context, selects a token, and extends the context before the next target call can produce the next token. This dependence makes output latency sensitive to the number of serial target-model rounds. Speculative decoding changes the scheduling pattern: a smaller or cheaper proposer predicts multiple candidates, and the target model verifies a wider sequence in a single pass. If the target accepts several proposals, the system advances farther per target invocation. The method does not reduce the target model's parameter count or guarantee a faster forward pass. Instead, it exchanges some repeated serial work for proposal and verification work that can be performed in wider batches.")
    add_body(doc,'Throughput identifies which configurations win. Explaining those wins requires measuring the time spent drafting and verifying, the number of candidates accepted, and the memory left for concurrent requests. We first locate the throughput crossover against paired AR, then use phase timing and acceptance to explain its shape. A separate Nsight case follows the execution path from target forward calls to decoder layers and a matched kernel launch.')
    add_body(doc,"The accompanying MLSys study, “Speculative Decoding: Performance or Illusion?”, argues that production inference behavior cannot be inferred from batch-one prototypes. Its vLLM study finds that verification can dominate execution, that acceptance varies across positions, requests, and datasets, and that speedup tends to decline as batch size rises. The present work adopts that deployment-oriented viewpoint but asks a narrower hardware question: when and why does SD stop paying off on an RTX 4060 with 8 GiB? The value of this setting is not that it represents every workstation GPU. It exposes a different operating region, where the target model fits narrowly, learned draft weights consume a meaningful portion of memory, and the tested batch range ends at eight.")

    doc.add_heading("2. Background and research design",level=1)
    doc.add_heading("2.1 Speculation as a cost-yield exchange",level=2)
    add_body(doc,"The original speculative-sampling formulation preserves the target distribution while using a proposal distribution to skip serial target calls when proposals are accepted. Modern systems include several variants. Draft-model methods run a separate small model; tree-based methods organize candidate continuations; learned feature-based methods such as EAGLE3 use an auxiliary drafter attached to the target representation; and Ngram methods search recent text for a matching continuation. These variants can have similar externally visible steps but very different marginal costs. EAGLE3 has learned draft computation and additional static weights. Ngram has little learned compute and no separate drafter checkpoint, but a proposed continuation is only useful if it matches the target's preferred continuation for long enough to survive verification.")
    add_equation(doc,"Speedup = Throughput_SD / Throughput_AR")
    add_body(doc,"This ratio is the primary outcome in the matrix. A value above one means the SD method emits more output tokens per second than its paired AR run at the same dataset and concurrency. It is not a comparison of arbitrary absolute runs, because the SD and AR baselines are collected in separate paired matrices. The ratio also clarifies why absolute throughput can rise with concurrency while SD becomes less useful: both numerator and denominator may grow, but the ratio can fall if AR benefits more from batching or if speculative costs grow faster than accepted progress.")
    doc.add_heading("2.2 A phase model for decoding",level=2)
    add_body(doc,"The instrumentation divides each scheduler event into four components: drafting, target verification, sampling or rejection, and residual other. Drafting includes the measured proposer phase. Verification measures target-model work used to check candidates. Sampling includes sampling and rejection-sampling ranges. Other is a residual calculated from scheduler-step wall time after the three named ranges; it includes uninstrumented runtime work and timing gaps, and is not a GPU-kernel category. These buckets are designed for a macroscopic cost explanation, not operator attribution.")
    add_equation(doc,"Phase share = Σ phase time / Σ decode step time")
    add_body(doc,'The time-weighted phase share divides the summed duration of a phase by the summed duration of the same eligible decode events. It equals the ratio of the two phase and step means when both are pooled over those events. An unweighted average of per-event shares answers a different question by giving short and long scheduler iterations equal weight. The composition figure uses the time-weighted share.')
    doc.add_heading("2.3 Memory as a feasible-region constraint",level=2)
    add_body(doc,"The GPU memory budget is shared by loaded weights, runtime buffers, and the KV cache. EAGLE3's additional learned drafter weights reduce the allocator budget left for KV state. That reduction matters because KV occupancy grows with active sequences and their context lengths. However, allocator capacity is not the same as observed request occupancy, and the measured short-prompt matrix did not fail with out-of-memory errors. Memory is therefore treated here as a constraint on the feasible operating region rather than a direct explanation for every slowdown.")
    add_equation(doc,"Available KV budget = Total GPU budget - weights - runtime reserve")

    doc.add_heading("2.4 Research questions",level=2)
    add_body(doc,"RQ1 asks when EAGLE3 and Ngram stop outperforming AR as concurrency B and requested draft length k vary. The expected crossover is not a single batch threshold. A short draft may still amortize its cost at high B, while a long draft may lose earlier if its marginal accepted yield is low. The useful unit of comparison is therefore the method-by-k cell relative to its paired AR run, stratified by dataset and concurrency.")
    add_body(doc,"RQ2 asks which measured phase accounts for the change. The hypothesis for EAGLE3 is that longer drafts increase learned drafting time and target verification width, while acceptance eventually saturates or declines. The hypothesis for Ngram is different: proposal lookup remains cheap, but target verification expands even when very few proposed positions are accepted. In either case, rejection sampling is expected to be a minor component compared with drafting and verification. This hypothesis should be evaluated through absolute milliseconds and phase shares together, because shares can remain nearly constant while the entire step becomes slower.")
    add_body(doc,"RQ3 asks whether memory explains the observed crossovers. EAGLE3 is expected to reduce KV headroom because it loads drafter weights; this may constrain active concurrency or context length. If the measured short-prompt slowdown appears without allocator saturation or failed cells, memory cannot by itself explain the k8 performance loss. It may still change future behavior for longer prompts, larger active batches, or workloads that retain more requests concurrently.")

    doc.add_heading("3. Experimental setup and measurement",level=1)
    doc.add_heading("3.1 Hardware, model, and runtime",level=2)
    add_body(doc,"All full-matrix experiments use one local GeForce RTX 4060 with 8 GiB of VRAM. The target is Qwen3-8B-AWQ served through vLLM 0.32.0 with PyTorch 2.13.0+cu130 and greedy decoding. EAGLE3 uses the drafter checkpoint configured for Qwen3. Ngram uses vLLM's GPU Ngram path with prompt-lookup bounds min=2 and max=4; the requested speculative width k varies from one to eight. The target, runtime, and decoding controls are kept constant within each paired matrix. This controls several important factors but does not make the small prompt sets representative of production traffic.")
    doc.add_heading("3.2 Workloads and factorial matrix",level=2)
    add_body(doc,"The matrix uses five fixed prompts drawn from InstructCoder and five fixed prompts drawn from ShareGPT. The same five prompts repeat across the configurations; when B exceeds five, prompts cycle to fill the requested batch. Each request is capped at 48 generated tokens. For each dataset, the experiment evaluates AR and each SD method at B in {1, 2, 4, 6, 8}. EAGLE3 and Ngram each test requested k in {1, 2, 4, 6, 8}. Each cell has five measured repeats. A cell is a dataset-by-B-by-method-by-k condition, with AR represented by k=0.")
    add_table(doc,["Factor","Values","Role in the analysis"],[["Prompt set","InstructCoder (5); ShareGPT (5)","Captures two different text-source distributions; not broad population sampling"],["Concurrency B","1, 2, 4, 6, 8","Controls offered batch size and batching opportunity"],["Draft length k","1, 2, 4, 6, 8","Controls proposed width; AR uses k=0"],["Repeats","5 per cell","Measures run-to-run variation"],["Output limit","48 tokens per request","Keeps workload bounded and comparable"],["Methods","AR, EAGLE3, GPU Ngram","Pairs SD outcomes with same-method AR baselines"]],[1.15,2.0,3.4],8.2)
    add_body(doc,"For each SD method, the design contains two datasets, five concurrency settings, and five k values, giving 50 speculative cells plus ten AR cells when the paired AR cells are counted once within that method's matrix. The archived method matrices report 60 completed cells and 300 measured runs apiece. Each method has 250 SD-to-AR output comparisons: ten dataset-by-B-by-k combinations times five repeats. All recorded comparisons are token-exact in these runs. Token exactness is a useful consistency check for these deterministic settings; it does not establish general equivalence for different decoding temperatures, hardware, or sampling configurations.")
    doc.add_heading("3.3 Paired metrics and decode-step event filter",level=2)
    add_body(doc,"The main end-to-end metric is output throughput, computed as completed output tokens divided by generation elapsed time. Each reported cell speedup divides mean SD throughput by mean throughput for its paired AR cell. The runs match dataset, concurrency, repeat, and source IDs. The analysis preserves individual repeat measurements in run_summary.csv and joined per-cell ratios in algorithm_comparison.csv. Five repeats are enough to expose gross trends and some variability, but they do not support high-confidence tail-latency claims. For this reason, the report emphasizes mean ratios, direction consistency, and wide performance gaps rather than statistical significance tests.")
    add_equation(doc,"TPS = Total completed output tokens / Generation wall time")
    add_body(doc,"The raw phase logger records scheduler events during the generation window, including events associated with new requests and terminal bookkeeping. For steady-state generation cost, the analysis selects only events with new_requests=0 and scheduled_tokens>0. This rule excludes prompt prefill/admission and zero-token terminal events while retaining the raw event rows. The mean decode-only step latency is the average of the selected event wall times. The time-weighted phase share uses the same selected rows. Scheduler-wall sums remain available as a separate quantity, preserving the broader accounting boundary.")
    add_equation(doc,"Decode event s is included iff new_requests_s = 0 and scheduled_tokens_s > 0")
    add_body(doc,'The event filter matters because prompt processing can dominate a short run. We retain the full scheduler timeline in the archived data and report decode timing from the filtered events. Throughput still uses the generation wall time, so it captures the cost of the whole measured workload.')
    doc.add_heading("3.4 Memory measurements",level=2)
    add_body(doc,"Memory values are parsed from vLLM load logs. Loaded weights reflect the model load report; consumed memory reflects the reported runtime usage; KV capacity and available KV cache memory are the allocator's reported budget at initialization. These values are not sampled peak residency during every decode event. The report treats them as configuration-level capacity measurements and does not equate a lower reported KV token count with more KV traffic or more occupied KV blocks in a request.")
    doc.add_heading("3.5 Nsight diagnostic profiles",level=2)
    add_body(doc,"The EAGLE3 fine-grained case study uses a separate offline synchronous generate path with eager execution, a single InstructCoder prompt, B=1, k=2, 48 output tokens, an eight-token warmup, and one measured repeat. Nsight Systems captures process ranges and GPU launches; its built-in NVTX GPU projection and kernel-sum reports attribute work by target layer. Nsight Compute replays one matched layer-0 Marlin launch per method to collect hardware counters. The profile path disables CUDA graphs and differs from the full-matrix runtime path, so its latency is not pooled with matrix throughput.")
    add_body(doc,"A separate Ngram Nsight case uses offered concurrency 1, 4, 16, and 64 with max_num_seqs=8. It compares GPU Ngram k2 against AR and focuses on dense-kernel work per output token. At offered B64, active sequences are capped by max_num_seqs=8; B64 must not be read as an active batch of 64. This profile is an independent diagnostic workload and is not used as a direct stage-time estimate for every cell in the full matrix.")

    doc.add_heading("4. Results",level=1)
    doc.add_heading("4.1 Throughput and the crossover against AR",level=2)
    add_body(doc,"The aggregate pattern is method-specific. EAGLE3 k2 is the most robust configuration in the tested grid: it achieves approximately 1.30–1.44× throughput on InstructCoder and 1.28–1.37× on ShareGPT across B=1–8. ShareGPT at B1 has k1 as its best tested choice, but EAGLE3 k2 remains close at 1.28×. EAGLE3 does not exhibit a blanket high-concurrency failure. At B8, k2 still reaches 1.30× on InstructCoder and 1.35× on ShareGPT; k1 and k4 also remain beneficial in most B8 cells. The loss appears when speculative width is too large for its yield and cost, not simply when B is high.")
    add_figure(doc,figs[0],"Figure 1. Throughput relative to paired AR at fixed draft lengths. The full grid, including shorter Ngram drafts, appears in Figure 2.")
    add_body(doc,"The EAGLE3 crossover is visible first at k8. It is approximately at parity by B4, with 0.99× on InstructCoder and 1.00× on ShareGPT, then falls to about 0.89× at B6 for both datasets and 0.80× and 0.79× at B8. At B8, k6 is near parity (0.97× and 0.99×), whereas k2 remains substantially faster. Thus, the B effect is conditional on k: increasing B compresses the margin for long drafts, but it does not erase the benefit of a short draft within this workload.")
    add_body(doc,"Ngram's best-of-grid gains are smaller and less stable across prompt sources. The strongest B8 Ngram configurations are k1 at 1.05× for InstructCoder and 1.06× for ShareGPT. Ngram k2 is 0.95× on InstructCoder and 1.03× on ShareGPT, so even a short lookup draft crosses differently across the two five-prompt sets. At k8 and B8, Ngram falls to 0.70× and 0.67×. The lower static memory cost does not guarantee a throughput win; candidates must still be useful after target verification.")
    add_figure(doc,figs[1],"Figure 2. Complete speedup heatmaps for both methods and prompt sets. Blue indicates higher throughput than paired AR and orange indicates lower throughput. Values close to parity appear neutral.")


    doc.add_heading("4.2 Decode time and proposal yield",level=2)
    doc.add_heading("EAGLE3 with longer drafts",level=3)
    add_body(doc,"The corrected decode-only phase data show a sharp rise in EAGLE3 cost as draft length increases. For InstructCoder at B8, average decode-step time rises from 36.17 ms at k2 to 70.34 ms at k8, an increase of 94.5%. Drafting rises from 6.10 to 23.97 ms, approximately 3.93 times the k2 value. Verification rises from 22.64 to 38.22 ms, a 68.8% increase. Sampling/rejection remains below one millisecond, moving from 0.59 to 0.67 ms. Other increases only from 6.84 to 7.48 ms. The penalty is therefore concentrated in proposal generation and target verification rather than in rejection bookkeeping.")
    add_figure(doc,figs[2],"Figure 3. Decode-only phase cost at B8. The eight stacked columns show both datasets, both methods, and k2 versus k8; numbers are mean milliseconds per eligible scheduler event.")
    add_figure(doc,figs[3],"Figure 4. EAGLE3 phase shares for InstructCoder B8. Wider drafts shift the composition from a verification-dominated step toward a much larger drafting share, while verification remains the largest single component.",width=5.2)
    add_body(doc,"The phase shares provide a complementary view. From k2 to k8, drafting grows from about 16.9% to 34.1% of mean decode-step time, while verification decreases from about 62.6% to 54.3% as a share even though its absolute milliseconds rise. This answers an important interpretive question: verification's share need not increase for verification cost to become a bottleneck. The denominator, total step time, grows faster because drafting expands markedly. The system is paying more for both proposal and target checking, but the proposal yield falls at the same time.")
    add_body(doc,'At B8 on InstructCoder, the EAGLE3 acceptance fraction falls from 43.1% at k2 to 13.2% at k8. Across the same five repeats, the proposed count increases from 2,080 to 7,496, while the accepted count increases from 896 to 992. The larger draft therefore produces 96 more accepted positions at the cost of 5,416 extra proposals. In the same comparison, throughput falls from 1.30× to 0.80× AR. Reporting counts alongside rates matters because a fall in acceptance fraction can coexist with a rise in the total number accepted.')
    doc.add_heading("Verification cost in Ngram",level=3)
    add_body(doc,"Ngram's timing profile looks different. At B8, drafting consumes only about 0.3–0.5% of decode-step time in both datasets, whereas verification is roughly 74–83%. From k2 to k8, Ngram decode-step time rises from 32.32 to 48.47 ms on InstructCoder, a 50% increase, and from 29.23 to 47.53 ms on ShareGPT, a 63% increase. Verification remains the dominant component and its share increases by about eight percentage points. The method does not spend appreciable time executing a learned draft network; it spends time verifying proposals whose realized acceptance is very low.")
    add_body(doc,"Across concurrency and repeats, pooled Ngram accepted proposed-position rates fall from 7.7% at k2 to 2.5% at k8 for InstructCoder, and from 3.4% to 1.0% for ShareGPT. These pooled values should not be mistaken for B8-only acceptance or a direct fraction of final output tokens. At B8, Ngram's k2-to-k8 throughput speedup falls from 0.95× to 0.70× on InstructCoder and from 1.03× to 0.67× on ShareGPT. A low drafting share therefore does not imply low SD overhead overall. The target can still execute a wide verification pass for proposals that contribute little accepted output.")
    add_figure(doc,figs[4],"Figure 5. Accepted proposal-position yield at B8 by requested k. Ngram starts from a lower acceptance fraction on both traces. The denominator is the number of proposed positions.")

    doc.add_heading("How concurrency changes the comparison",level=3)
    add_body(doc,'Concurrency changes the amount of work in each scheduler iteration and the baseline against which speculation competes. In the InstructCoder EAGLE3 sweep, AR throughput rises from 32.4 to 192.9 tokens/s from B1 to B8, a 5.95× increase. EAGLE3 k2 rises from 46.6 to 250.9 tokens/s, a 5.39× increase. As a result, its relative advantage narrows from 1.44× to 1.30× even as it emits more tokens per second. For EAGLE3 k8, verification time per decode step rises from 21.87 to 38.22 ms over the same concurrency interval (+74.7%). In paired AR, the corresponding target-forward time rises from 22.97 to 24.60 ms (+7.1%). The two methods execute different amounts of work within each step. A phase share cannot capture that difference because each share uses its own step time as the denominator.')

    doc.add_heading("4.3 Memory and KV cache capacity",level=2)
    add_body(doc,"On the 8 GiB card, the EAGLE3 drafter imposes a visible static memory cost. The target loads about 5.71 GiB of weights in AR and Ngram runs. EAGLE3 reports about 6.45 GiB, approximately 0.74 GiB more. Runtime consumed memory is roughly 5.84 GiB for AR and 6.59 GiB with EAGLE3 in the cited B1 logs. Since the physical budget is fixed, this extra footprint reduces the space that vLLM can allocate to KV state and runtime reserve.")
    add_figure(doc,figs[5],"Figure 6. Loaded weights and reported KV allocator capacity at B1. EAGLE3's learned drafter expands the static footprint and leaves substantially less KV capacity; Ngram's weight footprint is close to AR.")
    add_body(doc,"The reported KV budget falls from roughly 1.00–1.02 GiB for AR to about 0.25–0.26 GiB for many EAGLE3 cells. In token terms, AR reports around 7.3–7.4 thousand tokens, while EAGLE3 typically reports 1.7–1.8 thousand. Ngram generally reports about 6.0–7.2 thousand tokens because it adds no separate learned drafter checkpoint. The difference is large enough to matter when context length or active sequence count grows. It can constrain which offered batches are realizable and how much prefix state can be retained.")
    add_body(doc,"The current matrix does not support the stronger claim that memory pressure caused the measured k8 slowdown. All selected short-prompt matrix cells completed, and no reported cell is identified as an out-of-memory failure. The lower EAGLE3 KV budget is a structural capacity disadvantage that may define the next failure boundary at longer context or higher realized concurrency. The observed k8 regression within completed cells is better directly explained by the phase and yield data: more draft and verification work accompanies sharply lower accepted yield. Memory and computation interact, but the present observations do not show that KV saturation is the proximate cause of those timing changes.")

    doc.add_heading("5. Profiling target calls layers and kernels",level=1)
    doc.add_heading("5.1 Fewer sequential target rounds",level=2)
    add_body(doc,"The matched B1 profile measures one InstructCoder prompt and 48 output tokens. AR completes in 2.193 s; EAGLE3 k2 completes in 1.733 s, a 1.27× speedup and 21.0% lower wall latency. AR makes 48 target-forward calls. EAGLE3 makes 29 target-forward calls and 58 draft-forward calls. Its decode trace contains 28 steps that each schedule three tokens, plus a 133-token prefill and a zero-token terminal event. This profile illustrates the intended mechanism: EAGLE3 reduces the count of sequential target rounds by verifying multiple candidate tokens at a time.")
    add_figure(doc,figs[6],"Figure 7. Work added and work avoided in the matched B1 profile. Target forward count declines, but draft forwards are introduced and the total kernel-duration sum rises.")
    add_body(doc,"The GPU kernel-duration sum for target-forward ranges falls from 742.6 ms to 552.6 ms, a 25.6% reduction. EAGLE3 adds 463.9 ms of draft-forward kernel duration. The sum across all kernel instances in the measured interval rises from 966.3 to 1,266.5 ms, or 31.1%. These duration sums are not wall-clock critical-path time. GPU kernels may overlap, and summing durations across nested NVTX ranges can double-count work. The end-to-end latency win is consistent with fewer serial target rounds despite higher total accumulated GPU work. It is not evidence that EAGLE3 reduces all computational work.")
    add_body(doc,"The ratio of 48 output tokens to 29 target-forward calls is 1.66 output tokens per target forward in this run. It is not an acceptance rate. The runner did not export the per-step acceptance accumulator because it was process-local under WSL's spawn model. We therefore do not infer acceptance from this ratio, and we do not combine the profile's 1.27× single-prompt latency ratio with the matrix's five-prompt throughput means as if they were the same sample. Each trace answers a separate question: the matrix locates crossovers; the diagnostic trace demonstrates a plausible work-reallocation mechanism.")
    doc.add_heading("5.2 Layer attribution",level=2)
    add_body(doc,"Nsight Systems attributes target work across all 36 decoder layers. Layer 0 has the largest projected target-layer GPU time in both methods, but it represents only 3.99% of the AR target-layer projections and 4.23% of the EAGLE3 projections. Its projected time is 67.887 ms for AR and 36.525 ms for EAGLE3 in the measured decode window. The small fraction indicates that target work is distributed through the repeated decoder stack. It does not identify a single anomalous layer as the bottleneck.")
    add_figure(doc,figs[7],"Figure 8. Nsight Systems target-layer GPU projections across the 36-layer stack. The profile is one matched single-prompt diagnostic; projections are not additive across nested ranges.")
    add_body(doc,"Within layer 0, the leading operator family is the AWQ Marlin quantized linear projection. Nsight's kernel-sum report attributes 18.819 ms across 188 Marlin launches in AR and 11.997 ms across 112 launches in EAGLE3. Mean launch durations are about 100.1 and 107.1 microseconds, respectively. MLP child ranges account for 14.305 ms across 94 launches in AR and 9.046 ms across 56 launches in EAGLE3. These aggregate means are descriptive because token shapes vary during verification. They do not demonstrate a general per-launch speedup under SD.")
    doc.add_heading("5.3 NCU counters and the target operator",level=2)
    add_body(doc,"Nsight Compute replays one selected matching layer-0 Marlin launch for each method. The selected launch durations are 56.70 microseconds for AR and 56.61 microseconds for EAGLE3. SM throughput is 24.19% versus 24.24%; active warps are 16.66% for both; tensor HMMA pipe utilization is 7.90% versus 7.91%; DRAM throughput is 57.85 versus 58.01 GB/s; and L2 throughput is 37.21% versus 37.33%. These values are nearly indistinguishable within this one matched comparison.")
    add_figure(doc,figs[8],"Figure 9. Selected NCU metrics for one matched target kernel launch per method. The close values support a call-count interpretation but are not a method-wide operator distribution.")
    add_body(doc,"The kernel evidence supports a specific, restrained claim: in this case, EAGLE3's gain is associated with fewer repeated target-model rounds, not with a faster instance of the selected target operator. The modest SM and tensor-pipe values and approximately 58 GB/s measured DRAM rate are not sufficient to label the launch as generally compute-bound or bandwidth-bound. A one-launch sample, chosen from one layer and one input shape, cannot establish a global bottleneck classification. Such a diagnosis requires repeated launches over representative shapes, multiple layers, and relevant memory and occupancy counters.")
    doc.add_heading("5.4 Independent Ngram kernel profile",level=2)
    add_body(doc,"The separate GPU Ngram Nsight profile adds a complementary, but non-combinable, view. Across its offered concurrency settings, dense Marlin, CUTLASS, and GEMVX kernels account for about 91–95% of cumulative kernel duration; Marlin alone contributes approximately 73–76%. Ngram lookup and rejection kernels together remain below 0.1%. Dense-kernel duration per output token falls from 18.91 to 8.03 ms at B1, from 5.20 to 2.40 ms at B4, and from about 2.89 to 1.51 ms at offered B16. At offered B64 it is 2.88 ms for AR and 1.53 ms for Ngram. Since max_num_seqs is eight, offered B64 is not an active batch of 64. These values belong to the separate profile workload and should not be substituted for the full matrix's scheduler phases.")

    doc.add_heading("6. Discussion and implications",level=1)
    doc.add_heading("6.1 A break even condition for decode throughput",level=2)
    add_body(doc,"Compare the mean output tokens committed per decode iteration, P, with the mean wall time per iteration, T. Over a matched decode interval, the ratio of total output tokens to total decode time equals P divided by T. Speculation raises decode throughput when its relative progress per iteration exceeds its relative time per iteration. Apply the comparison to committed tokens, including tokens emitted directly by the target, and use matched workloads and consistent timing boundaries.")
    add_equation(doc,"P_SD / P_AR > T_SD / T_AR")
    add_body(doc,"This condition links the sweep to the profiles. The InstructCoder B8 k8 EAGLE3 configuration accepts slightly more proposals across the five repeats than k2, but the wider draft nearly doubles step time. Ngram removes most proposer cost, yet the verifier still accounts for about four-fifths of B8 k8 step time. These observations motivate adapting k using committed progress and elapsed step time jointly, with available KV headroom as a separate feasibility check. Prefill, queueing, and other work outside the filtered decode interval still belong in an end-to-end throughput comparison.")
    doc.add_heading("6.2 Comparison with the H100 study",level=2)
    add_body(doc,"The supplied MLSys paper evaluates production vLLM across more workloads, methods, and larger batches than this local study. Its abstract and results emphasize three points relevant here: verification can dominate SD execution; acceptance length varies by output position, request, and dataset; and observed speedup can be substantially below theoretical upper bounds. It also reports diminishing speedup as batch size increases for its evaluated settings. The present 4060 matrix agrees with the need to reason about the joint costs and yield, and with the observation that a single global SD performance number is inadequate.")
    add_body(doc,"The comparison is directional, not a controlled replication. The paper's H100 experiments use a larger device, different workload coverage, larger batch ranges, and different model/runtime/profiling conditions. This study uses Qwen3-8B-AWQ on one RTX 4060, B no larger than eight, two fixed five-prompt traces, and an explicit residual phase category. The local phase boundary for drafting and other is not guaranteed to match the paper's Figure 3 buckets. Consequently, the measured 4060 phase percentages should not be compared numerically with H100 percentages as if only the GPU changed.")
    add_body(doc,"The most defensible hardware-level insight is narrower: SD changes the number and width of target invocations, while hardware changes the cost of those invocations and the memory region in which they can run. On the 4060, EAGLE3 k2 yields a stable benefit over B1–B8, but its larger k settings cross below AR by B6–B8. Whether the same k crossover occurs on a datacenter GPU depends on the relative marginal costs and acceptance trajectory. A proper cross-hardware study must hold model, method, prompt set, output cap, runtime version, k, and realized active batch constant, and report both absolute performance and SD/AR ratio.")

    doc.add_heading("6.3 Limitations",level=2)
    add_body(doc,"The prompt sample is small by design. Five fixed InstructCoder prompts and five fixed ShareGPT prompts support a reproducible screening study, not a population-level estimate of how arbitrary coding or chat traffic behaves. At B>5, the prompts are cycled to fill the batch, so the effective diversity remains five examples. The acceptance distribution can vary greatly across prompts and token positions; averages may mask requests with very high or very low yield. More independent prompts and longer traces are required before claiming workload-general optimal k values.")
    add_body(doc,"Output length is capped at 48 tokens, which limits the portion of long-generation behavior captured and may reduce the role of growing context in KV use. The reported memory values are load-time allocator budgets rather than per-request occupancy traces. They cannot reveal whether individual sequences approached their cache allocation, whether blocks were preempted, or how prefix sharing affected use. Similarly, offered concurrency is not automatically equal to realized active concurrency at each step; scheduler traces should be used to report both values.")
    add_body(doc,"The macro phase ranges are scheduler-level measurements. `Other` is a residual and may include Python/runtime dispatch, scheduler work, synchronization gaps, and uninstrumented operations. It should not be equated with GPU idle time or a single kernel family. The mean over decode events differs from a total-time-weighted phase share. The corrected event filter is explicit, but timer boundaries still differ from those used in the H100 paper. Numerical comparison of phase shares across those studies would therefore be unsound without boundary calibration.")
    add_body(doc,"The fine-grained EAGLE3 profile is one sample, one repeat, B1, k2, eager mode, and a synchronous offline-generation path. It is valuable for tracing layer and kernel behavior but does not reproduce the matrix's execution path, which uses the ordinary matrix runner and CUDA graph behavior. NCU replays the selected kernel and perturbs execution; only one launch per method was collected. The independent Ngram trace has a different offered batch range and an active-sequence cap of eight. Neither profile estimates a distribution across prompts, B values, or draft widths.")

    doc.add_heading("6.4 Follow up experiments",level=2)
    add_body(doc,"Extend workload coverage with more independent prompts. The full 60-cell matrices are complete, but the five-prompt design should be widened with independent prompt strata grouped by input length, output length, and measured proposal yield. Each new prompt should be paired across AR and SD with the same repeat IDs and generation controls. Reports should include both per-prompt distributions and aggregate means so that a strong prompt does not conceal a failure mode on another prompt.")
    add_body(doc,"Instrument acceptance and active batch in the same unprofiled timing run. For each request and verifier step, record the number of candidates proposed, accepted length, output tokens advanced, active sequences, scheduled tokens, KV blocks allocated, preemption or recompute events, and per-phase wall time. Then derive dense verification work per accepted output token and marginal accepted tokens per millisecond of draft work. These linked measurements would test whether the k8 failure is explained by falling acceptance, growing verification width, drafter cost, or an interaction among all three.")
    add_body(doc,"Capture Nsight traces at the measured crossover. Select B4/B6/B8 and k2/k6/k8 for both EAGLE3 and Ngram, using matched prompts and the same model path as the matrix. Use Nsight Systems to identify critical-path ranges and kernel launch count; use Nsight Compute on a small set of representative target verification shapes and EAGLE3 draft kernels. Collect repeated launches across shape classes and report distributions, DRAM and L2 traffic, occupancy, tensor-pipe activity, and achieved throughput. Keep NCU counter collection separate from latency timing because replay perturbs the run.")
    add_body(doc,"Repeat the matched configurations on a datacenter GPU. Run the same target checkpoint, drafter, prompt set, output cap, runtime family, concurrency, k, and active-batch trace on the RTX 4060 and a datacenter GPU. If exact software matching is impossible, quantify each deviation and avoid labeling the result a hardware-only effect. Memory should be controlled by reporting both available KV budget and actual occupancy. The principal test is whether the accepted-progress-versus-cost frontier shifts with hardware, and which term causes the shift.")
    add_body(doc,"A final system experiment should evaluate adaptive k selection. The matrix suggests that fixed k is an imperfect policy: EAGLE3's short k is robust, while Ngram's best width varies by dataset and concurrency. An online policy could use recent acceptance length, per-phase latency, and available KV headroom to choose among candidate widths or suspend speculation when expected accepted progress falls below its cost. Such a policy should be evaluated against a fixed-k oracle and against no speculation, with decision overhead included in end-to-end latency.")

    doc.add_heading("7. Conclusion",level=1)
    doc.add_heading("Short drafts preserve the throughput advantage",level=2)
    add_body(doc,"The concurrency at which speculation stops paying off depends on draft length and method. In the sweep, EAGLE3 k2 sustains 1.28–1.44× paired AR throughput across both prompt sets and all tested concurrency levels. At B8, k8 falls to 0.79–0.80× for EAGLE3 and 0.67–0.70× for Ngram.")
    doc.add_heading("Long drafts raise verification cost with modest gains in accepted work",level=2)
    add_body(doc,"Verification makes long drafts expensive in both methods, and EAGLE3 also pays for neural drafting. At InstructCoder B8, increasing EAGLE3 from k2 to k8 raises mean decode-step time from 36.17 to 70.34 ms. Across five repeats, 5,416 extra proposals yield 96 extra accepted positions. For Ngram k8 at B8, verification consumes about 83% of the decode step on both prompt sets.")
    doc.add_heading("Speculation saves target rounds in the matched profile",level=2)
    add_body(doc,"The B1 Nsight comparison shows that EAGLE3 can finish generation sooner by advancing more output tokens per target forward. It reduces target forwards from 48 to 29, while one matched Marlin launch takes 56.70 microseconds in AR and 56.61 microseconds in EAGLE3. This mechanism was observed at the profiled B1 k2 point.")
    doc.add_heading("Drafter weights reduce the room for concurrent context",level=2)
    add_body(doc,"A learned drafter uses memory that could otherwise hold KV state. At InstructCoder B1, EAGLE3 adds about 0.74 GiB of weights and reduces reported KV capacity from 7,392 to 1,776 tokens. The short-prompt sweep completed, so longer-context runs are needed to determine where reduced capacity starts to affect active concurrency and throughput.")
    add_body(doc,"The next experiment should record committed tokens, verifier width, active sequences, and elapsed decode time together near the crossover. Those measurements would test whether adjusting draft length as workload conditions change can preserve the throughput advantage.")

    doc.add_heading("References",level=1)
    references=[
      "[1] Liu, X., Yu, J., Park, J., Stoica, I., and Cheung, A. Speculative Decoding: Performance or Illusion? Proceedings of the 9th Conference on Machine Learning and Systems (MLSys), 2026.",
      "[2] Leviathan, Y., Kalman, M., and Matias, Y. Fast Inference from Transformers via Speculative Decoding. Proceedings of the 40th International Conference on Machine Learning, PMLR 202, 2023.",
      "[3] Chen, C. et al. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv preprint arXiv:2302.01318, 2023.",
      "[4] Kwon, W. et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. Proceedings of the 29th Symposium on Operating Systems Principles, 2023.",
      "[5] vLLM Project. vLLM inference engine, version 0.32.0. Runtime used for the archived matrix experiments.",
      "[6] NVIDIA. Nsight Systems User Guide and Nsight Compute Profiling Guide. Used for the separate diagnostic profiles described in this report.",
      "[7] Speculative decoding profiling repository. Archived inputs, scripts, raw outputs, analysis tables, Nsight artifacts, and reports. See the repository README and experiment-specific result directories."
    ]
    for ref in references:
        p=doc.add_paragraph(ref); p.paragraph_format.left_indent=Inches(.28); p.paragraph_format.first_line_indent=Inches(-.28); p.paragraph_format.space_after=Pt(5)
    doc.add_heading("Data and reproducibility",level=1)
    add_body(doc,"The analysis is reproducible from the archived per-run JSON, timing traces, and memory logs under experiments/sd_algorithm_sweep/results. The unified matrix comparison is algorithm_comparison.csv. The refreshed event-level phase analysis is stored in each method's per_step_timing.csv, run_summary.csv, and cell_summary.csv. The separate EAGLE3 layer and kernel case study is documented under experiments/qwen3_layer_kernel_profile/results. The measurements are specific to the recorded hardware, software versions, prompts, and decoding parameters; reruns on another host may produce different timings.")

    OUT.parent.mkdir(parents=True,exist_ok=True)
    doc.core_properties.title="Performance Limits of Speculative Decoding on the RTX 4060"
    doc.core_properties.subject="Academic-style analysis of AR, EAGLE3, and Ngram performance and profiling on RTX 4060"
    doc.core_properties.author="Speculative Decoding Research"
    doc.save(OUT)
    package = OUT.with_suffix(".tmp")
    cjk = re.compile(r"[\u3400-\u9fff]")
    with ZipFile(OUT) as source, ZipFile(package, "w", ZIP_DEFLATED) as target:
        for entry in source.infolist():
            content = source.read(entry)
            if entry.filename == "word/theme/theme1.xml":
                theme = content.decode("utf-8")
                theme = re.sub(r'typeface="[^"]*"', lambda match: 'typeface="Arial"' if cjk.search(match[0]) else match[0], theme)
                content = theme.encode("utf-8")
            if entry.filename == "word/fontTable.xml":
                fonts = etree.fromstring(content)
                for face in fonts.findall(qn("w:font")):
                    if cjk.search(face.get(qn("w:name"), "")):
                        fonts.remove(face)
                content = etree.tostring(fonts, encoding="UTF-8", xml_declaration=True)
            target.writestr(entry, content)
    package.replace(OUT)
    words=re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b", " ".join(p.text for p in doc.paragraphs)+" "+" ".join(c.text for t in doc.tables for row in t.rows for c in row.cells))
    print(f"Built {OUT}; body word count including headings, tables, captions, and references: {len(words)}; figures: {len(figs)}")


if __name__=="__main__":
    build_document()
