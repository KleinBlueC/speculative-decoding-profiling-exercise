#!/usr/bin/env python3
"""Build an English integrated SD performance and profiling report."""
import argparse, csv
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.graphics.shapes import Drawing, String, Line, Circle, Rect
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/"experiments"/"sd_algorithm_sweep"
RES=BASE/"results"/"unified_30prompt_matrix"/"benchmark"
EAGLE=RES/"eagle3"; NGRAM=RES/"ngram"; SUMMARY=RES/"summary"
PROFILE=ROOT/"experiments"/"qwen3_layer_kernel_profile"/"results"
OUT=ROOT/"output"/"pdf"/"SD_When_Why_Profile_Bottleneck_Report.pdf"
NAVY="#14263D"; BLUE="#277DA1"; TEAL="#43AA8B"; ORANGE="#F8961E"; RED="#D1495B"; MUTED="#637381"; GRID="#DCE3EA"; PALE="#F3F6F9"; INK="#243447"

def rows(path):
    with path.open(newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def col(s): return colors.HexColor(s)
def para(s,style): return Paragraph(s,style)
def table(data,widths,fs=8):
    t=Table(data,colWidths=widths,repeatRows=1)
    st=[("FONTNAME",(0,0),(-1,-1),"Helvetica"),("FONTSIZE",(0,0),(-1,-1),fs),("LEADING",(0,0),(-1,-1),fs+2),
        ("TEXTCOLOR",(0,0),(-1,-1),col(INK)),("GRID",(0,0),(-1,-1),.35,col(GRID)),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),("TOPPADDING",(0,0),(-1,-1),5),
        ("BOTTOMPADDING",(0,0),(-1,-1),5),("BACKGROUND",(0,0),(-1,0),col(NAVY)),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold")]
    for i in range(2,len(data),2): st.append(("BACKGROUND",(0,i),(-1,i),col(PALE)))
    t.setStyle(TableStyle(st)); return t

def line_drawing(title,series,xlabels,ymin,ymax,ref=1.0,ylabel="Speedup"):
    w,h=720,310; d=Drawing(w,h); l,r,b,t=65,575,42,245
    d.add(String(12,292,title,fontName="Helvetica-Bold",fontSize=14,fillColor=col(NAVY)))
    for i in range(6):
        v=ymin+(ymax-ymin)*i/5; y=b+(t-b)*i/5
        d.add(Line(l,y,r,y,strokeColor=col(GRID),strokeWidth=.7))
        d.add(String(20,y-3,f"{v:.1f}",fontSize=8,fillColor=col(MUTED)))
    if ref is not None and ymin<=ref<=ymax:
        y=b+(ref-ymin)/(ymax-ymin)*(t-b); d.add(Line(l,y,r,y,strokeColor=col(RED),strokeWidth=1.2,dashArray=[4,3]))
    xs=[l+i*(r-l)/(len(xlabels)-1) for i in range(len(xlabels))]
    for x,label in zip(xs,xlabels):
        d.add(Line(x,b,x,b-3,strokeColor=col(INK))); d.add(String(x-6,b-16,str(label),fontSize=8,fillColor=col(INK)))
    palette=[BLUE,ORANGE,TEAL,RED]
    for j,(name,vals) in enumerate(series.items()):
        c=col(palette[j%len(palette)])
        pts=[(x,b+(v-ymin)/(ymax-ymin)*(t-b)) for x,v in zip(xs,vals)]
        for (x1,y1),(x2,y2) in zip(pts,pts[1:]): d.add(Line(x1,y1,x2,y2,strokeColor=c,strokeWidth=2))
        for x,y in pts: d.add(Circle(x,y,3.2,fillColor=c,strokeColor=colors.white))
        yy=280-j*15; d.add(Line(590,yy,610,yy,strokeColor=c,strokeWidth=2)); d.add(String(615,yy-3,name,fontSize=7,fillColor=col(INK)))
    d.add(String(8,154,ylabel,fontSize=8,fillColor=col(INK),angle=90))
    d.add(String(290,8,"Concurrency B or draft length k",fontSize=8,fillColor=col(INK)))
    return d

def bar_drawing(title,labels,series,maxv,unit="ms",stacked=False):
    w,h=720,320; d=Drawing(w,h); l,r,b,t=70,690,50,245
    d.add(String(12,294,title,fontName="Helvetica-Bold",fontSize=13,fillColor=col(NAVY)))
    for i in range(6):
        y=b+(t-b)*i/5; v=maxv*i/5
        d.add(Line(l,y,r,y,strokeColor=col(GRID),strokeWidth=.7))
        d.add(String(20,y-3,f"{v:.0f}",fontSize=8,fillColor=col(MUTED)))
    colorset=[BLUE,RED,ORANGE,"#9AA8B5",TEAL]
    gw=(r-l)/len(labels); bw=min(40,gw/(len(series)+1))
    for gi,label in enumerate(labels):
        cx=l+(gi+.5)*gw; d.add(String(cx-16,b-16,str(label),fontSize=7,fillColor=col(INK)))
        ybase=b
        for si,(name,vals) in enumerate(series.items()):
            v=vals[gi]; height=v/maxv*(t-b); c=col(colorset[si%len(colorset)])
            if stacked:
                d.add(Rect(cx-bw/2,ybase,bw,height,fillColor=c,strokeColor=c))
                if v>0: d.add(String(cx-bw/2+2,ybase+height/2-2,f"{v:.1f}",fontSize=6,fillColor=colors.white))
                ybase+=height
            else:
                x=cx-len(series)*bw/2+si*bw; d.add(Rect(x,b,bw-2,height,fillColor=c,strokeColor=c))
                if height>15: d.add(String(x,b+height+3,f"{v:.1f}",fontSize=6,fillColor=col(INK)))
    for si,name in enumerate(series):
        x=l+si*145; y=20; c=col(colorset[si%len(colorset)])
        d.add(Rect(x,y,9,9,fillColor=c,strokeColor=c)); d.add(String(x+13,y+1,name,fontSize=7,fillColor=col(INK)))
    return d

def footer(c,doc):
    w,h=landscape(letter); c.saveState(); c.setStrokeColor(col(GRID)); c.line(34,32,w-34,32)
    c.setFont("Helvetica",8); c.setFillColor(col(MUTED)); c.drawString(36,18,"Speculative Decoding | Integrated Performance and Profiling Study")
    c.drawRightString(w-36,18,str(doc.page)); c.restoreState()

def build(appendix=True):
    comp=rows(SUMMARY/"algorithm_comparison.csv")
    e3=rows(EAGLE/"cell_summary.csv"); ng=rows(NGRAM/"cell_summary.csv")
    steps=rows(EAGLE/"per_step_timing.csv")+rows(NGRAM/"per_step_timing.csv")
    layer=rows(PROFILE/"layer_gpu_breakdown.csv")
    st=getSampleStyleSheet()
    st.add(ParagraphStyle(name="T",parent=st["Title"],fontName="Helvetica-Bold",fontSize=29,leading=35,textColor=col(NAVY),alignment=0,spaceAfter=14))
    st.add(ParagraphStyle(name="H",parent=st["Heading1"],fontName="Helvetica-Bold",fontSize=18,leading=23,textColor=col(NAVY),spaceAfter=8))
    st.add(ParagraphStyle(name="H2x",parent=st["Heading2"],fontName="Helvetica-Bold",fontSize=12,leading=16,textColor=col(BLUE),spaceBefore=6,spaceAfter=4))
    st.add(ParagraphStyle(name="B",parent=st["BodyText"],fontName="Helvetica",fontSize=9,leading=13,textColor=col(INK),spaceAfter=7))
    st.add(ParagraphStyle(name="S",parent=st["BodyText"],fontName="Helvetica",fontSize=7.5,leading=10,textColor=col(MUTED),spaceAfter=4))
    st.add(ParagraphStyle(name="Cap",parent=st["BodyText"],fontName="Helvetica-Oblique",fontSize=8,leading=10,textColor=col(MUTED),alignment=1,spaceAfter=5))
    st.add(ParagraphStyle(name="Call",parent=st["BodyText"],fontName="Helvetica-Bold",fontSize=12,leading=16,textColor=col(NAVY),backColor=col("#EAF3F6"),borderColor=col(BLUE),borderWidth=1,borderPadding=8,spaceAfter=9))
    OUT.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(OUT),pagesize=landscape(letter),leftMargin=38,rightMargin=38,topMargin=38,bottomMargin=42,title="When and Why Speculative Decoding Stops Paying Off",author="Speculative Decoding Research")
    W=landscape(letter)[0]-76; story=[]
    story += [Spacer(1,.55*inch),para("When Does Speculative Decoding<br/>Stop Paying Off?",st["T"]),
      para("A unified AR, EAGLE3, and Ngram study of end-to-end performance, phase costs, memory, and GPU bottlenecks on an RTX 4060",st["B"]),
      para("Research narrative: WHEN gains disappear, WHY they disappear, and what profiling reveals about the bottleneck.",st["Call"])]
    cover=Table([["60","60","300","250/250"],["Completed cells per SD method","Dataset x B x k cells","Measured repeats per method","Token-exact SD/AR checks"]],colWidths=[W/4]*4,rowHeights=[.45*inch,.5*inch])
    cover.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),col(NAVY)),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,0),20),("BACKGROUND",(0,1),(-1,1),col(PALE)),("FONTSIZE",(0,1),(-1,1),8),("ALIGN",(0,0),(-1,-1),"CENTER"),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("GRID",(0,0),(-1,-1),.5,col(GRID))]))
    story += [cover,Spacer(1,.3*inch),para("Scope: five fixed InstructCoder prompts and five fixed ShareGPT prompts; B=1/2/4/6/8; k=1/2/4/6/8; five repeats; up to 48 output tokens. Fine-grained Nsight results are separate diagnostic workloads and are labeled accordingly.",st["B"]),PageBreak()]

    story += [para("Executive synthesis",st["H"]),para("SD is a cost-yield trade. It wins when fewer serial target-model rounds outweigh proposal and verification work. EAGLE3 k2 is the most reliable win; long drafts cross below AR at high concurrency. Ngram proposals are cheap to generate, but low-yield candidates still consume target verification.",st["B"])]
    for tag,txt in [
      ("WHEN","EAGLE3 k2 stays at 1.28-1.44x across both traces and B1-B8. EAGLE3 k8 is 0.89x at B6 and 0.79-0.80x at B8. Ngram k8 falls to 0.67-0.70x at B8."),
      ("WHY","At InstructCoder B8, EAGLE3 k2 to k8 step time rises 68.6%, while accepted proposed-token fraction drops 43.1% to 13.2%. Ngram step time rises 36-55% at B8 as proposal acceptance declines."),
      ("BOTTLENECK","Macro timing is verification-heavy; EAGLE3 adds drafter work at high k. A separate Nsight case study finds target dense-matrix kernels dominate cumulative GPU work. Sampling and Ngram bookkeeping are small."),
      ("MEMORY","EAGLE3 adds about 0.74 GiB static weights and reduces reported KV capacity. This limits context/concurrency headroom, but the measured short-context sweep did not OOM.")]:
        t=Table([[tag,txt]],colWidths=[1.15*inch,W-1.15*inch]); t.setStyle(TableStyle([("BACKGROUND",(0,0),(0,0),col(BLUE)),("TEXTCOLOR",(0,0),(0,0),colors.white),("FONTNAME",(0,0),(0,0),"Helvetica-Bold"),("BACKGROUND",(1,0),(1,0),col(PALE)),("FONTSIZE",(0,0),(-1,-1),9),("LEADING",(0,0),(-1,-1),13),("GRID",(0,0),(-1,-1),.4,col(GRID)),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7)]))
        story += [t,Spacer(1,6)]
    story += [PageBreak()]

    best={}
    for ds,label in (("instructcoder","IC"),("sharegpt","SG")):
      for alg,key in (("EAGLE3","eagle3_speedup_vs_paired_ar"),("Ngram","ngram_speedup_vs_paired_ar")):
        best[f"{alg} {label}"]=[max(float(r[key]) for r in comp if r["dataset"]==ds and int(r["concurrency"])==b) for b in (1,2,4,6,8)]
    story += [para("1. WHEN: End-to-end gains depend on method, k, and concurrency",st["H"]),
      para("Each point below selects the best tested k independently. EAGLE3 leads the best-of-grid comparison at every dataset/concurrency point; this is not a universal ranking beyond this workload.",st["B"]),
      line_drawing("Best measured throughput speedup by concurrency",best,[1,2,4,6,8],.6,1.6,1.0),
      para("Figure 1. Best-of-tested-k speedup against each method's paired AR baseline.",st["Cap"])]
    tbl=[["Dataset","B","Best EAGLE3","Best Ngram"]]
    for ds,label in (("instructcoder","InstructCoder"),("sharegpt","ShareGPT")):
      for b in (1,2,4,6,8):
        rr=[r for r in comp if r["dataset"]==ds and int(r["concurrency"])==b]
        a=max(rr,key=lambda r:float(r["eagle3_speedup_vs_paired_ar"])); n=max(rr,key=lambda r:float(r["ngram_speedup_vs_paired_ar"]))
        tbl.append([label,str(b),f"k{a['k']}: {float(a['eagle3_speedup_vs_paired_ar']):.2f}x",f"k{n['k']}: {float(n['ngram_speedup_vs_paired_ar']):.2f}x"])
    story += [PageBreak(),para("Best-of-grid speedup summary",st["H"]),para("The selected k can differ by algorithm, dataset, and concurrency.",st["B"]),table(tbl,[1.7*inch,.5*inch,1.9*inch,1.9*inch],8),PageBreak()]

    b8={}
    for ds,label in (("instructcoder","IC"),("sharegpt","SG")):
      for alg,key in (("EAGLE3","eagle3_speedup_vs_paired_ar"),("Ngram","ngram_speedup_vs_paired_ar")):
        b8[f"{alg} {label}"]=[float(next(r for r in comp if r["dataset"]==ds and int(r["concurrency"])==8 and int(r["k"])==k)[key]) for k in (1,2,4,6,8)]
    story += [para("2. WHEN: Draft length moves the crossover",st["H"]),
      para("The clearest shared failure region is k8 at B6-B8. EAGLE3 k2 remains beneficial at B8, so concurrency alone is insufficient to predict failure.",st["B"]),
      line_drawing("B8 throughput speedup versus draft length",b8,[1,2,4,6,8],.5,1.6,1.0),
      para("Figure 2. B8 speedup versus k; values above 1.0 favor SD.",st["Cap"]),
      para("At B8, EAGLE3 k8 is 0.79-0.80x and Ngram k8 is 0.67-0.70x. EAGLE3 k2 remains 1.30-1.35x. Ngram's best B8 k varies by dataset, indicating proposal-yield sensitivity.",st["Call"]),PageBreak()]

    for ds,label in (("instructcoder","InstructCoder"),("sharegpt","ShareGPT")):
      story += [para(f"3. Full speedup matrix: {label}",st["H"]),para("Each value is SD throughput divided by its paired AR throughput. Values above 1.00 favor SD.",st["B"])]
      for alg,key in (("EAGLE3","eagle3_speedup_vs_paired_ar"),("Ngram","ngram_speedup_vs_paired_ar")):
        data=[[f"{alg} / B","k1","k2","k4","k6","k8"]]
        for b in (1,2,4,6,8):
          data.append([f"B{b}"]+[f"{float(next(r for r in comp if r['dataset']==ds and int(r['concurrency'])==b and int(r['k'])==k)[key]):.2f}x" for k in (1,2,4,6,8)])
        story += [para(alg,st["H2x"]),table(data,[1.1*inch]+[.88*inch]*5,8.5),Spacer(1,9)]
      if ds=="instructcoder": story.append(PageBreak())

    # phase time chart from measured per-step events, excluding prefill/terminal events
    phases=("drafting_ms","verification_ms","sampling_ms","other_ms"); labels=("Draft","Verify","Sample","Other"); b8groups=[]
    for ds,dsname in (("instructcoder","IC"),("sharegpt","SG")):
      for alg,k,short in (("EAGLE3",2,"E"),("EAGLE3",8,"E"),("Ngram",2,"N"),("Ngram",8,"N")):
        rr=[r for r in steps if r["dataset"]==ds and int(r["concurrency"])==8 and r["method"].startswith(alg) and int(r["k"])==k and int(r["new_requests"])==0 and int(r["scheduled_tokens"])>0]
        vals=[sum(float(r[x]) for r in rr)/len(rr) for x in phases]
        b8groups.append((f"{dsname}-{short}-k{k}",vals))
    phase_series={name:[v[i] for _,v in b8groups] for i,name in enumerate(labels)}
    maxstep=max(sum(v) for _,v in b8groups)*1.1
    story += [PageBreak(),para("4. WHY: phase cost and proposal yield",st["H"]),
      para("Phase timing splits scheduler-step wall time into Drafting, target Verification, Sampling/rejection, and residual Other. The plotted means and shares include only decode events with new_requests=0 and scheduled_tokens>0; prefill/admission and terminal events remain in the raw event CSV but are excluded. Other is uninstrumented residual, not a GPU-kernel category.",st["B"]),
      bar_drawing("B8 mean decode-step phase time", [x for x,_ in b8groups], phase_series,maxstep,stacked=True),
      para("Figure 3. Mean across measured decode steps and repeats. IC=InstructCoder; SG=ShareGPT.",st["Cap"]),
      para("InstructCoder B8 EAGLE3 k2 to k8: mean decode-only step time 36.17 to 70.34 ms (+94.5%); drafting 6.10 to 23.97 ms (+293%); verification 22.64 to 38.22 ms (+68.8%); sampling 0.59 to 0.67 ms. Accepted proposed-token fraction falls 43.1% to 13.2%, and speedup falls 1.30x to 0.80x.",st["B"]),
      para("Ngram has a different profile: drafting is about 0.3-0.5% of B8 decode-step time and verification about 74-83%. From k2 to k8, decode-only step time increases about 50% on InstructCoder and 63% on ShareGPT. Pooled accepted proposed positions decline 7.7% to 2.5% and 3.4% to 1.0%. These percentages count accepted proposals, not all output tokens.",st["B"]),PageBreak()]

    # memory
    mem=[]
    for method,rs,m in (("AR",e3,"AR"),("EAGLE3",e3,"EAGLE3 k2"),("Ngram",ng,"Ngram k2")):
      rr=next(r for r in rs if r["dataset"]=="instructcoder" and int(r["concurrency"])==1 and r["method"]==m)
      mem.append((method,float(rr["loaded_weights_gib"]),int(rr["kv_capacity_tokens"])))
    weights={"Loaded weights":[x[1] for x in mem]}; kv={"KV capacity":[x[2]/1000 for x in mem]}
    story += [para("5. Memory: static weights and KV headroom",st["H"]),
      para("EAGLE3 loads learned drafter weights, reducing the target's KV allocator budget on an 8 GiB card. Ngram adds no separate drafter checkpoint.",st["B"]),
      bar_drawing("Loaded model weights (GiB)",[x[0] for x in mem],weights,7.5),
      para("Figure 4a. B1 InstructCoder loaded weights: AR/Ngram about 5.71 GiB; EAGLE3 about 6.45 GiB (+0.74 GiB).",st["Cap"]),PageBreak(),
      para("5. Memory continued: KV capacity",st["H"]),
      para("Reported capacity is the vLLM allocator budget, not observed per-request occupancy or memory traffic.",st["B"]),
      bar_drawing("Reported KV allocator capacity (thousands of tokens)",[x[0] for x in mem],kv,8),
      para("Figure 4b. AR reports roughly 7.3-7.4k KV tokens; EAGLE3 reports about 1.7-1.8k for most cells. This is a context/concurrency scaling constraint, not an OOM explanation for k8 slowdown. All selected short-prompt sweep cells completed.",st["Cap"]),PageBreak()]
    # fine profile
    psummary=rows(PROFILE/"measured_summary.csv")
    target=[int(next(r for r in psummary if r["method"]==m)["target_forward_count"]) for m in ("ar","eagle3")]
    draft=[int(next(r for r in psummary if r["method"]==m)["draft_forward_count"]) for m in ("ar","eagle3")]
    story += [para("6. Fine-grained profile: fewer serial target rounds",st["H"]),
      para("A separate matched B1 diagnostic profiles one InstructCoder prompt with 48 output tokens. It uses offline synchronous generate, eager mode, one measured repeat, and Nsight instrumentation; it is not the same execution path as the macro sweep.",st["B"]),
      bar_drawing("Matched B1 forward calls",["AR","EAGLE3 k2"],{"Target forward":[target[0],target[1]],"Draft forward":[draft[0],draft[1]]},60),
      para("Figure 5. EAGLE3 emits the same 48 tokens with 29 target forwards and 58 draft forwards; AR uses 48 target forwards.",st["Cap"]),
      para("Observed latency is 2.193 s for AR and 1.733 s for EAGLE3 k2 (1.27x). Target-forward kernel-duration sum falls 25.6% (742.6 to 552.6 ms); draft work adds 463.9 ms; total kernel-duration sum rises 31.1% (966.3 to 1,266.5 ms). Kernel sums overlap and are not wall time. EAGLE3 wins here by reducing serial target rounds, not by making a target operator faster.",st["B"]),
      para("Acceptance metrics were not exported in this profile. The ratio 48/29 is output tokens per target-forward call, not an acceptance rate.",st["S"]),PageBreak()]

    # Layer breakdown
    layer_series={}
    for method in ("ar","eagle3"):
      layer_series[method.upper()]=[float(r["nvtx_gpu_projected_ms"]) for r in sorted([x for x in layer if x["method"]==method],key=lambda x:int(x["layer"]))]
    story += [para("7. Profile bottleneck: target dense computation",st["H"]),
      para("Nsight Systems attributes target work across 36 decoder layers. Layer 0 is highest but contributes only 3.99% of AR and 4.23% of EAGLE3 target-layer projections; work is distributed across the stack.",st["B"]),
      bar_drawing("Projected target-layer GPU time: matched B1 case",[str(i) for i in range(36)],layer_series,75),
      para("Figure 6. NVTX GPU projection by decoder layer, one prompt and one measured run.",st["Cap"]),
      para("Within layer 0, the leading family is the AWQ Marlin quantized linear projection. One matched NCU launch is nearly identical: 56.70 us AR vs 56.61 us EAGLE3; SM throughput 24.19% vs 24.24%; Tensor HMMA pipe 7.90% vs 7.91%; DRAM throughput 57.85 vs 58.01 GB/s. This supports fewer target rounds as the gain source, not a faster target kernel.",st["B"]),
      para("The NCU comparison is one selected launch per method. Current evidence does not establish a general compute-bound or bandwidth-bound diagnosis.",st["S"]),PageBreak()]

    # separate Ngram Nsight work
    story += [para("8. Independent Ngram Nsight study",st["H"]),
      para("A separate offline Nsight study used GPU Ngram k2 and a repeated prompt at offered concurrency 1/4/16/64, with max_num_seqs=8. It must not be pooled with the full sweep. Marlin/CUTLASS/GEMVX dense kernels account for 91-95% of cumulative kernel duration; Marlin alone contributes 73-76%. Ngram lookup/rejection kernels are below 0.1%.",st["B"]),
      bar_drawing("Dense-kernel duration per output token",["B1","B4","B16","B64"],{"AR":[18.91,5.20,2.89,2.88],"Ngram k2":[8.03,2.40,1.51,1.53]},20),
      para("Figure 7. Summed kernel-instance duration is GPU work, not wall latency.",st["Cap"]),
      para("SD reduces dense launches per output token by about 60%. Dense duration per output falls 57.5% at B1 and about 47-48% at B16/B64. Mean SD dense-kernel invocation rises from about 1.07x AR at B1 to 1.28-1.30x at B16/B64. The run is nearly flat from B16 to B64 for both methods; max_num_seqs=8 means offered B64 is not active B64.",st["B"]),PageBreak()]

    # Source factorial
    story += [para("9. Source-controlled profile: accepted yield versus verifier dose",st["H"]),
      para("A separate source-factorial profile pairs no-profiler timing with Nsight work for three prompt blocks. At B8, target MLP+attention kernel work per output relative to AR is:",st["B"]),
      table([["Source block","Ngram k4","Ngram k8","EAGLE3 k2"],["Medium 324","1.175x","1.716x","1.087x"],["Medium 174","1.126x","1.631x","1.028x"],["Long 426","1.056x","1.295x","1.069x"]],[2.3*inch,1.7*inch,1.7*inch,1.7*inch],9),
      Spacer(1,10),para("On the 504-token long source, Ngram k4 accepts about 0.333 tokens/output while proposing 2.583; k8 accepts 0.354 while proposing 5.000. The small accepted-progress increment accompanies substantially greater target work. This supports a marginal-yield versus verifier-dose mechanism for those sources.",st["B"]),
      para("EAGLE3 offered B8 but reached active B3 on the long source. Offered concurrency and realized active batch must be separated.",st["B"]),PageBreak()]

    # Hardware / H100 study
    story += [para("10. Hardware and H100-paper context",st["H"]),
      para("The repository deployment comparison reports Qwen3-8B-AWQ AR throughput at B64 of about 293 tokens/s on RTX 4060, 8,109 on H100, and 8,592 on H200. Best measured SD/AR ratios are about 1.38x, 1.34x, and 1.32x. Winning methods vary, and the 4060 server caps active sequences at eight; this is not a hardware-only controlled comparison.",st["B"]),
      para("The supplied MLSys H100 paper qualitatively supports diminishing SD gains as batch grows and the importance of drafting/verification trade-offs. This 4060 matrix uses B<=8, a different model/runtime/workload, and phase boundaries that do not exactly match Figure 3. Directional agreement is informative; direct phase-percentage comparison is not.",st["B"]),
      para("Shared mechanism: SD exchanges repeated one-token target passes for wider verification passes. Hardware changes absolute capacity, active-batch range, memory headroom, and kernel efficiency. Current evidence does not prove that 4060 kernel proportions transfer to H100/H200.",st["Call"]),PageBreak()]

    # synthesis
    story += [para("11. Research synthesis and next experiments",st["H"]),
      para("Unified bottleneck model",st["H2x"]),
      para("Useful speculative progress is accepted tokens per verifier round. Its cost is draft generation plus target verification and runtime overhead, constrained by the memory budget that determines the resident batch and context. SD stops paying off when marginal accepted progress is smaller than marginal draft and verifier work.",st["B"]),
      para("Evidence-backed insights",st["H2x"]),
      para("1. Draft length is a control knob, not a monotonic benefit: EAGLE3 k2 is robust; k8 crosses below AR by B6.<br/>2. Failure differs by algorithm: EAGLE3 pays learned-drafter compute and static memory; Ngram pays little proposal compute but can verify many low-yield candidates.<br/>3. The visible GPU bottleneck is target dense computation, not speculative bookkeeping. Current counters do not establish compute-versus-bandwidth limitation.<br/>4. Memory shapes the feasible region: EAGLE3 reduces KV headroom and can limit realized batch before the offered target is reached.",st["B"]),
      para("Highest-value follow-up experiments",st["H2x"]),
      para("1. Expand independent prompt strata by context length and proposal acceptance; preserve paired IDs and repeats.<br/>2. Record offered and active batch, KV blocks/preemptions, accepted tokens per verifier pass, and verifier width in the same runs.<br/>3. Profile matched B/k crossover points with Nsight Systems and NCU on a counter-capable Linux setup; separate critical-path time from kernel sums and collect DRAM/L2, occupancy, and tensor-pipe metrics.<br/>4. Replicate the same model, method, k, prompt, runtime, and active batch on H100/H200 before making hardware-causal claims.",st["B"]),
      para("Limitations",st["H2x"]),para("The macro sweep uses two sets of five prompts, a 48-token cap, and one target/drafter pair. Fine-grained profiles are separate diagnostic workloads, often single-run. Kernel sums can overlap; KV capacity is an allocator budget. Conclusions apply to measured configurations, not all production traffic.",st["S"]),PageBreak()]

    story += [para("12. Measurement guide and source data",st["H"]),
      table([["Evidence","Interpretation"],["E2E throughput speedup","Primary WHEN outcome; SD throughput divided by paired same-dataset, same-B AR."],
      ["Phase timing","Scheduler-step wall time split into Drafting, Verification, Sampling/rejection, and residual Other."],
      ["Nsight kernel-duration sum","Sum of kernel instance durations; can overlap and is not wall time."],
      ["NVTX GPU projection","Nsight Systems projection attributed to a range; nested projections are not additive."],
      ["NCU counters","Selected replayed launch diagnostics, not a method-wide latency distribution."],
      ["KV capacity","vLLM allocator budget at model load, not measured request occupancy."],
      ["Accepted proposed positions","Proposal-yield diagnostic, not the fraction of all output tokens generated speculatively."]],
      [2.15*inch,7.65*inch],8),
      Spacer(1,12),para("Main sources: summary/algorithm_comparison.csv; eagle3 and ngram cell_summary.csv, per_step_timing.csv, acceptance_by_position.csv; qwen3_layer_kernel_profile/results/measured_summary.csv, layer_gpu_breakdown.csv, and ncu_hot_kernel_metrics.csv.",st["S"]),PageBreak()]

    if appendix:
      figs=[(method,p) for method,folder in (("EAGLE3",EAGLE/"figures"),("Ngram",NGRAM/"figures")) for p in sorted(folder.glob("*.png")) if not p.stem.startswith("time_share_") and not p.stem.startswith("ngram_time_share_")]
      story += [para("Appendix A. Additional sweep figures",st["H"]),para("This appendix includes the throughput, speedup, acceptance, and memory figures. Phase-share plots are represented by Figure 3, which is recomputed from decode-only events using the stated event filter.",st["B"]),PageBreak()]
      for i,(method,p) in enumerate(figs):
        story += [para(f"{method}: {p.stem.replace('_',' ')}",st["H"]),para(f"Source: {p.relative_to(ROOT).as_posix()}",st["S"])]
        im=Image(str(p),width=10.1*inch,height=5.55*inch,kind="proportional"); im.hAlign="CENTER"; story.append(im)
        if i<len(figs)-1: story.append(PageBreak())
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(f"Built {OUT}")

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--no-appendix",action="store_true")
    a=p.parse_args(); build(not a.no_appendix)





