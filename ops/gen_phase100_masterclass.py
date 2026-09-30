#!/usr/bin/env python3
"""PHASE100_MASTERCLASS.pdf — the 100-hour pipeline, taught.

Regenerated 2026-08-12 — campaign complete except the text pass (in flight), the
pre-registered 13-arm decode sweep, and the single final test-clean decode (pending).

Teaching contract (every table is a teaching unit: what / why / evidence / what breaks):
  Part 1 teaches the pipeline as it actually ran, component by component, data first.
  Part 2 is the complete experimental record — every screen, probe and audit, with its
  number and its verdict, including the 22-arm LoRA round taught arm by arm.
  Part 3 teaches the instruments and statistics (paired bootstrap, speaker blocking,
  CI-or-incumbent, pre-registration, the three loss!=WER incidents, calibration).
  Part 4 teaches the survivors, each as a topic first and a setting second.
  Part 5 teaches the 2-stage vs 3-stage output analysis.
  Part 6 is the cheat sheet.
Every number traces to a stored artifact, a training log, or a CI file. In-flight numbers
are stamped as such. Nothing pending is estimated. Personal-use document — not committed.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, PageBreak, KeepTogether, CondPageBreak)

OUT = "/Users/prita/diffusion-asr/PHASE100_MASTERCLASS.pdf"
TEAL=colors.HexColor("#0f766e"); TEAL_DK=colors.HexColor("#134e4a")
INK=colors.HexColor("#1f2937"); GREY=colors.HexColor("#6b7280")
BLUE_BG=colors.HexColor("#eff6ff"); BLUE_BAR=colors.HexColor("#3b82f6")
PURP_BG=colors.HexColor("#f5f3ff"); PURP_BAR=colors.HexColor("#8b5cf6")
GREEN_BG=colors.HexColor("#ecfdf5"); GREEN_BAR=colors.HexColor("#10b981")
AMBER_BG=colors.HexColor("#fffbeb"); AMBER_BAR=colors.HexColor("#f59e0b")
ROSE_BG=colors.HexColor("#fff1f2"); ROSE_BAR=colors.HexColor("#e11d48")
SLATE_BG=colors.HexColor("#f1f5f9"); SLATE_BAR=colors.HexColor("#475569")
TBL_HEAD=colors.HexColor("#1f2937"); TBL_ALT=colors.HexColor("#f8fafc")
ss=getSampleStyleSheet()
def mk(name, **kw):
    kw.setdefault("fontName","Helvetica"); kw.setdefault("textColor",INK)
    kw.setdefault("fontSize",10); kw.setdefault("leading",15); kw.setdefault("spaceAfter",6)
    return ParagraphStyle(name, parent=ss["Normal"], **kw)
S={"kicker":mk("kicker",fontName="Helvetica-Bold",fontSize=9,textColor=TEAL,spaceAfter=4),
   "title":mk("title",fontName="Helvetica-Bold",fontSize=25,leading=29,spaceAfter=10),
   "sub":mk("sub",fontSize=11,leading=16,textColor=GREY,spaceAfter=8),
   "h2":mk("h2",fontName="Helvetica-Bold",fontSize=14,leading=18,spaceBefore=10,spaceAfter=6),
   "h3":mk("h3",fontName="Helvetica-Bold",fontSize=11,leading=15,spaceBefore=8,spaceAfter=4,textColor=TEAL_DK),
   "body":mk("body"),"bodyw":mk("bodyw",textColor=colors.white),
   "boxh":mk("boxh",fontName="Helvetica-Bold",fontSize=10,leading=13,spaceAfter=3),
   "boxb":mk("boxb",fontSize=9.5,leading=13.5,spaceAfter=3),
   "bullet":mk("bullet",fontSize=9.5,leading=13.5,leftIndent=10,spaceAfter=2),
   "cav":mk("cav",fontName="Helvetica-Oblique",fontSize=9,leading=12.5,textColor=GREY,spaceAfter=6),
   "th":mk("th",fontName="Helvetica-Bold",fontSize=8.5,leading=11,textColor=colors.white),
   "td":mk("td",fontSize=9,leading=12),"tdb":mk("tdb",fontName="Helvetica-Bold",fontSize=9,leading=12),
   "mono":mk("mono",fontName="Courier",fontSize=8.5,leading=11.5,spaceAfter=0),
   "monos":mk("monos",fontName="Courier",fontSize=7.2,leading=9.6,spaceAfter=0),
   "num":mk("num",fontName="Helvetica-Bold",fontSize=11,textColor=colors.white)}
story=[]
def sp(h=6): story.append(Spacer(1,h))
def body(t): story.append(Paragraph(t,S["body"]))
def h2(t): story.append(Paragraph(t,S["h2"]))
def h3(t): story.append(Paragraph(t,S["h3"]))
def cav(t): story.append(Paragraph(t,S["cav"]))
def bullets(items):
    for it in items: story.append(Paragraph("&bull; "+it,S["bullet"]))
    sp(4)
def pb(): story.append(PageBreak())
def banner(num,title):
    inner=Table([[Paragraph(num,S["num"]),Paragraph(title,ParagraphStyle("pt",parent=S["bodyw"],
                 fontName="Helvetica-Bold",fontSize=14,leading=17))]],colWidths=[26*mm,None])
    inner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),TEAL),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(0,0),8),("LEFTPADDING",(1,0),(1,0),4),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("BACKGROUND",(0,0),(0,0),TEAL_DK)]))
    story.append(CondPageBreak(100*mm))
    story.append(KeepTogether([Spacer(1,6),inner,Spacer(1,8)]))
BOXKIND={"concept":(BLUE_BG,BLUE_BAR,"CONCEPT"),"senior":(PURP_BG,PURP_BAR,"&#9670; SENIOR THINKING"),
         "lesson":(GREEN_BG,GREEN_BAR,"&#10003; THE LESSON"),"pitfall":(AMBER_BG,AMBER_BAR,"! CAUTION"),
         "notebook":(ROSE_BG,ROSE_BAR,"&#9998; NOTEBOOK"),"kill":(ROSE_BG,ROSE_BAR,"&#10007; KILLED BY DATA"),
         "live":(AMBER_BG,AMBER_BAR,"&#9719; IN FLIGHT"),"why":(BLUE_BG,BLUE_BAR,"? WHY THIS EXISTS"),
         "win":(GREEN_BG,GREEN_BAR,"&#9733; ADOPTED")}
def box(kind,title,paras):
    bg,bar,label=BOXKIND[kind]
    flow=[Paragraph(label+(f" &mdash; {title}" if title else ""),S["boxh"])]
    for p in paras: flow.append(Paragraph(p,S["boxb"]))
    inner=Table([[flow]],colWidths=[None])
    inner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),bg),
        ("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("LINEBEFORE",(0,0),(0,-1),3,bar)]))
    story.append(KeepTogether([inner,Spacer(1,8)]))
def mathbox(title,lines,note=None):
    flow=[Paragraph("&#8721; THE NUMBERS"+(f" &mdash; {title}" if title else ""),S["boxh"])]
    for ln in lines: flow.append(Paragraph(ln.replace(" ","&nbsp;") or "&nbsp;",S["mono"]))
    if note: flow.append(Spacer(1,4)); flow.append(Paragraph(note,S["boxb"]))
    inner=Table([[flow]],colWidths=[None])
    inner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),SLATE_BG),
        ("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("LINEBEFORE",(0,0),(0,-1),3,SLATE_BAR)]))
    story.append(KeepTogether([inner,Spacer(1,8)]))
def diagram(title,lines,small=False):
    flow=[]
    if title: flow.append(Paragraph(title,S["boxh"]))
    st=S["monos"] if small else S["mono"]
    for ln in lines: flow.append(Paragraph(ln.replace(" ","&nbsp;") or "&nbsp;",st))
    inner=Table([[flow]],colWidths=[None])
    inner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#fcfcfd")),
        ("BOX",(0,0),(-1,-1),0.6,colors.HexColor("#d1d5db")),
        ("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8)]))
    story.append(KeepTogether([inner,Spacer(1,8)]))
def table(headers,rows,widths,small=False):
    tds="td" if not small else "monos"
    data=[[Paragraph(h,S["th"]) for h in headers]]
    for r in rows: data.append([Paragraph(c,S["tdb"] if i==0 else S[tds]) for i,c in enumerate(r)])
    t=Table(data,colWidths=widths,repeatRows=1)
    stl=[("BACKGROUND",(0,0),(-1,0),TBL_HEAD),("VALIGN",(0,0),(-1,-1),"TOP"),
         ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
         ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
         ("LINEBELOW",(0,0),(-1,-1),0.4,colors.HexColor("#e5e7eb"))]
    for i in range(1,len(data)):
        if i%2==0: stl.append(("BACKGROUND",(0,i),(-1,i),TBL_ALT))
    t.setStyle(TableStyle(stl)); story.append(KeepTogether([t,Spacer(1,8)]))
def verdict(rows):
    """Compact VERDICT / APPROACH / EVIDENCE strip closing a taught topic."""
    data=[[Paragraph("<b>"+k+"</b>",S["td"]),Paragraph(v,S["td"])] for k,v in rows]
    t=Table(data,colWidths=[30*mm,None])
    t.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),
        ("BACKGROUND",(0,0),(0,-1),colors.HexColor("#0f766e")),
        ("TEXTCOLOR",(0,0),(0,-1),colors.white),
        ("BACKGROUND",(1,0),(1,-1),colors.HexColor("#f0fdfa")),
        ("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("LINEBELOW",(0,0),(-1,-1),0.5,colors.white)]))
    story.append(KeepTogether([t,Spacer(1,9)]))
def page(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica",8); canvas.setFillColor(GREY)
    canvas.drawString(20*mm, 12*mm, "Diffusion-ASR — PHASE-100: the 100-hour pipeline, taught")
    canvas.drawRightString(A4[0]-20*mm, 12*mm, f"p. {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#e5e7eb")); canvas.setLineWidth(0.5)
    canvas.line(20*mm, 16*mm, A4[0]-20*mm, 16*mm); canvas.restoreState()
def build(title):
    doc=BaseDocTemplate(OUT,pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,topMargin=18*mm,
                        bottomMargin=20*mm,title=title)
    doc.addPageTemplates([PageTemplate(id="all",
        frames=[Frame(20*mm,20*mm,A4[0]-40*mm,A4[1]-38*mm,id="f")],onPage=page)])
    doc.build(story); print("wrote",OUT)
W=A4[0]-40*mm

# ═══════════════════════════════════════════════════════════════════════════ COVER
story.append(Paragraph("DIFFUSION-ASR",S["kicker"]))
story.append(Paragraph("PHASE-100: The 100-Hour Pipeline, Taught",S["title"]))
story.append(Paragraph("The complete campaign, taught after the fact: every component, every "
 "setting, the experiment that chose it, and what would have gone wrong with any other choice. "
 "Regenerated <b>2026-08-12</b> &mdash; all three training stages are complete, the shipped "
 "checkpoint is selected, the text-domain pass is in flight, and the one number still pending is "
 "the final test-clean decode.",S["sub"]))
sp(4)
table(["Document status","Value"],
 [["Pipeline","3 stages, all COMPLETE: CTC grounding &rarr; joint SFT &rarr; LoRA, on the full "
   "train-clean-100 (100 hours)"],
  ["Shipped checkpoint","<b>avgA</b> &mdash; the exact 4-way average of LoRA epochs 22&ndash;25 "
   "&mdash; at <b>5.055 WER on full dev-clean</b> (2,703 clips)"],
  ["The staircase so far","SFT winner 5.831 &rarr; LoRA winner 5.055 full dev-clean "
   "(&minus;0.78). 30h b32 SFT comparator sat at 7.855 on the paired-400"],
  ["Marks to beat","<b>6.05</b> WER (b32 objective-fix champion) and <b>4.60</b> WER (block-4 "
   "3-stage production champion, a different width regime), both full test-clean, 2,620 clips"],
  ["In flight","Text-domain continuation pass (C6 analog) on avgA; 13-arm final decode sweep "
   "pre-registered; then ONE full test-clean decode"],
  ["Status stamp","<b>regenerated 2026-08-12, test-clean pending</b>. Nothing pending is "
   "estimated anywhere in this document"]],
 [46*mm,None])
box("concept","How to read this document",[
 "<b>Part 1 is the pipeline as it actually ran</b>, in the order data flows: corpus, features, "
 "model, the three stages with their final numbers, decoding, and selection.",
 "<b>Part 2 is the evidence</b> &mdash; every screen, probe and audit, including all the losers, "
 "because a setting is only trustworthy if you know what it beat. The 22-arm LoRA verdict round "
 "is taught arm by arm.",
 "<b>Part 3 teaches the instruments and the statistics</b>: the paired bootstrap, speaker "
 "blocking, CI-or-incumbent, pre-registration, the three times training loss lied about WER, and "
 "why confidence intervals never cross machines.",
 "<b>Part 4 teaches the survivors properly</b> &mdash; each dial as a topic first and a setting "
 "second: what it is mechanically, why it exists, the evidence, and what breaks if it is set "
 "wrong.",
 "<b>Part 5 teaches the 2-stage versus 3-stage output analysis</b> &mdash; the result that "
 "changed how this project reads its own results.",
 "<b>Part 6 is the cheat sheet.</b>",
 "<b>Box legend.</b> <b>CONCEPT</b> teaches an idea before it is used. <b>? WHY THIS EXISTS</b> "
 "gives motivation before mechanism. <b>&#9670; SENIOR THINKING</b> is the judgement call. "
 "<b>&#8721; THE NUMBERS</b> does arithmetic in the open. <b>! CAUTION</b> is a trap that caught "
 "someone here. <b>&#10007; KILLED BY DATA</b> is an idea tested and rejected. <b>&#9733; "
 "ADOPTED</b> is in the shipped recipe. <b>&#9719; IN FLIGHT</b> is unfinished."])
box("lesson","The one sentence this document supports",[
 "A frozen text-diffusion model that has never heard audio was taught to transcribe speech at "
 "5.055 dev-clean WER through about 5 million adapter parameters plus a rank-16 LoRA &mdash; and "
 "every setting that makes it work was either chosen by a paired experiment with a confidence "
 "interval, or actively defended against a challenger by one. There is no third category."])
box("why","Why this campaign exists: the first 100-hour run FAILED",[
 "In July, the first attempt to scale from 30 to 100 hours scored <b>7.66 against the 30-hour "
 "pipeline's 7.29</b> &mdash; more data, worse model. The autopsy found the run was confounded, "
 "not data-limited: a 6-speaker dev split that anti-tracked test drove premature stops, and the "
 "training objective itself was wasting supervision.",
 "The objective fix (discrete masking, block normalisation, EOS padding, later force-full 0.3) "
 "took the 30-hour model from 7.29 to <b>6.05</b> test-clean without touching the data. THIS "
 "campaign is the fixed re-run &mdash; and it vindicated the original thesis: with the objective "
 "and the instruments right, 100 hours beats 30 decisively (SFT stage alone: 5.831 vs the 30h "
 "comparator's 7.855 paired-400)."])
pb()

# ═══════════════════════════════════════════════════ PART 1 — THE PIPELINE
banner("PART 1","The pipeline as it ran &mdash; every component, every setting, every result")
body("This part walks the system in the order the data moves, with the final numbers of the "
 "completed run in place. Part 2 supplies the evidence for each choice; Part 4 teaches the ideas "
 "behind the survivors.")

diagram("The whole system on one page",[
 "  AUDIO (LibriSpeech, 16 kHz)",
 "      |",
 "      v",
 "  +---------------------------+   FROZEN. Never trained by us.",
 "  |  Qwen3-ASR-0.6B encoder   |   Turns sound into 12.5 vectors per second,",
 "  +---------------------------+   1024 numbers each.",
 "      |  features (12.5 Hz x 1024, stored as fp16)",
 "      v",
 "  +---------------------------+   TRAINED (stages 1-2). ~5 million parameters.",
 "  |   conv adapter (k3,s1)    |   The only part that learns to 'hear'.",
 "  +---------------------------+   Output is scaled to look like word-embeddings.",
 "      |                    \\",
 "      |                     \\--> CTC head (readout vs the decoder's own",
 "      |                          embedding table) - the 'is it aligned?' signal",
 "      v",
 "  +---------------------------+   FROZEN base + trained LoRA (stage 3,",
 "  |  SDAR-1.7B block-diffusion|   r16/a32; shipped as a 4-way average).",
 "  |  decoder (b32 variant)    |   Writes 32 word-pieces at a time, refining",
 "  +---------------------------+   its guesses over 24 passes.",
 "      |",
 "      v",
 "  TEXT  ->  scored as WER against the reference transcript",
])
box("senior","Why freeze both ends and train only the middle",[
 "The obvious approach is to fine-tune everything. It is also the expensive, fragile one: moving "
 "a 1.7-billion-parameter model without damaging what it already knows takes far more data, and "
 "every experiment then costs hours instead of minutes.",
 "Freezing both pre-trained models turns the problem into something small and testable &mdash; "
 "about 5 million parameters whose only job is translation between two fixed worlds. It also "
 "makes every result <i>attributable</i>: when a number moves, it moved because of the adapter, "
 "the objective, the LoRA, or the decode, because nothing else was permitted to change. Most of "
 "this project's ability to run dozens of controlled experiments comes from that single "
 "architectural decision."])
box("concept","Word error rate (WER), the ruler used everywhere in this document",[
 "Line up what the model wrote against what was actually said, and count three kinds of mistake: "
 "a <b>substitution</b> (wrong word), a <b>deletion</b> (missing word), an <b>insertion</b> "
 "(invented word). WER = (S + D + I) divided by the number of words in the reference, as a "
 "percentage. Lower is better; 5.055 means about one word in twenty is wrong.",
 "Two warnings that matter later. WER can exceed 100% &mdash; a model that hallucinates extra "
 "words piles up insertions without limit, which is exactly what a broken run looks like (we have "
 "seen 112, 176, even 426). And WER on 48 clips is a rough gauge; WER on 400 fixed clips with a "
 "confidence interval is a measurement; WER on full dev-clean is a verdict. This project never "
 "confuses the three."])

h2("1.1  The data")
h3("The topic: why data volume is the headline change")
body("The previous production pipeline learned from 30 hours of read speech; this one learns from "
 "100. That was chosen for a measured reason, not for 'more is better': an error analysis of the "
 "100 worst clips found <b>47% of their word errors were on words that never appeared in the "
 "30-hour training vocabulary</b> (20,066 distinct words seen). The model was not mishearing "
 "those words; it had never met them. The 100-hour vocabulary is <b>32,161 types</b> &mdash; the "
 "most direct answer to a coverage problem is coverage. Even so, 923 dev-clean word types remain "
 "absent from the 100-hour vocabulary; those are the target of the in-flight text pass "
 "(Part 4.11).")
table(["Data item","What it is","Setting / size"],
 [["Training corpus","LibriSpeech train-clean-100 &mdash; read audiobook speech, clean recording "
   "conditions","<b>28,239 clips</b>, all of them (subset_n=0 means no subsetting); the LoRA "
   "stage's filtered set is 27,857 clips"],
  ["Held-out dev split","Clips pulled out of training to watch loss honestly","682 clips, fixed "
   "index list"],
  ["Dev-clean","The set every candidate is confirmed on","2,703 clips, 40 speakers"],
  ["Paired-400","A fixed, speaker-spread slice of dev-clean used for every comparison in the "
   "project","400 clips (Part 3.1)"],
  ["Test-clean","The final exam. Touched only at the very end, exactly once","2,620 clips "
   "&mdash; always in full, never sampled"],
  ["Transcripts","Text normalisation","lowercase a&ndash;z, apostrophe, space only"],
  ["Features","Encoder output, precomputed once and stored","12.5 frames/second, 1024 numbers "
   "per frame, fp16"],
  ["Longest clip","Measured, not assumed","113 word-pieces max &mdash; against a decode budget "
   "of 160"]],
 [34*mm,None,44*mm])
body("<b>What each row teaches.</b> The <i>held-out split</i> exists because loss measured on "
 "data the model trains on is flattery, not measurement; it is a fixed index list so a resumed "
 "run measures the same thing. The <i>paired-400</i> is the project's instrument &mdash; small "
 "enough to decode in minutes, structured enough (all 40 speakers) to support a bootstrap; if it "
 "were re-drawn per experiment, comparisons would be contaminated by sample luck. "
 "<i>Test-clean always in full</i> is a standing rule bought with a real incident: subsampled "
 "test numbers were once nearly compared against full-set numbers, which silently mixes two "
 "different measurements. The <i>normalisation</i> row matters because WER is only comparable "
 "when both sides are normalised identically &mdash; a casing mismatch was audited and killed as "
 "a risk (+0.26% tokens). The <i>longest clip</i> row is what proves the decode budget of 160 is "
 "safe by measurement: if a real transcript exceeded the budget, the model would be forced to "
 "truncate and every long clip would score as a cluster of deletions.")
box("pitfall","Why the data is checked and re-checked, with an incident to prove it",[
 "During staging, a laptop network link silently corrupted five large files &mdash; <i>including "
 "the checksum list itself</i>, so corrupt files were 'verified' against corrupt fingerprints. It "
 "was caught only because a file that hashes fine can still fail to open.",
 "The rule that came out of it, now applied to every transfer: <b>after downloading, actually "
 "open the file; after uploading, make the destination machine compute its own fingerprint.</b> "
 "Cheap, boring, and it has caught real corruption three times since."])
box("lesson","The data gates that must pass before any training spends money",[
 "<b>G6 content gate (18 checks):</b> clip count, index integrity, transcript character set, "
 "feature finiteness, feature loudness band, plausible speaking rate, and a train/dev leak "
 "check.",
 "<b>Deep data check (11 checks, full scan):</b> the same ideas but with <i>every clip</i> "
 "inspected rather than a sample &mdash; plus token lengths against the decode budget and a "
 "zero-overlap check between training text and the evaluation sets. 11/11 PASS.",
 "<b>What breaks without them:</b> a corrupt feature file trains as noise and poisons the "
 "gradient statistics; a train/dev leak makes every dev number optimistic by an unknowable "
 "amount; an over-budget transcript turns into systematic deletions that look like a model "
 "problem. Each check is a specific failure mode with a name."])

h2("1.2  The model")
h3("The topic: three parts, only the middle one learns")
body("This system is a sandwich. The <b>encoder</b> is a pre-trained speech model, frozen: it "
 "converts sound into vectors and we never touch its weights. The <b>decoder</b> is a pre-trained "
 "text model, also frozen: it writes text. Neither was built to work with the other. The "
 "<b>adapter</b> in the middle &mdash; about 5 million trained parameters, roughly 0.2% of the "
 "decoder's size &mdash; is the piece of new machinery; the <b>LoRA</b> added in stage 3 is a "
 "small trainable correction inside the otherwise-frozen decoder.")
box("concept","What a block-diffusion decoder is, and why it is unusual here",[
 "Most language models write left to right, one word-piece at a time, each conditioned on all the "
 "previous ones. A <b>block-diffusion</b> model writes a whole block at once: it starts with 32 "
 "blank slots, guesses all 32 simultaneously, keeps the guesses it is confident about, and "
 "re-guesses the rest &mdash; repeating for a fixed number of passes (24 in our configuration). "
 "Then it moves to the next block.",
 "The advantage is speed: many pieces per forward pass instead of one. The cost is the source of "
 "most of our remaining errors: within a block the model commits pieces <i>independently</i>, so "
 "it can write the second half of a word before it has settled the first, and once a piece is "
 "committed the current design never revises it. Roughly half of remaining WER sits on words that "
 "need more than one piece."])
table(["Component","Setting","Why, and what breaks otherwise"],
 [["Encoder","Qwen3-ASR-0.6B tower, frozen, final layer, 1024-d, 12.5 Hz","Mid-tower taps "
   "(layers 8, 13) were tested and lost by 160+ points &mdash; the final layer's abstraction is "
   "what the adapter needs, not raw phonetics"],
  ["Adapter","plain conv, kernel 3, stride 1, 1024 &rarr; 2048, fp32, ~5M params","Beat deeper "
   "(proj2 240.9) and wider (convstack stalled at CTC 1.00) alternatives from scratch; extra "
   "machinery here does not train in this regime"],
  ["Scale matching","LayerNorm times a learned gain, initialised to the decoder's embedding "
   "loudness","The adapter's output must live at the same scale as word-embeddings, or the "
   "frozen decoder treats it as out-of-distribution noise"],
  ["CTC head","Reads out against the decoder's own embedding table, plus a learned blank","Ties "
   "the two vocabularies together by construction &mdash; no vocabulary-alignment bug is "
   "possible, because there is only one vocabulary"],
  ["Decoder","SDAR-1.7B-Chat, b32 variant, frozen, pinned revision","Block-32 tolerates wide "
   "decoding; the revision is pinned and checked at load, because a silently updated base model "
   "invalidates every stored comparison"],
  ["LoRA","rank 16, alpha 32, all 7 attention/MLP projections, dropout 0","Every one of these "
   "dials survived the 22-arm verdict round (Part 2.5) &mdash; inherited no longer, defended now"],
  ["Block width","32 everywhere &mdash; training grid and decoding grid identical","The frozen "
   "decoder was pre-trained on aligned blocks; a model trained narrow and decoded wide collapses "
   "(measured), so the trainer refuses mismatched schedules"]],
 [30*mm,58*mm,None])

h2("1.3  Stage 1 &mdash; CTC grounding (complete)")
body("<b>Six epochs, CE weight zero, batch 16, WSD.</b> Only the CTC loss trains: the adapter "
 "learns to align with the audio before the decoder's opinion is allowed to influence it. Kill "
 "gate: CTC dev-WER above 0.90 at epoch 2 stops the run. The decode gate is deliberately "
 "<b>off</b> in this stage &mdash; a grounding-stage adapter is not readable by the decoder by "
 "design, so a decode alarm here would kill healthy runs.")
mathbox("Stage 1 as it ran (complete)",[
 "final CTC dev-WER   0.1001    (6 epochs, batch 16, wsd)",
 "",
 "reference point: the champion-era grounding checkpoint sat at 0.139",
 "on its own dev split - different split, so directional only, but this",
 "stage passed that mark using CTC alone, from scratch, in 6 epochs."],
 "Why this matters: grounding quality is the initialisation for everything downstream. The "
 "6-epoch length was bracketed from both sides at screen scale (3 epochs far worse, 10 an exact "
 "tie &mdash; Part 4.1), so 6 is the cheapest point on the flat part of the curve.")

h2("1.4  Stage 2 &mdash; joint SFT (complete)")
body("<b>Thirty epochs, seed 7.</b> Both losses train together: CTC keeps the adapter honest "
 "about the audio, and cross-entropy through the frozen decoder teaches it to be <i>readable</i>. "
 "This is the stage that turns an aligned adapter into a transcribing one.")
table(["Setting","Value","Chosen by (and what breaks otherwise)"],
 [["Epochs","30","Update-parity with the previous pipeline; every shorter cap tested was still "
   "improving. Too few epochs leaves measured WER on the table; the winner was selected at the "
   "tail, so the cap is a ceiling, not a bet"],
  ["CE weight","1.78","Swept (Part 4.6); worth ~1 WER point over the inherited 0.445. Too low: "
   "aligned but unreadable. Too high: decoder-pleasing text that drifts from the audio"],
  ["Schedule","WSD, cooldown 0.15","Best single training dial in the screen fleet (Part 4.2). "
   "The 15% cooldown is what converts a roughly-good model into a settled one"],
  ["Warmup","2,000 steps (absolute)","1,000 screened good, 100 catastrophic (339 WER); kept "
   "absolute because warmup is a fixed-size job (Part 4.3). The old silent fallback was ~5x too "
   "small at this scale"],
  ["Width curriculum","[[4000, 8], [rest, 32]] &mdash; width 8 for the first 4,000 steps, then "
   "32","Removing it cost 12.2 WER in a same-seed ablation (Part 4.4). It must END at the "
   "deployment width or decoding collapses"],
  ["Batch / LR","16 clips, LR doubled (2e-3 / 2e-2)","Won a matched-updates comparison against "
   "batch 8 (Part 4.5). At fixed epochs the comparison reverses &mdash; the classic confound"],
  ["Gradient clip","1.0","Tied against 2.0 at screen; later proven mechanically harmless by a "
   "numerical experiment (Part 4.7)"],
  ["Trainer","batched, deterministic backend pinned","Batched path proven identical to the "
   "sequential reference by test AND re-proven live in the 22-arm round (textctl == base, "
   "byte-consistent); the kernel pin removes a measured 6% grad-norm dispatch artifact"]],
 [36*mm,42*mm,None])
mathbox("Stage 2 outcome",[
 "winner:  C16 average of epochs 25-30  ->  5.831  full dev-clean",
 "         (beat the best SINGLE epoch with CI separation)",
 "",
 "context: the 30h b32 SFT comparator scored 7.855 on the paired-400.",
 "         Same recipe, 3.3x the data -> ~2 points. Data coverage was",
 "         exactly the lever the worst-100 analysis said it would be."],
 "The winner being an <i>average</i> of checkpoints, not a checkpoint, is itself a result: "
 "C16 checkpoint averaging was tested on this run's own late epochs (cheap there) and separated "
 "from every single epoch. Averaging is taught as a topic in Part 4.10.")

h2("1.5  Stage 3 &mdash; production LoRA (complete)")
body("The adapter is frozen; a rank-16 correction trains inside the decoder. Every dial below "
 "survived the 22-arm verdict round of Part 2.5 &mdash; this stage's configuration is no longer "
 "the recipe's weak spot, because every value was either tied or actively defended by a "
 "challenger that lost.")
table(["Setting","Value","Status after the 22-arm round"],
 [["Rank / alpha / targets","16 / 32 / all 7 projections, dropout 0","r8, r32, drop05 and "
   "attn-only all tied &mdash; the incumbent shape stands at its cost point"],
  ["LR / weight decay","1e-4 / 1e-2","lrhi 3e-4, lrlo 3e-5 and wd0 all tied &mdash; the "
   "plateau around the incumbent is wide"],
  ["Batch / trainer","8, batched","textctl sanity arm == base exactly: the batched path is "
   "byte-consistent with sequential, live"],
  ["Schedule","WSD, warmup 300, cooldown 0.15","cosine screened null; user chose WSD for "
   "horizon flexibility and stage-2 precedent. cd10 (+2.88) and cd25 (+13.6) both separated "
   "worse &mdash; 0.15 is actively defended from both sides"],
  ["force_full","0.3","ff15 tied; ff50 separated WORSE (+0.289 [+0.02, +0.57]) &mdash; the "
   "inherited 0.3 is now a defended value"],
  ["Scale","25 epochs on 27,857 clips = 3,482 steps/epoch, 87,050 total","Kill gate armed from "
   "epoch 2; every epoch kept as a candidate"]],
 [40*mm,52*mm,None])
box("senior","The gradient-clip investigation: when a worry is retired by mathematics",[
 "Telemetry showed clip=1.0 engaged on <b>82&ndash;86% of steps</b>, with the raw gradient norm "
 "drifting 2.8 &rarr; 5.0 across the stage. That looks alarming &mdash; is the cap acting as a "
 "hidden, shrinking learning rate?",
 "A numerical experiment settled it: <b>AdamW is scale-invariant</b> &mdash; scaling a gradient "
 "down scales its second-moment estimate down too, so the step size is nearly unchanged. "
 "Clipping is NOT equivalent to LR reduction here; if anything it is mildly accelerating, via a "
 "transient bias in the second moment. The one real effect: <i>spiky batches are down-weighted "
 "1.5&ndash;2x relative to calm ones</i>. Open question, recorded: do rare-word-heavy batches "
 "spike more, and are they therefore systematically under-trained? (Part 4.7.)"])
box("kill","The epoch-21 extension: a pre-registered rule that fired, and the data that overruled it",[
 "Rule, written before the run ended: if the training-loss slope over epochs 15&ndash;21 is "
 "steeper than &minus;0.002/epoch, extend. Measured slope: <b>&minus;0.0035/epoch</b> &mdash; "
 "the rule fired, and 9 extension epochs trained (continuation from candidate 21, fresh Adam "
 "state, warmup 150).",
 "Result: the extension tail <b>decoded WORSE</b> &mdash; paired-400 5.9&ndash;6.2 against the "
 "main run's tail at 5.4&ndash;5.9. Train loss kept falling; transcription quality did not "
 "follow. The decodes overruled the loss and no extension checkpoint entered the final "
 "selection.",
 "This is the third time this project has caught loss and WER disagreeing (Part 3.4). The "
 "extension was not a mistake &mdash; the rule was pre-registered, cheap, and answerable. The "
 "mistake would have been selecting by the loss."])
h3("Selection: how avgA became the shipped checkpoint")
mathbox("The selection ladder (paired-400, one box, frozen decode bl32 s24 thr0.99 eos0.90)",[
 "cand24            5.440     <- best single checkpoint",
 "avgA (ep22-25)    5.547     <- 4-way average, main tail",
 "cand23            5.621",
 "cand25            5.910",
 "avgB (extension)  5.931",
 "ext8              6.006",
 "ext9              6.188",
 "",
 "full dev-clean tie-break:  avgA 5.055  vs  cand24 5.093",
 "                           CI [-0.075, +0.146]  -> statistical tie",
 "decision: avgA ships (averaging precedent from stage 2 + point estimate)"],
 "Note the reversal: cand24 led on the 400-clip instrument, avgA led on full dev-clean. Neither "
 "lead separated. When the instrument cannot decide, the tie-break is a full-set decode plus a "
 "declared precedent &mdash; not a re-roll until a preferred answer appears.")
box("concept","How you average LoRAs exactly &mdash; and the trap in doing it naively",[
 "A LoRA is a product of two small matrices, B&times;A. The naive average &mdash; average the "
 "B's, average the A's &mdash; is WRONG: <b>avg(B)&middot;avg(A) &ne; avg(B&middot;A)</b>. The "
 "cross-terms differ, and the 'average' you get is not the average of the models.",
 "avgA is instead an <b>exact</b> 4-way average by block-concatenation: stack the four B's "
 "side by side and the four A's on top of each other (rank 16 &rarr; effective rank 64, alpha "
 "128, scaled by 1/4). The product of the concatenated pair IS the true mean of the four "
 "adapters, by construction. The same trick gives exact weighted interpolation between two "
 "LoRAs &mdash; used for the WiSE-FT-style hedge in the text pass (Part 4.11)."])
mathbox("The stage-3 gain",[
 "SFT winner (stage 2)   5.831   full dev-clean",
 "LoRA winner (avgA)     5.055   full dev-clean",
 "                      -0.776   the largest single-stage gain in the campaign"],None)

h2("1.6  Decoding")
body("Decoding settings are not cosmetic: the 6.5a sweep moved the 30-hour stack from 6.241 to "
 "5.515 without touching a weight. The configuration below is frozen and used for <i>every</i> "
 "comparison in the campaign, so model changes are never confused with decode changes.")
table(["Decode dial","Value","What it does, and what breaks if set wrong"],
 [["Block width","32","How many word-pieces are written at once. Must match the training grid: "
   "misaligned blocks are a train/serve mismatch the frozen decoder never saw"],
  ["Refinement steps","24","Passes of re-guessing before the block is finalised. Too few: "
   "low-confidence pieces get force-committed at the end"],
  ["Commit threshold","0.99","How confident the model must be to lock a piece in. At 0.95 it "
   "locks early mistakes that poison the rest of the block; hesitation beats confidence in a "
   "system that cannot take anything back"],
  ["EOS guard","0.90","A separate, higher bar for committing 'end of sentence'. Padding makes "
   "the model EOS-eager; without the guard it truncates final words"],
  ["Commit order","by confidence","Left-to-right ordering was tested and loses at width 32 "
   "&mdash; but the sign of this dial REVERSES with width (~2.5 pts), which is why the final "
   "sweep re-tests it"],
  ["Token budget","160 (5 blocks)","Longest real transcript measured is 113 pieces; a budget "
   "under the true maximum manufactures deletions"]],
 [30*mm,26*mm,None])
box("live","The final decode sweep &mdash; pre-registered, 13 arms, then ONE test-clean decode",[
 "Why re-sweep at all, when a sweep already ran? Because decode dials are <b>stack-sensitive</b>: "
 "the commit-order dial reverses sign with block width by about 2.5 points. A sweep run on last "
 "month's stack is evidence about last month's stack.",
 "The arms, frozen before any result: steps 16 / 32; threshold 0.95 / 0.995; EOS guard none / "
 "0.80; windowed variants w8s8, w8s24, w16s16, w16s24; word-group commits; iterative fill; "
 "left-to-right. Rule: CI-or-base on the paired-400, winners confirmed on full dev-clean, and "
 "then exactly one full test-clean decode of the final configuration. Test-clean is spent once."])

h2("1.7  How the winner is chosen, and how a broken run is caught")
diagram("Selection and safety, in flow",[
 "  DURING TRAINING                          AFTER TRAINING",
 "  ---------------                          ---------------",
 "  every epoch:                             all kept checkpoints (+ averages)",
 "    CTC dev-WER  --+                              |",
 "    48-clip decode |                              v",
 "    losses, gain,  |-> W&B dashboard      paired-400 decode + CI, ONE box",
 "    clip-rate,     |   (live curves)              |",
 "    grad-norm    --+                              v",
 "        |                                  complete separation?",
 "        v                                   yes -> candidate",
 "  KILL GATES (armed ep2)                    no  -> incumbent stays / tie-break",
 "   CTC gate        -> stop                        |",
 "   decode gate     -> stop                        v",
 "        |                                  full dev-clean confirm",
 "        v                                         |",
 "  checkpoint saved FIRST,                         v",
 "  then the gate fires                     FULL test-clean (2,620), ONCE",
 "  (evidence always survives)              = the only headline number",
])
box("senior","Why the checkpoint is written before the kill gate fires",[
 "A gate that stops a run and leaves nothing behind destroys the evidence you need to understand "
 "why it stopped. The order in the code is deliberate: save the checkpoint, then evaluate the "
 "gate, then exit.",
 "It is a small detail that turns a failure into a data point &mdash; a run killed at epoch 5 "
 "earlier in this project still produced a usable finding for about four dollars."])

h2("1.8  The machine, and the operational rules")
table(["Concern","Rule","The incident behind it"],
 [["Training host","Jarvis A100, everything under /home, run inside tmux","A paused instance "
   "wipes /workspace; a dropped laptop connection once killed four jobs"],
  ["Final decodes","ALL on the same box &mdash; never mixed across machines","Box-A100 vs "
   "Modal-A10G calibration: 125 of 400 clip hypotheses differ (Part 3.5)"],
  ["Checkpoints","Written to a temp name, then atomically renamed; RNG states saved","A crash "
   "mid-write must never leave a half-written checkpoint that looks valid"],
  ["Resume","Refuses to restart if any pinned setting differs from the original launch","A "
   "resumed run must provably be the same run"],
  ["Transfers","Open the file after download; hash it on the destination after upload","Five "
   "files silently corrupted, including the checksum list"],
  ["Screens","Cloud GPUs in parallel, spread across accounts with automatic failover","Three "
   "account spend-caps hit mid-experiment"],
  ["Monitoring","W&amp;B per epoch: losses, both loss terms, dev-WER, decode probe, gain, "
   "clip-rate, grad-norm, effective LR","Horizon risks are only visible if they are logged"]],
 [26*mm,62*mm,None])

pb()
h2("1.9  What changed, versus the block-4 3-stage pipeline that scored 4.60")
body("The previous production model is the reference point for everything here. This table is "
 "the complete list of differences, each with its reason.")
table(["Piece","Old (block-4, 30h)","New (PHASE-100)","Why"],
 [["Data","train-clean 30h (20,066 word types)","<b>train-clean-100, all clips (32,161 "
   "types)</b>","47% of worst-clip errors were on never-seen words"],
  ["Decoder","SDAR block-4","<b>SDAR block-32</b>","Wider blocks; the whole b32 campaign is "
   "built on it. Note: 4.60 lives in the b4 regime &mdash; cross-width comparisons are "
   "directional only"],
  ["Decode","width 4, 4 steps, thr 0.95, no EOS guard","<b>width 32, 24 steps, 0.99, EOS "
   "0.90</b>","6.5a sweep: 6.241 &rarr; 5.515 on the 30h stack"],
  ["Adapter start","warm-chained from earlier checkpoints","<b>from scratch</b>","A warm start "
   "contaminates attribution; user decision after the warm-start audit"],
  ["Grounding length","21 epochs","<b>6 epochs</b>","3 is far worse, 10 an exact tie &mdash; 21 "
   "was never evidence"],
  ["CE weight","0.445 (carried over)","<b>1.78</b>","Swept; ~1 WER point"],
  ["LR schedule","cosine","<b>WSD, cooldown 0.15</b>","Best single dial in the fleet; cooldown "
   "defended from both sides in the 22-arm round"],
  ["Warmup","silent fallback formula","<b>explicit 2,000 steps (SFT), 300 (LoRA)</b>","The "
   "fallback is ~5x wrong at scale; the code now refuses to run without an explicit value"],
  ["Width curriculum","none","<b>8 &rarr; 32 at step 4,000</b>","Removing it costs 12.2 points"],
  ["Trainer","one clip at a time","<b>batched, kernel-pinned</b>","~10x throughput, proven "
   "identical maths, re-proven live (textctl)"],
  ["Batch size","8","<b>16 with doubled LR (SFT)</b>","Won a matched-updates test"],
  ["SFT selection","best single epoch by dev-CE","<b>C16 checkpoint average, by decode + "
   "CI</b>","Dev-CE ranked backwards (Spearman &minus;1.0); the average beat every single "
   "epoch"],
  ["LoRA dials","inherited, unswept","<b>all 22 dials screened; 0 adopted, 3 challengers "
   "rejected</b>","Inherited &rarr; defended (Part 2.5)"],
  ["LoRA shipping","single checkpoint","<b>exact 4-way average (avgA)</b>","Tie-break on full "
   "dev-clean + averaging precedent"],
  ["Kill gates","none/disabled","<b>armed from epoch 2, block-32 calibrated</b>","A babble run "
   "once passed every proxy"],
  ["Ops","trusted transfers, manual discipline","<b>verified transfers, one-box decodes, full "
   "telemetry</b>","Documented losses"]],
 [24*mm,40*mm,42*mm,None])
box("lesson","And the things deliberately NOT changed",[
 "The conv adapter shape, the CTC-through-the-embedding-table trick, the core masked-block "
 "objective, force-full 0.3, gradient clip 1.0, LoRA rank/alpha/targets, and the Adam betas are "
 "all unchanged &mdash; but not because nobody looked. Each faced a direct challenger in this "
 "campaign and won or tied; three challengers (ff50, cd10/cd25, eosw05) lost with CI separation, "
 "which converts 'unchanged by default' into 'unchanged after a fight'. This project tracks "
 "which is which."])
pb()

# ═══════════════════════════════════════════════════ PART 2 — THE EVIDENCE
banner("PART 2","Every test, screen and probe run to find this recipe")
body("The from-scratch screen fleet chose the SFT recipe; the 22-arm verdict round defended the "
 "LoRA stage; six code audits and four data gates kept the code honest. This part lists all of "
 "it &mdash; winners and losers &mdash; because a setting is only as trustworthy as the "
 "alternatives it beat. The statistics behind every verdict are taught in Part 3.")

h2("2.1  The instrument, in one paragraph")
body("Every comparison is made on the same 400 dev-clean clips, decoded with the same frozen "
 "settings, on the same machine, and judged by a speaker-blocked paired bootstrap (10,000 "
 "resamples). A change is adopted only if its entire confidence interval sits on one side of "
 "zero; otherwise the incumbent stays. The win rule is written down before the result exists. "
 "Part 3 teaches why each of those clauses is there and what happened when one was missing.")

h2("2.2  The main screen fleet &mdash; 15 from-scratch arms, one change each")
body("All arms trained from scratch on the same base configuration (15 epochs &times; 250 steps, "
 "2,000-clip subset) and were decoded at the frozen settings. The two baselines are the same "
 "configuration with different random seeds; the gap between them (69.1 versus 176.0) is itself "
 "a finding &mdash; at this short horizon, models sit near a babble threshold where some escape "
 "and some do not, so any challenger had to beat a wide band, not a point.")
table(["Arm","What it changed","paired-400 WER","Verdict"],
 [["cold_s0 / cold_s1","nothing &mdash; the two baselines","176.03 / 69.06","the band to beat"],
  ["<b>wsd</b>","cosine &rarr; WSD schedule","<b>18.81</b>","<b>ADOPTED</b> &mdash; better on "
   "380 of 400 clips, worse on 1"],
  ["<b>curr</b>","width curriculum 8 &rarr; 32","<b>37.90</b>","<b>ADOPTED</b> &mdash; separated "
   "from both baselines"],
  ["<b>warm1000</b>","warmup 1,000 steps","<b>44.02</b>","<b>ADOPTED</b>"],
  ["warm100","warmup 100 steps","339.08","rejected &mdash; short warmup actively harms"],
  ["rm05 / rm15","remasking 5% / 15%","286.47 / 426.36","not adopted (see 2.4)"],
  ["cold21","21 epochs, no grounding","34.20","the compute-matched control"],
  ["<b>grounded</b>","6 CTC epochs then 15 joint","<b>17.03</b>","<b>grounding KEPT</b> &mdash; "
   "beats equal compute by 17.2 points"],
  ["tap13 / tap8","mid-encoder features (896-d)","236.19 / 264.14","rejected &mdash; final "
   "encoder layer stands"],
  ["b16x2 / b16r2","batch 16 with two LR rules","2-epoch telemetry","both matched baseline "
   "&mdash; batch 16 cleared to proceed"]],
 [26*mm,44*mm,26*mm,None])
body("<b>What the fleet teaches, row by row.</b> The <i>baseline pair</i> is the most "
 "under-appreciated line: had only one seed been run, wsd's 18.81 would have been credited "
 "against 176 instead of against a 69&ndash;176 band, and half the fleet's 'wins' would have "
 "been seed luck. The <i>warmup pair</i> brackets a dial from both sides in one screen &mdash; "
 "1,000 good, 100 catastrophic &mdash; which is what licenses the mechanism argument used to "
 "rescale it (Part 4.3). The <i>remask pair</i> shows a rejection being held honestly: remasking "
 "slows early convergence by design, so a 15-epoch screen is biased against it; it was recorded "
 "as 'not adopted, not dead' and re-tested at full scale in the 22-arm round, where it came back "
 "null. The <i>tap arms</i> reject a plausible theory (middle layers carry more phonetics) with "
 "160-point margins. And <i>b16x2/b16r2</i> shows the cheapest possible test being used for the "
 "narrowest possible claim: two epochs of loss telemetry can say 'not broken', and that is all "
 "it was used to say &mdash; the real batch verdict took two more experiments (Part 4.5).")

h2("2.3  The composition test &mdash; does the bundle hold together?")
box("concept","Why winners must be re-tested together, on a new seed",[
 "Five settings that each win alone can still fight when combined. And a set of winners chosen "
 "on one random seed may simply be a set of settings that suit that seed.",
 "So the campaign's gate was: put all the winners in one configuration, train it with a "
 "<b>fresh seed</b>, and require it to beat the best single configuration with CI separation. "
 "That is a real test with a real chance of failing &mdash; and it caught a genuine bug on its "
 "first attempt (a warmup value that was legal at one batch size and impossible at another; the "
 "launch assert fired exactly as designed)."])
mathbox("The bundle confirm (G5)",[
 "bundle  = grounding + WSD + warmup + batch 16 + curriculum, seed 7 (new)",
 "",
 "  bundle          14.81",
 "  best single     17.03   (grounded alone, seed 0)",
 "  difference      -2.21   interval [-3.09, -1.29]   separated -> PASS"],
 "Honest caveat, from the adversarial review: the two runs used different seeds, so the correct "
 "claim is 'the bundle is the best measured configuration', not 'these dials are worth exactly "
 "2.21 points'. The bundle IS the recipe that trained the 100-hour run &mdash; and the run's own "
 "outcome (5.831 vs the 30h comparator's 7.855) is the composition test at full scale.")

h2("2.4  The follow-up arms &mdash; questions raised while reviewing")
table(["Arm","The question","Result","Verdict"],
 [["g3 / g10","Is 6 grounding epochs right?","37.48 / 14.812","3 far worse; 10 an <i>exact</i> "
   "tie &mdash; 6 confirmed from both sides"],
  ["b98","Should Adam's beta2 be 0.98?","16.58","rejected &mdash; defaults stand"],
  ["clip2","Is clipping at 1.0 too harsh?","15.30","tie &mdash; 1.0 stands; later proven "
   "mechanically harmless (Part 4.7)"],
  ["eosw01","Down-weight padding EOS 10x?","28.39","rejected &mdash; the model needs that "
   "supervision to know when to stop"],
  ["<b>nocurr</b>","Does the curriculum earn its place?","<b>27.01</b>","<b>removing it costs "
   "12.2 points</b> &mdash; confirmed, same seed"],
  ["b8ctl","Batch 8 at the same epochs","11.65","beat the bundle &mdash; but with twice the "
   "optimiser updates"],
  ["<b>b16long</b>","Batch 16 at <i>matched updates</i>","<b>10.07</b>","<b>batch 16 wins</b> "
   "by 1.58 &mdash; the earlier gap was updates, not batch size"],
  ["b32b","Batch 32 at matched updates","9.37","won by 0.70, weakest interval measured; "
   "<b>not adopted</b>"],
  ["proj2 / convstack","Deeper or wider adapter, from scratch","240.88 / stalled at 1.00",
   "rejected &mdash; the plain conv adapter stands"]],
 [24*mm,46*mm,24*mm,None])
body("<b>What the follow-ups teach.</b> Each of these arms answers a specific objection rather "
 "than exploring. <i>g3/g10</i> is the bracketing pattern again: a dial is only 'right' if both "
 "neighbours are checked, and 10 being an exact tie is as informative as 3 being worse &mdash; "
 "it says the curve is flat past 6, so 6 is the cheapest safe point. <i>eosw01</i> is the first "
 "of three EOS-weighting rejections (eosw05 in the 22-arm round is the second at production "
 "scale): the discovery that ~47% of stage-2 training signal lands on padding EOS made "
 "down-weighting it look obviously right, and it lost by 13 points &mdash; the padding signal is "
 "load-bearing, because it is how the model learns to stop. <i>b8ctl/b16long</i> is the "
 "campaign's best confound story, taught fully in Part 4.5. <i>b32b</i> shows the adoption rule "
 "declining a nominal winner: a 0.70 win on the weakest interval of the campaign, single seed, "
 "that does not fit in 40 GB &mdash; recorded, not adopted.")

h2("2.5  The 22-arm LoRA verdict round (C10) &mdash; every dial, taught")
h3("The topic: converting an inherited stage into a defended one")
body("The stage-3 LoRA configuration was inherited from the previous pipeline &mdash; proven "
 "only by incumbency. Before the production LoRA trained, all of it was screened at once: "
 "<b>22 arms on the real 100-hour SFT checkpoint</b>, judged on the paired-400 with the "
 "pre-registered CI-or-incumbent rule. The headline is the shape of the outcome: <b>zero "
 "adoptions</b>. Twelve dials tied (the incumbent stands at its cost point), three challengers "
 "lost with CI separation (the incumbent is actively defended), one pair was null, and one arm "
 "was a live equality proof of the trainer itself. A round with zero adoptions is not a wasted "
 "round &mdash; it is the difference between a recipe you inherited and a recipe you can defend "
 "in a viva.")
table(["Arm","Dial","&Delta; vs incumbent (p400)","Verdict"],
 [["warmfrac","LoRA warmup 670 steps (fraction rule) vs 300","tie","incumbent stands"],
  ["wsd-vs-cosine","LR schedule for the LoRA stage","tie (null)","wsd chosen by rationale "
   "(see below)"],
  ["b16+2xLR","batch 16 with doubled LR, vs batch 8","tie","incumbent stands"],
  ["r8","LoRA rank 8 (half capacity)","tie","incumbent r16 stands"],
  ["r32","LoRA rank 32 (double capacity)","tie","incumbent r16 stands"],
  ["drop05","LoRA dropout 0.05 vs 0","tie","incumbent stands"],
  ["lrhi","LR 3e-4 (3x)","tie","incumbent 1e-4 stands"],
  ["lrlo","LR 3e-5 (0.3x)","tie","incumbent 1e-4 stands"],
  ["wd0","weight decay 0 vs 1e-2","tie","incumbent stands"],
  ["ff15","force_full 0.15 (half)","tie","incumbent 0.3 stands"],
  ["attn-only","LoRA on attention projections only (drop MLP)","tie","incumbent all-7 stands"],
  ["text50","mix 50% text-only batches into the LoRA stage","tie","not adopted"],
  ["<b>ff50</b>","force_full 0.5","<b>+0.289 [+0.02, +0.57]</b>","<b>REJECTED &mdash; defends "
   "0.3</b>"],
  ["<b>text100</b>","train on text only (no audio batches)","<b>+2.65 [+1.44, +3.88]</b>",
   "<b>REJECTED</b>"],
  ["<b>eosw05</b>","down-weight EOS 2x","<b>+3.94</b>","<b>REJECTED &mdash; defends EOS "
   "weighting</b>"],
  ["<b>cd10</b>","cooldown 0.10","<b>+2.88</b>","<b>REJECTED &mdash; defends 0.15</b>"],
  ["<b>cd25</b>","cooldown 0.25","<b>+13.6</b>","<b>REJECTED &mdash; defends 0.15</b>"],
  ["rev / revctl","remasking-revision pair","null [-0.18, +0.34]","not adopted"],
  ["textctl","sanity: batched trainer vs sequential, same config","== base exactly","equality "
   "PROVEN live"]],
 [22*mm,52*mm,38*mm,None])
h3("The ties, taught (12 arms): what a tie is evidence OF")
body("A tie under CI-or-incumbent is not 'no information'. Each tie says: within the resolution "
 "of a 400-clip paired instrument, this dial's neighbourhood is flat &mdash; so the incumbent "
 "stands, and the dial is retired as a cheap lever.")
bullets([
 "<b>warmfrac (670) and wsd-vs-cosine.</b> Warmup length and schedule shape both null at this "
 "stage &mdash; unlike SFT, where wsd was the biggest dial in the fleet. Teaching point: a "
 "LoRA continuation starts from a good model, so the early-training pathologies that warmup and "
 "schedules exist to manage are mostly absent. The user still chose wsd over cosine on a "
 "rationale, not a number: WSD's flat middle keeps the horizon flexible (extend without "
 "re-running the decay &mdash; exactly what the ep-21 extension needed), and it matches the "
 "stage-2 precedent. A null result licenses choosing on secondary criteria; it does not license "
 "claiming a win.",
 "<b>r8 / r32 (rank).</b> Rank is LoRA's capacity dial: rank r means the correction to each "
 "weight matrix lives in an r-dimensional subspace. Halving and doubling both tie, so the task's "
 "intrinsic dimension is comfortably under 8 &mdash; r16 stands because it is the incumbent, "
 "and the result retires 'more rank' as a hope for free WER.",
 "<b>drop05 (dropout).</b> LoRA dropout regularises the correction. A tie at 25 epochs on 27,857 "
 "clips says overfitting is not the binding constraint here &mdash; consistent with the "
 "extension result, where MORE training hurt decode quality via a different mechanism than "
 "classic overfit-to-noise.",
 "<b>lrhi / lrlo (3x and 0.3x LR).</b> A full order of magnitude around 1e-4 is flat. What would "
 "break further out is known from SFT screens (warm100's 339 WER is what a too-aggressive "
 "opening looks like), but within 10x the AdamW normalisation absorbs the difference.",
 "<b>wd0 (weight decay off).</b> Decay-to-zero on a LoRA pulls the correction back toward the "
 "base model. Removing it entirely ties &mdash; the correction is small enough that decay's "
 "restoring force is not what keeps it sane.",
 "<b>ff15 (force_full half).</b> force_full is the fraction of training examples whose block is "
 "fully masked &mdash; the hardest version of the task, matching the first decode pass at "
 "inference. Halving it ties, but see ff50 below: the dial has a cliff on the other side.",
 "<b>attn-only.</b> Dropping the MLP projections from the LoRA (fewer parameters, cheaper) ties. "
 "The incumbent all-7 stands on precedent, but this tie is the round's best cost-saving "
 "candidate if parameter count ever matters.",
 "<b>b16+2xLR.</b> The SFT-stage batch result does not transfer as a win here &mdash; another "
 "instance of the standing lesson that dials are stage-sensitive and regime-sensitive."])
h3("The rejections, taught (5 arms): the incumbents that are now actively defended")
bullets([
 "<b>ff50 (+0.289 [+0.02, +0.57]).</b> Push force_full to 0.5 and half of training is the "
 "no-context version of the task &mdash; the model under-trains on conditional refinement, "
 "which is most of what the 24 decode passes actually do. Separated worse. Together with the "
 "ff15 tie, force_full 0.3 is now bracketed: flat below, cliff above. An inherited number "
 "became a defended one.",
 "<b>text100 (+2.65 [+1.44, +3.88]).</b> Train the LoRA on text alone and it forgets how to "
 "read the adapter: audio grounding degrades measurably in 25 epochs. This is the "
 "catastrophic-forgetting end of the text-mixing spectrum, and it is why the in-flight text "
 "pass (Part 4.11) uses text.frac 0.5, a 0.25x learning rate, and only 2 epochs &mdash; every "
 "one of those guards exists because text100 showed where the cliff is.",
 "<b>eosw05 (+3.94).</b> The second EOS rejection, now at production scale. Even a gentle 2x "
 "down-weight of the padding EOS tokens costs almost 4 points. The ~47% of signal spent on "
 "padding looked like waste in the audit; it is actually the supervision that teaches the model "
 "where transcripts end. The decode-side EOS guard (0.90) plus full training-side weighting is "
 "the working division of labour.",
 "<b>cd10 (+2.88) and cd25 (+13.6).</b> Cooldown is the decay tail of WSD &mdash; the fraction "
 "of the run spent annealing to zero. Too short (0.10) and the model never settles: +2.88. Too "
 "long (0.25) and a quarter of the run trains at a crippled rate: +13.6, the worst number in "
 "the round. The incumbent 0.15 is defended from BOTH sides with separation &mdash; the "
 "strongest defence any dial in the recipe has."])
h3("The null and the sanity arm")
bullets([
 "<b>rev / revctl (null, [-0.18, +0.34]).</b> Remasking-revision &mdash; letting training "
 "re-open committed tokens &mdash; was 'not adopted, not dead' after the cold screens judged it "
 "unfairly at 15 epochs. Retested fairly here, at full scale, as a matched pair: null. Now it "
 "is dead by fair trial, which is a different and final status.",
 "<b>textctl (== base).</b> One arm existed only to prove the instrument: the batched trainer "
 "against the sequential reference, same configuration. Identical output, live, at production "
 "scale &mdash; re-proving in the field what the unit test proved in the lab. Cheap insurance: "
 "had ANY arm shown an effect, this arm is what would have certified the effect was real and "
 "not a trainer artifact."])
verdict([("VERDICT","<b>ZERO adoptions.</b> Twelve ties (incumbents stand), five CI-separated "
  "rejections (force_full 0.3, cooldown 0.15, and EOS weighting are now actively defended), one "
  "null pair (revision dead by fair trial), one live equality proof."),
 ("APPROACH","Screen every inherited dial at once, on the real checkpoint, paired-400, "
  "pre-registered CI-or-incumbent. A round designed so that 'nothing changed' is itself a "
  "publishable outcome."),
 ("EVIDENCE","ff50 +0.289 [+0.02,+0.57]; text100 +2.65 [+1.44,+3.88]; eosw05 +3.94; cd10 "
  "+2.88; cd25 +13.6; rev pair [-0.18,+0.34]; textctl byte-equal. Every dial in the production "
  "LoRA table of 1.5 traces to one of these rows.")])

h2("2.6  Decode-side and analysis probes")
table(["Probe","Question","Finding, and what it teaches"],
 [["6.5a decode sweep","Which decode dials matter?","threshold 0.99 and the EOS guard are the "
   "wins &mdash; 6.241 &rarr; 5.515 on the 30h stack. A decode sweep is the cheapest WER in the "
   "project: no training, pure read-out policy"],
  ["Fast-decode ablation","Can cosine/ReMDM schedules cut steps?","negative at 10h &mdash; "
   "block-4 stays the only good fast decode; fast+clean needs a high-mask curriculum retrain, "
   "not an inference trick"],
  ["Word-group commit gate","Force whole words to commit together?","null (14.79 vs 14.81) at "
   "screen &mdash; but re-listed in the final 13-arm sweep because decode dials are "
   "stack-sensitive"],
  ["CTC-bypass attribution","How much error is the decoder's fault?","names: 64% upstream; "
   "assembly errors: 20&ndash;28% decoder floor &mdash; tells you which component to spend on"],
  ["Worst-100 vocabulary analysis","What is actually failing?","47% of errors on words absent "
   "from training vocabulary &mdash; the finding that justified this entire phase"],
  ["Multi-token analysis","Where does remaining WER live?","~50% on multi-piece words, a 12x "
   "fail-rate gap that survives frequency control; the length-cap lever measured DEAD"],
  ["Encoder frame-rate check","Is 12.5 Hz too coarse?","largely exonerated: 74% of correct word "
   "endings are also sub-frame"]],
 [32*mm,42*mm,None])

h2("2.7  The code and data audits")
body("Six independent reviews were run over the whole stack &mdash; tokenizer, sequence lengths, "
 "training objective, decoder, encoder, end-to-end &mdash; each required to anchor every claim "
 "to a line of code or a stored artifact. They found four launch blockers and one significant "
 "measurement.")
table(["Finding","What it was","Status"],
 [["Kill gate could not be armed","The code refused to arm the decode gate at block 32 &mdash; "
   "a rule left from before block-32 baselines existed","<b>fixed</b> &mdash; arms with an "
   "explicit calibration flag; armed from ep2 in the production run"],
  ["LoRA probe used the wrong decode","The stage-3 quality probe was hard-wired to old decode "
   "settings &mdash; it would have judged checkpoints in the wrong regime","<b>fixed</b> before "
   "the 22-arm round ran"],
  ["Silent warmup fallback","Omitting warmup substitutes a formula ~5x wrong at this scale "
   "&mdash; no error, just a worse run","<b>fixed</b> &mdash; long runs refuse to start without "
   "an explicit value"],
  ["LoRA config gaps","Hard-coded warmup; a parsing bug that silently mangled list settings",
   "<b>fixed</b>"],
  ["<b>EOS padding measurement</b>","<b>~47% of stage-2 training signal lands on padding EOS "
   "tokens</b>","measured; the 'obvious' fix then lost twice (eosw01 at screen, eosw05 at "
   "production) &mdash; the signal is load-bearing"],
  ["Casing mismatch","Does lowercase-only text fragment in a mixed-case tokenizer?","killed: "
   "+0.26% tokens, 0.6% of running words"],
  ["Token id drift","Mask and EOS ids were hard-coded numbers taken on faith","now checked "
   "against the real tokenizer at every model load"],
  ["Off-vocabulary probability leak","Can the model waste probability on untrained slots?",
   "negligible &mdash; ~1e-11"]],
 [36*mm,None,44*mm])
box("lesson","What the audits are really for",[
 "None of the four blockers was a wrong <i>value</i> in the recipe. They were gaps between the "
 "recipe on paper and what the code could execute at a new scale &mdash; a gate that would "
 "crash, a probe that would measure the wrong thing, a fallback that would quietly degrade the "
 "run.",
 "That category of failure is invisible to a careful reading of your own plan, because the plan "
 "is right. It is only visible when someone reads the code that has to carry the plan out. The "
 "standing rule: 11 checklist items verified IN CODE before any run &mdash; every past error in "
 "this project was an unverified assumption."])
pb()

# ═══════════════════════════════════════════════ PART 3 — INSTRUMENTS & STATISTICS
banner("PART 3","Instruments &amp; statistics &mdash; how this project knows what it knows")
body("Every verdict in Parts 1 and 2 rests on a small set of statistical machinery. This part "
 "teaches each piece: what it is, why it is built that way, and the incident that made it "
 "non-negotiable. A reader who absorbs this part can audit every number in the document.")

h2("3.1  The paired bootstrap: the only adoption instrument")
h3("The topic: measuring a difference, not two numbers")
body("The naive comparison &mdash; decode set X with model A, decode it with model B, compare "
 "the two averages &mdash; wastes most of its statistical power. Clip difficulty varies "
 "enormously (a clean short sentence versus a fast clip full of names), and that variance lands "
 "in BOTH averages as noise. The paired design removes it: both models transcribe <i>the same "
 "400 clips</i>, and the quantity analysed is the per-clip difference. On clip 17, who did "
 "better, and by how much? Clip difficulty cancels out of a difference; only the models' "
 "disagreement remains.")
body("The <b>bootstrap</b> then answers 'is this difference real or sample luck?': resample the "
 "400 clips with replacement 10,000 times, compute the mean difference in each resample, and "
 "read off the middle 95% of the 10,000 answers. That range &mdash; e.g. '&minus;2.35 to "
 "&minus;0.82' &mdash; is the confidence interval. It costs nothing but compute and makes no "
 "distributional assumptions about WER, which is good, because per-clip WER is wildly "
 "non-normal (most clips are perfect; a few are disasters).")
box("pitfall","What breaks without pairing",[
 "The measured seed band at screen scale was 69&ndash;176 WER &mdash; two IDENTICAL "
 "configurations, different seeds. Unpaired comparison at that noise level can rank almost "
 "anything above almost anything. Every unpaired number in this project's history that was "
 "later re-measured paired moved &mdash; some by enough to flip the verdict."])

h2("3.2  Speaker blocking: resampling the right unit")
body("The 400 clips are not 400 independent draws. They come from 40 speakers, and a speaker is "
 "a bundle of correlated difficulty: accent, pace, recording chain, book register. If model A "
 "happens to struggle with one speaker, it struggles on ALL of that speaker's clips at once. "
 "A clip-level bootstrap treats those as independent evidence and reports an interval that is "
 "too narrow &mdash; confident nonsense.")
body("The fix: resample <b>speakers</b>, not clips. Each of the 10,000 resamples draws 40 "
 "speakers with replacement and takes all of each drawn speaker's clips together. The interval "
 "widens to reflect the true effective sample size &mdash; closer to 40 than 400. What breaks "
 "otherwise: adoptions driven by one lucky speaker, which then evaporate on full dev-clean. The "
 "avgA-vs-cand24 tie-break (Part 1.5) is what honest intervals look like in practice: the "
 "400-clip instrument and the full set mildly disagreed, and the interval correctly said "
 "'cannot tell'.")

h2("3.3  CI-or-incumbent, and pre-registration")
box("concept","The adoption rule &mdash; 'complete separation or the incumbent stays'",[
 "A change is adopted <b>only if the entire confidence interval sits on one side of zero.</b> "
 "If the range includes zero &mdash; say &minus;0.3 to +1.2 &mdash; the result is a coin flip "
 "and the incumbent stays, no matter how pretty the point estimate.",
 "Why the incumbent and not the better point estimate? Because the incumbent carries a track "
 "record the challenger does not, and because a rule that adopts on point estimates will, over "
 "22 arms, adopt several pieces of pure noise (at 5% error per arm, roughly one false adoption "
 "per round is EXPECTED). The 22-arm round returning zero adoptions is the rule working, not "
 "the round failing.",
 "The near-miss that bought this rule: a checkpoint was once adopted on a 0.021-point "
 "difference &mdash; noise wearing a result's clothing."])
box("concept","Pre-registration: deciding the rule before seeing the result",[
 "Every gate in this campaign &mdash; the bundle confirm, the 22-arm round, the ep-21 extension "
 "trigger, the text-pass verdict, the final decode sweep &mdash; had its win condition written "
 "down before any result existed. This is the difference between a verdict and a "
 "rationalisation: with 22 numbers on the table and freedom to choose the rule afterwards, a "
 "motivated analyst can 'win' almost any round.",
 "Pre-registration also protects the negative results. The ep-21 extension rule fired, the "
 "extension ran, and it lost &mdash; and because the rule was registered, the loss is a clean "
 "finding ('slope does not predict decode quality here') rather than an embarrassment to be "
 "buried."])

h2("3.4  The three times loss lied about WER")
body("The single most expensive lesson in this project, learned three separate times: <b>the "
 "training and validation losses are not the metric.</b> Selection is by decoding, always.")
table(["Incident","What the loss said","What decoding said"],
 [["1. Dev-CE vs the objective fix","'a tie' &mdash; dev cross-entropy ranked the fixed "
   "objective level with the old one; measured rank correlation with WER: <b>Spearman "
   "&minus;1.0</b>, perfectly backwards","the fix was worth <b>7.29 &rarr; 6.05</b> test-clean "
   "&mdash; the largest single improvement in the project's history, nearly buried by its own "
   "cheap metric"],
  ["2. The e2e no-CTC run","ablation metric 0.71, char-diff healthy, every proxy green","<b>112 "
   "WER babble</b>. Char-diff measures dependence on the audio, not accuracy. This incident is "
   "why in-training decode-WER kill gates exist"],
  ["3. The ep-21 extension","training-loss slope &minus;0.0035/ep, comfortably past the "
   "pre-registered &minus;0.002 extension trigger &mdash; 'still learning'","the extension tail "
   "decoded <b>worse</b> (5.9&ndash;6.2 vs 5.4&ndash;5.9 paired-400); no extension checkpoint "
   "survived selection"]],
 [30*mm,None,None])
box("lesson","Why loss and WER can disagree, mechanically",[
 "Cross-entropy rewards probability mass on the reference token at every position, under "
 "teacher forcing &mdash; the model always sees a correct prefix. Decoding is a different game: "
 "errors compound, commitment order matters, and calibration (WHEN the model is confident) "
 "matters more than average confidence. A model can sharpen its distributions (loss falls) "
 "while becoming worse-calibrated at the 0.99 commit threshold (WER rises). That is the "
 "leading explanation for incident 3.",
 "Roles, therefore: <b>gauges monitor and gate</b> (loss curves and 48-clip probes may stop a "
 "disaster), <b>the paired-400 selects</b>, <b>full dev-clean confirms</b>, <b>test-clean "
 "reports, once</b>. A number from one role is never used for another."])

h2("3.5  The instrument-calibration lesson: never cross machines")
mathbox("Box A100 vs Modal A10G, same checkpoint, same 400 clips, same decode config",[
 "clips whose HYPOTHESIS text differs:   125 / 400   (31%)",
 "corpus-level WER delta:                0.085 pp    (tiny)"],
 "Different GPUs, different kernels, different non-determinism &mdash; tiny numeric "
 "differences flip low-margin commits, which cascade through a block. The AGGREGATE barely "
 "moves, but the per-clip differences a PAIRED test feeds on are heavily contaminated.")
body("The consequence is a standing rule: <b>a paired comparison is valid only if both sides "
 "were decoded on the same machine.</b> A cross-instrument CI is not a wide CI &mdash; it is a "
 "wrong one, because machine noise masquerades as model disagreement at exactly the per-clip "
 "level the bootstrap resamples. All final decodes of this campaign &mdash; the selection "
 "ladder, the tie-break, the pending sweep and test-clean &mdash; run on one box. What breaks "
 "otherwise: with 125/400 hypotheses differing for non-model reasons, a paired instrument can "
 "manufacture 'separation' out of hardware.")
verdict([("VERDICT","One instrument (paired-400, speaker-blocked bootstrap, 10k resamples), one "
  "rule (CI-or-incumbent, pre-registered), one machine per comparison, and selection by "
  "decoding &mdash; never by loss."),
 ("APPROACH","Every clause above was purchased by a named incident: the 0.021 near-miss, the "
  "seed band, the Spearman &minus;1.0, the 112-WER babble, the extension loss, the 125/400 "
  "calibration finding."),
 ("EVIDENCE","This part IS the evidence index; every verdict strip in the document cites "
  "intervals produced by exactly this machinery.")])
pb()

# ═══════════════════════════════════════════════════ PART 4 — SURVIVORS TAUGHT
banner("PART 4","The survivors, taught &mdash; what each idea is, before what we set it to")
body("Everything in this part is in the shipped recipe or in flight. Each section starts with "
 "the general idea, then the mechanism, then our evidence, then what breaks if it is set wrong.")

h2("4.1  The grounding stage")
h3("The topic: two teachers who want different things")
body("There are two ways to tell this adapter it is wrong. <b>CTC loss</b> compares the "
 "adapter's output directly against the words that were said &mdash; a strict alignment teacher "
 "who cares only 'does this sound match that word'. <b>Cross-entropy through the decoder</b> "
 "asks a different question: given what the adapter produced, can the frozen decoder write the "
 "right text? That teacher cares about being <i>readable</i>, not about being right about "
 "audio.")
body("Early in training, the second teacher is nearly useless. The adapter's output is noise, "
 "the decoder cannot read noise, and the gradient it sends back is mostly meaningless &mdash; "
 "worse, it pulls the adapter toward 'whatever is easy for the decoder to read' before the "
 "adapter can hear anything. So the pipeline runs the strict teacher alone first. That is the "
 "grounding stage.")
box("concept","What grounding is NOT &mdash; a correction this project had to make",[
 "It would be natural to assume grounding is what makes the model good at difficult audio. It "
 "is not. The word-level analysis of Part 5 shows a grounded model's advantage lands mostly on "
 "<i>easy, common</i> words. And the 2026-08-05 finding sharpened it further: grounding is not "
 "legibility either &mdash; an SFT adapter alone, zero LoRA, already near-transcribes.",
 "The accurate description is narrower: grounding produces a better <b>starting point</b> for "
 "the joint stage. An initialisation trick, not a repair for a failure mode."])
mathbox("The evidence, and why the control is the interesting part",[
 "grounded    6 CTC epochs + 15 joint  =  21 epochs total  ->  17.03",
 "cold21      21 joint epochs          =  21 epochs total  ->  34.20",
 "                                      difference  -17.17  [-19.99, -14.74]",
 "",
 "length check:  3 epochs -> 37.48 (much worse)",
 "               6 epochs -> 14.81 (the recipe)",
 "              10 epochs -> 14.812 (exact tie: extra grounding is free, not useful)",
 "",
 "at 100h scale: final CTC 0.1001 in 6 epochs (champion-era mark was 0.139)"],
 "The control is what makes this believable. Both runs got 21 epochs &mdash; identical compute, "
 "identical data. The only difference is whether the first 6 had the second teacher switched "
 "on. Without cold21, 'grounding helps' is indistinguishable from 'more training helps'.")
verdict([("VERDICT","<b>KEEP.</b> Six epochs of CTC-only training before the joint stage."),
 ("APPROACH","Compute-matched control rather than a no-grounding baseline, so the comparison "
  "isolates the stage and not the budget. Length bracketed from both sides."),
 ("EVIDENCE","17.03 vs 34.20, interval [-19.99, -14.74]. Length 3/6/10 -> 37.48 / 14.81 / "
  "14.812. Production run: CTC 0.1001 at 6 epochs.")])

h2("4.2  The learning-rate schedule (WSD)")
h3("The topic: how fast should the model learn, over time?")
body("A learning rate is the size of the step the optimiser takes. Too big early and training "
 "explodes; too big late and the model bounces around the answer instead of settling into it. "
 "The classic choice, <b>cosine</b>, curves smoothly down to nearly zero &mdash; simple, but it "
 "forces you to fix the run length before you start, since the curve's shape depends on it.")
body("<b>WSD</b> means Warmup, Stable, Decay: ramp up briefly, hold a constant rate for most of "
 "the run, then decay sharply at the end (our cooldown, 15% of steps). The long flat middle "
 "does the bulk of the learning; the short decay converts a roughly-good model into a settled "
 "one &mdash; and the flat middle means the horizon stays flexible: extend the run and only the "
 "decay needs re-running.")
box("win","The evidence, at both stages",[
 "<b>SFT stage:</b> the single biggest training-side dial in the fleet &mdash; 18.81 versus "
 "baselines at 69.06 and 176.03, better on 380 of 400 clips and worse on exactly one. Far "
 "outside seed noise; the most secure adoption in the recipe.",
 "<b>LoRA stage:</b> wsd-vs-cosine screened NULL &mdash; a continuation from a good model has "
 "none of the early-training pathology a schedule shape manages. The user chose WSD anyway, on "
 "rationale: horizon flexibility (the ep-21 extension exercised exactly this) and stage-2 "
 "precedent. A null licenses choosing on secondary criteria; it does not license claiming a "
 "win, and this document does not.",
 "<b>The cooldown value is the defended part:</b> cd10 +2.88 and cd25 +13.6, both CI-separated "
 "worse in the 22-arm round. Too little decay and the model never settles; too much and a "
 "quarter of the run trains crippled. 0.15 is bracketed from both sides."])
verdict([("VERDICT","<b>ADOPT.</b> WSD with cooldown 0.15, in all three stages."),
 ("APPROACH","Screened as a single-variable arm at SFT (after an earlier attempt to adopt it "
  "UNSCREENED was caught in review and reversed); re-screened at the LoRA stage; the cooldown "
  "fraction bracketed by challengers."),
 ("EVIDENCE","SFT: 18.81 vs 69.06/176.03, 380-of-400. LoRA: schedule shape null; cooldown "
  "defended by cd10 (+2.88) and cd25 (+13.6).")])

h2("4.3  Warmup")
h3("The topic: why you do not start at full speed")
body("Adam keeps running estimates of how big and how noisy recent gradients have been, and "
 "sizes its steps with them. At the very start it has no history &mdash; the estimates are "
 "unreliable, and a full-size step taken on an unreliable estimate can throw the model "
 "somewhere it never recovers from. Warmup ramps the learning rate up from near zero over the "
 "first stretch, so that by the time full speed arrives, the optimiser's statistics are "
 "trustworthy.")
box("senior","The subtle decision: is warmup a fraction of the run, or a fixed number of steps?",[
 "Screens found 1,000 warmup steps good and 100 catastrophic (339 WER). Those screens were "
 "3,750 steps long, so 1,000 was 27% of the run &mdash; scaled as a fraction to the 100h run, "
 "that would mean ~14,000 warmup steps.",
 "The accepted argument: warmup is a <i>fixed-size job</i>. Its purpose &mdash; letting Adam's "
 "statistics settle &mdash; takes a certain number of updates and does not care how long the "
 "run is. So the recipe uses <b>2,000 steps absolute</b> at SFT: double the good point, twenty "
 "times the bad one. The LoRA stage uses 300 (and the warmfrac-670 challenger tied, confirming "
 "the flat region); the extension restart used 150, because a continuation from a trained "
 "state needs even less.",
 "This is the one place mechanism reasoning overrode a literal reading of a screen, and it is "
 "flagged as such. What breaks if wrong: too short is warm100's 339-WER catastrophe; too long "
 "merely wastes a slice of the run at reduced LR."])
verdict([("VERDICT","<b>ADOPT, rescaled.</b> 2,000 steps at SFT, 300 at LoRA, 150 at "
  "continuations &mdash; absolute, never a silent fraction."),
 ("APPROACH","Screen for the value, mechanism for the scaling; the fraction rule then "
  "re-challenged at the LoRA stage (warmfrac 670) and it tied."),
 ("EVIDENCE","1,000 good / 100 catastrophic (339 WER); warmfrac tie in the 22-arm round; the "
  "trainer refuses to start a long run without an explicit value.")])

h2("4.4  The width curriculum")
h3("The topic: teaching with an easier version of the task first")
body("A curriculum means starting on an easier version of the problem and moving to the real "
 "one once the basics are in place. Here the difficulty dial is block width. With <b>blocks of "
 "8</b>, each guess has more settled text nearby to lean on &mdash; a gentler task. With "
 "<b>blocks of 32</b>, the model must commit thirty-two pieces largely in parallel. The "
 "production schedule is <b>[[4000, 8], [rest, 32]]</b>: width 8 for the first 4,000 steps, "
 "then 32 to the end. One rule is enforced in code: a curriculum must END at the deployment "
 "width &mdash; a model trained narrow and decoded wide collapses (measured), so the trainer "
 "refuses any schedule that does not finish at 32.")
box("win","The test that saved it from being cut",[
 "The curriculum's own screen number (37.90 vs 69.06/176.03) sat inside the seed-noise band, "
 "so its individual contribution was genuinely uncertain &mdash; it was flagged as the "
 "weakest-evidenced dial in the recipe.",
 "The clean test: take the full winning configuration and remove ONLY the curriculum, same "
 "seed. Result <b>27.01 versus 14.81</b> &mdash; removing it costs 12.19 points, interval "
 "[10.57, 14.17]. It earns its place decisively.",
 "Note what changed: not the conclusion, but its evidence class &mdash; from 'won a noisy "
 "screen' to 'proven necessary in the actual configuration'. When a dial's own screen is "
 "inside the noise band, stop arguing and ablate."])
verdict([("VERDICT","<b>ADOPT.</b> Width 8 for the first 4,000 steps, then width 32."),
 ("APPROACH","Ablation from the winning configuration on the same seed, because the solo "
  "screen could not separate from seed noise."),
 ("EVIDENCE","Ablation 27.01 vs 14.81, interval [10.57, 14.17]. End-at-deployment-width "
  "enforced in code; violating it is a measured collapse.")])

h2("4.5  Batch size and the learning-rate rule that goes with it")
h3("The topic: how many examples per step, and why it is not free")
body("A training step processes a batch of examples, averages their gradients, and takes one "
 "optimiser step. A bigger batch gives a cleaner gradient and uses the GPU better &mdash; but "
 "for a fixed amount of data it means <i>fewer</i> steps, and steps are themselves a resource: "
 "models learn by taking steps. The standard coupling: double the batch, roughly double the "
 "learning rate, because the averaged gradient is less noisy so a larger step is safe.")
mathbox("The three-experiment sequence, in order",[
 "1. cheap check (2 epochs of loss curves)   -> batch 16 'safe'   [true but shallow]",
 "2. full run, same EPOCHS:  batch 8  11.65  vs  batch 16  14.81",
 "                                    -> batch 8 better by 3.16   [confounded!]",
 "   ...but batch 8 at the same epochs takes TWICE the optimiser steps.",
 "3. full run, same UPDATES: batch 16  10.07 vs  batch 8   11.65",
 "                                    -> batch 16 better by 1.58  [-2.35, -0.82]",
 "",
 "   follow-up: batch 32, matched updates -> 9.37, better by 0.70 [-1.38, -0.08]",
 "              adopted? NO - weakest interval of the campaign, single seed,",
 "              and it does not fit in 40 GB as configured.",
 "   LoRA stage: b16+2xLR re-screened there -> tie; batch 8 stands in stage 3."],
 "A claim about batch size is meaningless until you say what was held constant. Hold epochs "
 "fixed and bigger batches mean fewer updates (hurts); hold updates fixed and they mean more "
 "data per update (helps). The middle experiment, taken at face value, would have sent the "
 "recipe the wrong way.")
verdict([("VERDICT","<b>ADOPT</b> batch 16 + doubled LR + 30 epochs at SFT; batch 8 stands at "
  "the LoRA stage (its challenger tied)."),
 ("APPROACH","Three tests, each fixing the confound in the one before; then the winner "
  "re-challenged in the other stage rather than transplanted."),
 ("EVIDENCE","10.07 vs 11.65 at matched updates [-2.35, -0.82]; b32b declined at 0.70 "
  "[-1.38, -0.08]; LoRA-stage b16+2xLR tie.")])

h2("4.6  The loss balance (CE weight)")
h3("The topic: two losses, one model, one number to trade them")
body("Stage 2 trains both losses at once, so something must set their relative importance: "
 "total loss = CE weight &times; (decoder loss) + (CTC loss). Too low and the model optimises "
 "for audio alignment while staying hard to read; too high and it produces decoder-friendly "
 "text that drifts from what was said.")
box("win","Why this one is a lesson about inherited numbers",[
 "The value in use was 0.445, carried over from an earlier configuration &mdash; never chosen "
 "for this setup, just never questioned. A sweep found <b>1.78</b>, worth about a full WER "
 "point (+0.85 at screen scale). Roughly four times the inherited value, sitting unquestioned "
 "in the config for the whole project.",
 "Above 1.78 the sweep was inconclusive rather than worse &mdash; so 1.78 is 'best measured', "
 "not 'the peak'. This is the number that created the standing rule: every dial is either "
 "swept, or listed as inherited-and-untested. No third category called 'fine, presumably'."])
verdict([("VERDICT","<b>ADOPT.</b> CE weight 1.78 in stage 2."),
 ("APPROACH","A user challenge to an inherited number, run as a real sweep. The winner then "
  "rode inside every later screen and the production run, so it is validated in its regime."),
 ("EVIDENCE","~1 WER point over 0.445 at screen; carried through the 5.831 SFT winner.")])

h2("4.7  Gradient clipping &mdash; a worry retired by mathematics")
h3("The topic: a safety rail that turned out to be a participant, then harmless")
body("Gradient clipping caps how large a single update can be: if the gradient's norm exceeds "
 "the threshold, the whole gradient is scaled down to it. Normally thought of as insurance "
 "against rare explosive steps &mdash; but in the production LoRA stage it engaged on "
 "<b>82&ndash;86% of steps</b>, with the raw norm drifting 2.8 &rarr; 5.0. That looks like the "
 "cap has become a hidden, shrinking learning rate.")
box("lesson","The numerical experiment that settled it",[
 "<b>AdamW is (approximately) scale-invariant.</b> Adam divides each update by the running RMS "
 "of recent gradients &mdash; scale every gradient down by the same factor and the "
 "second-moment estimate scales down too, so the step barely changes. Clipping most steps is "
 "therefore NOT equivalent to reducing the learning rate. A direct numerical experiment "
 "confirmed it, and found the transient effect is mildly ACCELERATING, via a bias in the "
 "second-moment estimate.",
 "The one real effect: clipping is uneven. A spiky batch (norm 2x the cap) is down-weighted "
 "relative to a calm one by 1.5&ndash;2x. Open question, recorded for a future test: "
 "rare-word-heavy batches plausibly spike more &mdash; are they systematically under-trained? "
 "That would connect this dial to the multi-token bottleneck.",
 "What breaks otherwise: with SGD this clip-rate WOULD be a hidden LR schedule and the worry "
 "would be justified. The exoneration is optimiser-specific &mdash; a nice example of a "
 "conclusion that does not transfer across optimisers."])
verdict([("VERDICT","<b>KEEP 1.0</b> &mdash; defended by test (clip2 tie, 15.30 vs 14.81 "
  "[-0.45, +1.47]) and by mechanism (AdamW scale-invariance, verified numerically)."),
 ("APPROACH","Telemetry first (log the clip rate), then a paired test, then &mdash; when "
  "production telemetry re-raised the worry at 82-86% engagement &mdash; a numerical "
  "experiment on the optimiser itself."),
 ("EVIDENCE","Screen tie; scale-invariance experiment; residual effect quantified at "
  "1.5-2x down-weighting of spiky batches, with the rare-word question filed.")])

h2("4.8  The adapter architecture")
h3("The topic: how much machinery does the translation need?")
body("The adapter is one convolution across time (kernel 3: each output looks at three "
 "neighbouring frames) followed by a linear projection into the decoder's embedding space, "
 "normalised and scaled. It is deliberately small. Three challenges were run:")
bullets([
 "<b>A deeper projector</b> (extra residual layer). In an earlier warm-start test it looked "
 "better &mdash; but the control was missing: adding trainable parameters to a frozen system "
 "helps regardless of WHERE you add them. With the control run (train the existing conv "
 "equally hard): 6.37 vs the deep projector's 6.487. The advantage was capacity, not depth. "
 "From scratch, proj2 scored 240.88 &mdash; separated worse on 352 of 400 clips.",
 "<b>A wider temporal front-end</b> (stacked convs, ~880 ms context, aimed at multi-piece "
 "words). From scratch it did not train at all &mdash; stalled at CTC 1.00 even with zero-init "
 "residuals, which localises the stall to the temporal front-end itself, not the "
 "initialisation as previously suspected.",
 "<b>Mid-encoder features</b> (layer 8 or 13 instead of the final layer, on the theory that "
 "middle layers carry more phonetic detail): 264.14 and 236.19. Rejected with huge margins."])
box("lesson","Why this counts as a strong result rather than a boring one",[
 "The plain adapter was challenged from three independent directions &mdash; deeper, wider, "
 "different input &mdash; each in a fair from-scratch test, and won all three. 'We kept the "
 "simple thing' is a much stronger statement after that than before it. What breaks otherwise: "
 "more machinery in the adapter does not merely fail to help &mdash; in this regime it fails "
 "to TRAIN, which is worse."])
verdict([("VERDICT","<b>KEEP the plain conv adapter</b> &mdash; kernel 3, stride 1, ~5M "
  "parameters."),
 ("APPROACH","Challenge from every direction that could plausibly win, from scratch, in the "
  "phase's own regime; warm-started evidence explicitly demoted to attribution-only."),
 ("EVIDENCE","proj2 240.88; convstack stalled at 1.00; taps 236.19/264.14; the missing "
  "control run: 6.37 vs 6.487 &mdash; capacity, not depth.")])

h2("4.9  The decode configuration")
h3("The topic: the model is fixed, and there is still a decision to make")
body("Once training ends the weights are frozen &mdash; but how you <i>read out</i> from them "
 "is still a set of choices, worth 6.241 &rarr; 5.515 on the 30-hour stack. The most important "
 "is the <b>commit threshold</b>. Recall how block diffusion writes: guess all 32 slots, keep "
 "the confident ones, re-guess the rest. The threshold is how confident 'confident' must be. "
 "At 0.95 the model locks in pieces it is fairly sure about &mdash; and a mistake locked early "
 "poisons everything after it, because later pieces are written to agree with it. At <b>0.99</b> "
 "it hesitates, and the pieces that do commit are far more often right. Hesitation beats "
 "confidence in a system that cannot take anything back.")
body("The <b>EOS guard</b> (0.90) is a separate, higher bar for committing 'end of sentence'. "
 "It exists because that token is over-trained: padding fills the tail of every training "
 "target with it (the measured 47% of signal), so the model is EOS-eager and truncates final "
 "words without the guard. Note the division of labour the campaign converged on: keep the "
 "training-side EOS signal at full weight (eosw01 and eosw05 both lost) and manage the "
 "eagerness at decode time with the guard.")
box("live","Why the FINAL sweep re-tests dials that already lost",[
 "Decode dials are <b>stack-sensitive</b>: the commit-order dial reverses sign with block "
 "width by about 2.5 points. 'Left-to-right loses' is a fact about the stack it was measured "
 "on. So the pre-registered 13-arm final sweep re-tests steps, thresholds, EOS settings, "
 "windowed variants, word-group commits, iterative fill and l2r &mdash; on the FINAL stack, "
 "CI-or-base, before the single test-clean decode. Cheap relative to what an un-swept decode "
 "would silently leave on the table."])
verdict([("VERDICT","<b>FROZEN</b> at width 32, 24 steps, threshold 0.99, EOS guard 0.90, "
  "budget 160 &mdash; used for every comparison; final 13-arm sweep pending on the final "
  "stack."),
 ("APPROACH","Sweep one factor at a time on the instrument, freeze the winner so no model "
  "comparison is contaminated by a decode difference, and re-sweep when the stack changes "
  "&mdash; because decode verdicts do not transfer across stacks."),
 ("EVIDENCE","6.5a sweep 6.241 &rarr; 5.515; commit-order sign reversal ~2.5 pts across "
  "widths; fast-decode ablation negative (cosine/ReMDM tricks fail; fast+clean needs a "
  "high-mask curriculum retrain).")])

h2("4.10  Checkpoint averaging &mdash; the free WER nobody has to train for")
h3("The topic: why the mean of several good models beats the best of them")
body("Late in training, checkpoints orbit a shared basin: each epoch is the same model plus a "
 "different sample of last-epoch noise. Averaging their weights cancels the noise while "
 "keeping the signal &mdash; a poor man's ensemble that costs nothing at inference, because "
 "the average is just another set of weights. It works only when the checkpoints are close "
 "enough to be linearly connected; average across a basin boundary and you get rubbish.")
mathbox("Both stages, measured",[
 "stage 2 (C16):  average of epochs 25-30  ->  5.831 full dev-clean",
 "                beat the best SINGLE epoch, CI-separated",
 "",
 "stage 3 (avgA): average of cands 22-25   ->  5.547 p400,  5.055 full dev",
 "                vs best single cand24        5.440 p400,  5.093 full dev",
 "                full-dev tie-break CI [-0.075, +0.146] -> tie; avgA ships"],
 "The construction matters for LoRAs: avg(B)&middot;avg(A) &ne; avg(B&middot;A), so avgA is "
 "built by block-concatenation (rank 16 &rarr; 64, alpha 128, scale 1/4) &mdash; the EXACT "
 "mean, not the naive one. The same construction gives exact two-model interpolation, used for "
 "the text-pass hedge below.")
verdict([("VERDICT","<b>ADOPT</b> at both stages: C16 average ships stage 2; avgA ships "
  "stage 3."),
 ("APPROACH","Tested first where it is cheap (the run's own late checkpoints); adopted at "
  "stage 3 on a tie via the declared precedent rather than a re-roll."),
 ("EVIDENCE","C16 CI-separated over every single epoch; avgA 5.055 vs cand24 5.093, tie; "
  "exact block-concat construction avoids the naive-averaging trap.")])

h2("4.11  The text-domain pass &mdash; IN FLIGHT")
h3("The topic: a model's expectations about language are a resource")
body("A language model is a set of expectations: after 'the carriage rolled down the', some "
 "continuations feel natural. Our decoder's expectations were shaped by modern web and "
 "technical text; LibriSpeech is nineteenth-century literary prose read aloud. When the "
 "decoder is unsure what it heard, it falls back on expectations tuned for the wrong register "
 "&mdash; and the R-WER word list quantifies the target: <b>923 dev-clean word types absent "
 "from the 100-hour training vocabulary</b>, frozen before any decode so the metric cannot be "
 "gamed.")
box("live","The run, stamped as running (2026-08-12)",[
 "<b>Configuration:</b> continuation of avgA; LR 2.5e-5 (0.25x); warmup 150; 2 epochs; "
 "text.frac 0.5 &mdash; half text batches, half audio. Every guard traces to the 22-arm "
 "round's text100 rejection (+2.65): text-only training forgets audio, so mix, go slow, stop "
 "early.",
 "<b>Corpus v2:</b> 7.82M lines / 158M words &mdash; a full-pass rate-0.20 rebuild of "
 "openslr-11 with a verbatim contamination guard: 11 exact-line and 273 8-gram overlaps "
 "dropped, 5,301 eval transcripts protected. v1 (29M words) FAILED the coverage preflight "
 "(75.9% of target types &lt; the 85% bar) and was rebuilt rather than excused. v2 covers "
 "88.0% against a full-corpus ceiling of 93.2% &mdash; 41 of the 923 target types appear "
 "nowhere in the entire 800M-word source (invented book words; no corpus can teach them).",
 "<b>Verdict, pre-registered, two gates:</b> first non-inferiority on full dev-clean (upper "
 "CI &lt; +0.15pp &mdash; the pass must not damage the general model), THEN one-sided "
 "superiority on R-WER (the rare-word tail it exists to help). Probes so far: 5.0 / 5.2 / 4.9 "
 "/ 4.8 / 5.0 / 4.5 against baseline 5.063 &mdash; flat-to-better, promising, NOT a verdict.",
 "<b>The hedge:</b> if the full pass overshoots, a 50/50 WiSE-FT-style exact blend of avgA and "
 "the text-passed model (via the block-concat interpolation of 4.10) is the pre-declared "
 "fallback arm."])
box("pitfall","The contamination guard, and why it is non-negotiable",[
 "Some of the books LibriSpeech was read from are on Project Gutenberg. Train on a page "
 "containing a test sentence and the model can recite it &mdash; the score improves and the "
 "improvement is worthless. So the corpus was filtered by exact match AND 8-gram overlap "
 "before a single token was used, and the removed counts (11 + 273) are stored as artifacts. "
 "A guard that is not measured is not a guard.",
 "The coverage preflight is the same discipline pointed the other way: a corpus that cannot "
 "even MENTION the target words cannot teach them, so v1 was failed on arithmetic before "
 "spending a GPU-hour on it."])
verdict([("VERDICT","<b>IN FLIGHT.</b> Two-gate verdict pending: non-inferiority on full "
  "dev-clean, then R-WER superiority. Probes flat-to-better (best 4.5 vs 5.063)."),
 ("APPROACH","Every design choice traces to a measured failure: text.frac and LR from the "
  "text100 rejection; the corpus rebuild from a failed coverage preflight; the frozen R-WER "
  "list from the gaming risk; the interpolation hedge from the averaging machinery."),
 ("EVIDENCE","Corpus v2 7.82M lines / 158M words, 88.0% coverage vs 93.2% ceiling; guard "
  "11 + 273 dropped, 5,301 transcripts protected; 923-type R-WER list frozen pre-decode.")])
pb()

# ═══════════════════════════════════════════════════ PART 5 — 2 vs 3 STAGE
banner("PART 5","2-stage versus 3-stage &mdash; what the grounding stage actually changes")
body("This is the most carefully measured comparison in the project, and the one that most "
 "changed how the team reads its own results. Two complete pipelines (block-4 era), both "
 "trained to completion, both decoded on the <b>full test-clean set</b> (2,620 clips, 53,029 "
 "words), same decoder, same adapter architecture, same decode settings. The only difference "
 "is whether the CTC grounding stage was run.")
mathbox("The headline",[
 "3-stage  (grounding -> SFT -> LoRA)   4.596 % WER",
 "2-stage  (SFT -> LoRA, no grounding)  4.861 % WER",
 "                            difference  0.265 points, in favour of grounding"],
 "Confirmed two independent ways: a speaker-blocked bootstrap interval of [0.094, 0.434], and "
 "a clip-level sign test at p = 0.0031. The gap is real and it is small.")

h2("5.1  The discovery: a 10-to-1 churn")
body("The headline number was known. What had never been done was to compare the two "
 "transcripts <i>word by word</i>. Doing so revealed that the two models do not differ by a "
 "small margin &mdash; they differ enormously, in both directions, and nearly cancel out.")
table(["Measurement","Count"],
 [["Word errors the 2-stage model made that the 3-stage model gets RIGHT","726"],
  ["Word errors the 3-stage model makes that the 2-stage model got RIGHT","594"],
  ["<b>Net improvement</b>","<b>132 words</b>"],
  ["<b>Churn per net word gained</b>","<b>10 : 1</b>"]],
 [None,34*mm])
diagram("What a 10:1 churn looks like",[
 "  1,320 words changed status ......  to move the score by 132 words",
 "",
 "  fixed by grounding    ############################  726",
 "  broken by grounding   ######################        594",
 "                        ------------------------------------",
 "  net                   ####                          132   (0.249 WER points)",
 "",
 "  clip level:  466 improved | 379 worsened | 1,775 unchanged",
])
box("senior","What this means for how any result should be read",[
 "The two models are almost equally often right and wrong; grounding tilts the coin slightly. "
 "That is a completely different mental picture from 'grounding fixes a class of failure'.",
 "The practical consequence changed our method: <b>a per-word anecdote proves nothing.</b> If "
 "you show that your intervention fixed the word 'hospitably', a sibling model with one stage "
 "removed may already get it right while failing on five other words. Only aggregate counts "
 "over a full set can carry a claim &mdash; including the anecdotes in our own earlier error "
 "analyses, which are now labelled as illustrations."])

h2("5.2  Where the gain lands &mdash; the opposite of the expectation")
body("If grounding worked by improving audio alignment, its benefit should concentrate on "
 "audio-hard words: rare words, names, long words split into several pieces. It does the "
 "reverse.")
table(["Error class","fixed","broken","net","still wrong in both"],
 [["Misassembled known word","184","147","<b>+37</b>","313"],
  ["Wrong word entirely","115","83","<b>+32</b>","213"],
  ["Piece dropping","89","58","<b>+31</b>","147"],
  ["Function-word confusion","64","50","<b>+14</b>","128"],
  ["Name / rare word misspelled","80","69","<b>+11</b>","320"],
  ["Deleted word","68","57","<b>+11</b>","160"],
  ["Piece duplication","42","37","<b>+5</b>","64"],
  ["Grammar ending flip","61","62","<b>&minus;1</b>","123"],
  ["Name / rare word, not close","23","31","<b>&minus;8</b>","138"]],
 [50*mm,20*mm,22*mm,20*mm,None])
mathbox("By word complexity &mdash; the decisive table",[
 "                        fixed    broken     net",
 "  multi-piece words       302       276     +26",
 "  single-piece words      424       318    +106",
 "",
 "  -> 80% of grounding's net benefit lands on EASY, common words."],
 "This is the result that forced the mechanism story to be rewritten. Grounding is not a fix "
 "for the multi-piece bottleneck; whatever it does, it does it broadly and mildly, and mostly "
 "on words the model already found easy.")

h2("5.3  The failures are a lottery, not a limit")
body("The error analysis of the shipped block-4 model contains a list of signature failures "
 "&mdash; the kind of examples that make you conclude 'this architecture cannot do X'. The "
 "2-stage model, same architecture and data, gets several of them right.")
diagram("Errors the 3-stage model introduces &mdash; the 2-stage model gets these right",[
 "  hospitably     ->  hospitablyably      (the flagship duplication example)",
 "  moonbeams      ->  beams",
 "  comprehended   ->  compreh",
 "  indistinct     ->  ind",
 "  paraphernalia  ->  paraphenalia",
 "  queried        ->  query",
 "  harassing      ->  harrowing",
])
diagram("Errors the 2-stage model made that grounding repaired",[
 "  congratulations ->  congrat            (piece dropping, fixed)",
 "  cynthia         ->  synthia",
 "  bragelonne      ->  bragelone",
 "  uncivil         ->  unsivil",
 "  interrupted     ->  instructed",
])
box("lesson","The same kinds of errors appear on both sides",[
 "Which specific words fail is closer to a per-model lottery than a property of the "
 "architecture. The <i>classes</i> of failure are stable and real; the <i>instances</i> are "
 "not.",
 "So an intervention that fixes a specific famous example has not necessarily fixed anything. "
 "This is why every verdict in Part 2 is an aggregate over 400 clips with an interval, and why "
 "no decision in this project has ever been made by reading transcripts."])

h2("5.4  Side-by-side profiles, and what survives")
table(["","2-stage","3-stage"],
 [["WER","4.861%","<b>4.596%</b>"],
  ["Substitutions","2,104","1,990"],
  ["Deletions","228","210"],
  ["Insertions","246","237"],
  ["Perfect clips (of 2,620)","1,306","<b>1,333</b>"],
  ["Fail rate, 1-piece words","2.36%","2.15%"],
  ["Fail rate, 2-piece words","24.93%","24.10%"],
  ["Fail rate, 3-piece words","43.12%","43.02%"]],
 [60*mm,None,None])
body("The two profiles are near-identical in shape: the same classes dominate in the same "
 "order, and the steep multi-piece gradient &mdash; 2.2% &rarr; 24% &rarr; 43% &mdash; is the "
 "same in both. Grounding shifts magnitudes slightly; it does not change what the model finds "
 "hard. That gradient is why the multi-token bottleneck, not grounding, is where the next "
 "campaign's headroom lives.")
table(["Verdict","What the analysis concluded"],
 [["<b>Survives</b>","Grounding gives a real, statistically supported ~0.27 WER improvement. "
   "Keeping the stage is the right call at its cost &mdash; and the PHASE-100 screens later "
   "confirmed it against an equal-compute control (17.03 vs 34.20)"],
  ["<b>Corrected</b>","The mechanism story. It is <i>not</i> 'grounding fixes audio-alignment "
   "failures'. It is a different, slightly better initialisation whose benefit is diffuse, "
   "concentrated on easy words, and paid for with 10:1 churn"],
  ["<b>Open</b>","With 594 words broken by grounding and 726 fixed, choosing between the two "
   "pipelines per clip has about 1,320 words of headroom &mdash; ten times the 132-word net "
   "gap. Nothing in this project has tested combining them"]],
 [30*mm,None])
box("notebook","The three things to carry out of Part 5",[
 "<b>1.</b> Always build the control that gives the baseline equal compute. Without cold21, "
 "'grounding helps' would have been indistinguishable from 'more training helps'.",
 "<b>2.</b> A small net number can hide enormous churn. Look underneath every improvement you "
 "believe in &mdash; the mechanism you assume may be the opposite of the one you have.",
 "<b>3.</b> Anecdotes illustrate, aggregates decide. The flagship failure example in our own "
 "documentation is a word that a sibling model transcribes perfectly."])
pb()

# ═══════════════════════════════════════════════════ PART 6 — CHEAT SHEET
banner("PART 6","Cheat sheet")
h2("The recipe, in one table")
table(["Stage","Setting","Value"],
 [["Data","corpus / dev split / dev-clean / test-clean","28,239 clips (LoRA set 27,857) / 682 "
   "/ 2,703 (40 spk) / 2,620 (always full, once)"],
  ["Features","rate / width / dtype","12.5 Hz / 1024 / fp16"],
  ["Model","adapter / decoder / LoRA","conv k3 s1 (~5M, fp32) / SDAR-1.7B b32 frozen / r16 "
   "a32, all 7 modules, drop 0"],
  ["Stage 1","epochs / CE weight / batch / result","6 / 0.0 / 16, wsd / final CTC 0.1001"],
  ["Stage 2","epochs / CE weight / schedule / seed","30 / 1.78 / WSD cooldown 0.15 / 7"],
  ["Stage 2","warmup / curriculum","2,000 steps absolute / [[4000, 8], [rest, 32]]"],
  ["Stage 2","batch / LR / clip / wd","16 / 2e-3 &amp; 2e-2 / 1.0 / 1e-2"],
  ["Stage 2","winner","C16 average of ep25-30 = <b>5.831</b> full dev-clean"],
  ["Stage 3","LoRA dials","r16 a32 all-7 drop0 / lr 1e-4 / wd 1e-2 / batch 8 / wsd warmup 300 "
   "cooldown 0.15 / force_full 0.3"],
  ["Stage 3","scale / winner","25 ep, 3,482 steps/ep, 87,050 total / avgA (exact 4-way avg of "
   "cand22-25) = <b>5.055</b> full dev-clean"],
  ["Decode","width / steps / threshold / EOS / budget","32 / 24 / 0.99 / 0.90 / 160 (final "
   "13-arm sweep pending)"],
  ["Objective","mask / block-norm / EOS pad / force-full","discrete / on / on / 0.3 (ff50 "
   "rejection defends it)"],
  ["In flight","text pass on avgA","lr 2.5e-5, warmup 150, 2 ep, text.frac 0.5, corpus v2 "
   "158M words; two-gate verdict pending"]],
 [22*mm,52*mm,None])

h2("The campaign staircase")
table(["Milestone","Number","Where measured"],
 [["First 100h attempt (July, confounded)","7.66","test-clean &mdash; FAILED vs 30h 7.29"],
  ["Objective fix on 30h","7.29 &rarr; 6.05","test-clean &mdash; the b32 mark to beat"],
  ["30h b32 SFT comparator","7.855","paired-400"],
  ["PHASE-100 SFT winner (C16 avg ep25-30)","<b>5.831</b>","full dev-clean"],
  ["PHASE-100 LoRA winner (avgA)","<b>5.055</b>","full dev-clean (&minus;0.78 from SFT)"],
  ["Text pass + final decode sweep","pending","two-gate + 13 arms, pre-registered"],
  ["Final test-clean","<b>pending</b>","2,620 clips, decoded exactly once"]],
 [56*mm,34*mm,None])

h2("Every arm, one line each")
table(["Arm","Number","Verdict"],
 [["cold_s0 / cold_s1 (baselines)","176.03 / 69.06","the band"],
  ["wsd","18.81","ADOPTED"],
  ["curr","37.90","ADOPTED (confirmed by nocurr 27.01)"],
  ["warm1000 / warm100","44.02 / 339.08","ADOPTED / rejected"],
  ["grounded vs cold21","17.03 vs 34.20","grounding KEPT"],
  ["g3 / g10","37.48 / 14.812","6 epochs confirmed both sides"],
  ["rm05 / rm15 &rarr; rev pair","286 / 426 &rarr; null [-0.18,+0.34]","dead by fair trial"],
  ["tap8 / tap13","264.14 / 236.19","rejected"],
  ["proj2 / convstack","240.88 / stalled 1.00","rejected"],
  ["bundle (G5, fresh seed)","14.81 vs 17.03","PASS &mdash; the recipe"],
  ["b98 / clip2 / eosw01","16.58 / 15.30 / 28.39","rejected / tie / rejected"],
  ["b8ctl &rarr; b16long &rarr; b32b","11.65 &rarr; 10.07 &rarr; 9.37","b16 matched-updates "
   "wins; b32 declined"],
  ["22-arm C10 round: 12 ties","warmfrac, wsd, b16+2xLR, r8, r32, drop05, lrhi, lrlo, wd0, "
   "ff15, attn-only, text50","incumbents stand"],
  ["22-arm C10 round: 5 rejections","ff50 +0.289 / text100 +2.65 / eosw05 +3.94 / cd10 +2.88 "
   "/ cd25 +13.6","force_full 0.3, EOS weighting, cooldown 0.15 DEFENDED"],
  ["textctl (sanity)","== base exactly","batched == sequential, proven live"],
  ["ep-21 extension (9 ep)","p400 5.9-6.2 vs main 5.4-5.9","loss misled; decodes overruled"],
  ["Selection ladder","cand24 5.440 / avgA 5.547 / full-dev tie [-0.075,+0.146]","avgA ships"]],
 [44*mm,50*mm,None])

h2("Key facts worth memorising")
table(["Fact","Number"],
 [["Marks to beat (full test-clean)","6.05 (b32 objective-fix) and 4.60 (block-4 3-stage)"],
  ["The campaign's stage gains","SFT 5.831 &rarr; LoRA 5.055 full dev-clean"],
  ["3-stage vs 2-stage (block-4 era)","4.596 vs 4.861 &mdash; net 132 words, 10:1 churn"],
  ["Grounding's benefit lands on","single-piece (easy) words &mdash; 80% of the net"],
  ["Multi-piece fail-rate gradient","2.2% (1 piece) &rarr; 24% (2) &rarr; 43% (3)"],
  ["Worst-100 clip errors on never-trained words","47% (30h vocab 20,066 &rarr; 100h 32,161 "
   "types)"],
  ["Rare-word target for the text pass","923 dev-clean types absent from 100h vocab (41 "
   "absent from the entire 800M-word corpus)"],
  ["Share of stage-2 signal on padding EOS","~47% &mdash; and down-weighting it lost twice"],
  ["Cross-machine decode disagreement","125/400 hypotheses, corpus delta 0.085pp &mdash; "
   "never cross-instrument CIs"],
  ["Clip=1.0 engagement in stage 3","82-86% of steps &mdash; verified harmless (AdamW "
   "scale-invariance)"],
  ["Adoption rule","complete CI separation, pre-registered, or the incumbent stays"]],
 [None,62*mm])

h2("The method, in seven rules")
bullets([
 "<b>One instrument.</b> Same 400 clips, same frozen decode, same machine, every comparison, "
 "all campaign.",
 "<b>One variable.</b> Every arm differs from its control in exactly one setting, same seed "
 "where possible.",
 "<b>Equal compute for the control.</b> Otherwise you are measuring 'more training helps'.",
 "<b>Pre-register the rule.</b> Decide what counts as a win before you can see the result "
 "&mdash; and honour it when it fires against you (the ep-21 extension).",
 "<b>Winners re-prove together, on a new seed.</b> Settings interact; a bundle of individual "
 "winners is a hypothesis, not a recipe.",
 "<b>Nothing is inherited silently.</b> A dial is swept, defended, or listed as untested with "
 "a test scheduled. The 22-arm round converted the last inherited stage.",
 "<b>Select by decoding, never by loss.</b> Loss lied three times: Spearman &minus;1.0, the "
 "112-WER babble, the extension tail."])
sp(4)
box("lesson","And the one that was learned the hard way, three times",[
 "Gauges monitor, instruments decide. A 48-clip probe tells you a run is alive; a falling loss "
 "tells you optimisation is working; neither tells you a model is good. Dev cross-entropy "
 "nearly buried a 1.2-point improvement; a 112-WER babble run passed every proxy; a "
 "textbook-perfect loss slope triggered an extension whose checkpoints all decoded worse. Keep "
 "the roles separate and the cheap metrics can be trusted for exactly what they are worth."])
sp(6)
body("<i>Regenerated 2026-08-12. All three training stages complete; screen, audit and "
 "selection numbers are final and traced to stored CI files and artifacts. The text-domain "
 "pass is in flight (probe numbers stamped as such), the 13-arm decode sweep is pre-registered "
 "but not run, and <b>test-clean is pending</b> &mdash; it will be decoded exactly once, with "
 "the final configuration, and nothing about it is estimated in this document.</i>")

build("Diffusion-ASR — PHASE-100: The 100-Hour Pipeline, Taught")
