#!/usr/bin/env python3
"""RESEARCH_MASTERCLASS.pdf — the research log and the master plan, taught.

Teaching contract for this document (differs from PIPELINE_MASTERCLASS):
  Nothing is discussed before its components have been taught as their own topic.
  Part 1 is pure foundations; no experiment appears there. Part 2 teaches each experiment
  with the reasoning that produced it. Part 3 teaches the plan as a structure, then its
  contents. Every number traces to RESEARCH_LOG.md, the master-plan memory, or a stored
  artifact; in-flight numbers are stamped as partial. Nothing is estimated silently.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, PageBreak, KeepTogether, CondPageBreak)

OUT = "/Users/prita/diffusion-asr/EXPERIMENTS_BRIEF.pdf"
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
    for it in items: story.append(Paragraph("• "+it,S["bullet"]))
    sp(4)
def pb(): story.append(PageBreak())
def banner(num,title):
    inner=Table([[Paragraph(num,S["num"]),Paragraph(title,ParagraphStyle("pt",parent=S["bodyw"],
                 fontName="Helvetica-Bold",fontSize=14,leading=17))]],colWidths=[24*mm,None])
    inner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),TEAL),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(0,0),8),("LEFTPADDING",(1,0),(1,0),4),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("BACKGROUND",(0,0),(0,0),TEAL_DK)]))
    story.append(CondPageBreak(100*mm))
    story.append(KeepTogether([Spacer(1,6),inner,Spacer(1,8)]))
BOXKIND={"concept":(BLUE_BG,BLUE_BAR,"CONCEPT"),"senior":(PURP_BG,PURP_BAR,"◆ SENIOR THINKING"),
         "lesson":(GREEN_BG,GREEN_BAR,"✓ THE LESSON"),"pitfall":(AMBER_BG,AMBER_BAR,"! CAUTION"),
         "notebook":(ROSE_BG,ROSE_BAR,"✎ NOTEBOOK"),"kill":(ROSE_BG,ROSE_BAR,"✗ KILLED BY DATA"),
         "live":(AMBER_BG,AMBER_BAR,"◷ IN FLIGHT"),"why":(BLUE_BG,BLUE_BAR,"? WHY THIS EXISTS"),
         "think":(PURP_BG,PURP_BAR,"◆ THE THINKING"),
         "verdict":(GREEN_BG,GREEN_BAR,"⚖ THE VERDICT"),
         "teach":(BLUE_BG,BLUE_BAR,"◈ TEACHING POINT")}
def box(kind,title,paras):
    bg,bar,label=BOXKIND[kind]
    flow=[Paragraph(label+(f" — {title}" if title else ""),S["boxh"])]
    for p in paras: flow.append(Paragraph(p,S["boxb"]))
    inner=Table([[flow]],colWidths=[None])
    inner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),bg),
        ("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("LINEBEFORE",(0,0),(0,-1),3,bar)]))
    story.append(KeepTogether([inner,Spacer(1,8)]))
def mathbox(title,lines,note=None):
    flow=[Paragraph("∑ THE NUMBERS"+(f" — {title}" if title else ""),S["boxh"])]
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
def table(headers,rows,widths):
    data=[[Paragraph(h,S["th"]) for h in headers]]
    for r in rows: data.append([Paragraph(c,S["tdb"] if i==0 else S["td"]) for i,c in enumerate(r)])
    t=Table(data,colWidths=widths,repeatRows=1)
    stl=[("BACKGROUND",(0,0),(-1,0),TBL_HEAD),("VALIGN",(0,0),(-1,-1),"TOP"),
         ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
         ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
         ("LINEBELOW",(0,0),(-1,-1),0.4,colors.HexColor("#e5e7eb"))]
    for i in range(1,len(data)):
        if i%2==0: stl.append(("BACKGROUND",(0,i),(-1,i),TBL_ALT))
    t.setStyle(TableStyle(stl)); story.append(KeepTogether([t,Spacer(1,8)]))
def page(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica",8); canvas.setFillColor(GREY)
    canvas.drawString(20*mm, 12*mm, "Diffusion-ASR — Everything After the Champion (Brief)")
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

# ══════════════════════════════════════════════════════════════════════ COVER
story.append(Paragraph("DIFFUSION-ASR",S["kicker"]))
story.append(Paragraph("Everything After the Champion",S["title"]))
story.append(Paragraph("The short version. Eight experiments, one big discovery, taught in the "
 "order they happened. For the full version with worked examples and complete reasoning, see "
 "EXPERIMENTS_MASTERCLASS.pdf.", S["sub"]))
sp(4)
table(["Starting point","The champion, already built"],
 [["Recipe","grounding (CTC) -> SFT (CTC+CE) -> LoRA, three stages, 30 hours"],
  ["Result","<b>4.60% WER</b>, full LibriSpeech test-clean (2,620 clips), block-2 decode"],
  ["Trained","22.7M parameters -- about 1% of the stack"],
  ["Unknown","whether any of that recipe was necessary, and how fast it could serve"]],
 [40*mm,None])
box("lesson","The whole story in one paragraph",[
 "We tried three times to make the recipe cheaper -- fewer stages, faster decoding. None beat "
 "the champion. But two of the failures taught us something real: the adapter must not just "
 "encode the words, it must encode them in a form the frozen decoder can READ. Only one stage "
 "teaches that. That stage alone, with no LoRA at all, transcribes at <b>8.13% WER</b>. The "
 "experiment running now tests whether the very first stage can be deleted -- and so far it's "
 "passing, ahead of schedule."])
pb()

# ══════════════════════════════════════════ PART 1 — STARTING POINT
banner("PART 1","The starting point")
diagram("The system",[
 "  audio -> [ENCODER frozen] -> [ADAPTER 5.25M, trained] -> [DECODER 1.7B frozen + LoRA 17.4M trained] -> text"])
body("The <b>encoder</b> hears; never trained. The <b>adapter</b> is the whole bridge between "
 "hearing and language -- five million parameters between a 600M-parameter ear and a "
 "1.7B-parameter mouth. The <b>decoder</b> is a diffusion language model: it fills a block of "
 "masked slots per pass instead of writing one token at a time -- that's the speed idea behind "
 "the whole project. <b>LoRA</b> cheaply adjusts the frozen decoder: two thin matrices instead "
 "of touching the real weights.")
box("teach","Why freeze the two big pieces?",[
 "Cost -- only 1% of the stack trains. A clean question -- if a language model that never "
 "heard audio can transcribe through a thin interface, that says something specific about the "
 "interface. Portability -- the trained result is two small files."])
table(["Measurement","Value","Set / decoder"],
 [["Headline","<b>4.60</b>","full test-clean, reference loop, block 2"],
  ["Training data","8,550 clips","~30h of LibriSpeech train-clean-100"]],
 [34*mm,22*mm,None])
box("concept","WER can exceed 100%",[
 "It counts edits divided by reference words, with no upper bound. A model inventing extra "
 "words scores above 100%. Numbers like 112, 156, 467 appear later -- they are not 'very bad "
 "accuracy', they are the SIGNATURE of a model writing fluent text unrelated to the audio."])
mathbox("The error analysis that set the agenda (53,029 reference words)",[
 "substitutions 3.75%  deletions 0.40%  insertions 0.45%  -> 4/5 errors are a WRONG word",
 "multi-piece words: 7.5% of words but 52% of errors = 13x the failure rate",
 "40% of substitutions are one small character edit from correct (jailer->jailor)"],
 "Multi-piece words are the dominant failure. That's why the queue later contains a wider "
 "adapter receptive field, not a bigger decoder.")
box("think","The four questions, and why in this order",[
 "Is the recipe necessary? How much is free at decode time? Can it serve faster? Is 4.60 even "
 "trustworthy? Method: buy the cheapest evidence first, and prefer questions whose answer "
 "changes what you do next -- 'how much is free' costs nothing and bounds everything else, so "
 "it went first."])
pb()

# ══════════════════════════════ PART 2 — DECODE SWEEP
banner("PART 2","Experiment 1 — the decode sweep: how much is free?")
body("Decoding has four dials, none of which touch a trained weight: block width (1-64), "
 "steps per block, confidence threshold, and commit order (which slot in a block locks first).")
box("concept","Commit order -- the dial nobody thinks about",[
 "Confidence-ordered commits whichever slot the model is surest about first. Sequential "
 "commits strictly left to right. Sounds minor. Worth 0.22 WER, and later in this document it "
 "REVERSES SIGN depending on block width."])
box("think","Why sweep everything, screen first, touch test once",[
 "The default was inherited, never measured -- so sweep the full range instead of tuning "
 "locally. A 300-clip screen is 9x cheaper but may only ELIMINATE, never DECIDE, because "
 "subset rankings are noisier than they look. Test-clean gets exactly one decode, at the end."])
table(["Arm","300-screen","FULL dev","RT","Broken"],
 [["b4 s4 t0.95 sequential","4.57","<b>4.62</b>","<b>7.0x</b>","0"],
  ["b1","4.43","4.75","4.2x","0"],
  ["b8 s8 t0.99","-","10.6","-","<b>114</b>"]],
 [40*mm,26*mm,22*mm,18*mm,None])
box("verdict","Shipped: block 4, 4 steps, t0.95, sequential",[
 "4.78% WER on full test-clean at 7.0x real time, zero pathological outputs. 0.22 WER free -- "
 "no training, no risk. Cost ~$17."])
mathbox("The width cliff",[
 "block 4  -> 4.62 WER   0 broken   (trained width)",
 "block 8  -> 10.6 WER   114 broken, 112 of them EMPTY",
 "block 32 -> ~80 WER"],
 "Training only ever fills 4 slots at once. A canvas of 5+ blanks is a shape NEVER SEEN in "
 "training -- not slightly out of distribution, completely outside it. RULE: decode width is "
 "bounded by training width. Part 6 (L3) spends $15 acting on this directly.")
box("teach","Subset screens ranked the arms wrongly -- third time this happened",[
 "Block 1 led the screen at 4.43, came third on the full set at 4.75, while block-4-sequential "
 "won at 4.62 while running 67% faster. Rule adopted: full sets only, for any real decision."])
pb()

# ══════════════════════════════ PART 3 — END-TO-END FAILURE
banner("PART 3","Experiment 2 — is the three-stage recipe necessary?")
table(["Stage","Trains","Loss"],
 [["1 Grounding","adapter only","CTC only, decoder not involved"],
  ["2 SFT","adapter only","CTC + diffusion CE, THROUGH the frozen decoder"],
  ["3 LoRA","LoRA only","diffusion CE, adapter frozen"]],
 [26*mm,26*mm,None])
box("concept","CTC in one paragraph",[
 "Aligns audio frames to a short transcript without labelled alignment, using a BLANK symbol "
 "for 'nothing here', summed over every valid alignment. Key limitation: CTC compares the "
 "adapter's output DIRECTLY against the vocabulary through a linear readout. The decoder is "
 "never in the loop. It never checks whether the DECODER can understand the adapter's output "
 "-- only whether the words are recoverable at all. That gap is the whole discovery in Part 5."])
diagram("Experiment 2 flow",[
 "  audio    text",
 "   |        |",
 "  [ENCODER frozen]   [ADAPTER trained FROM SCRATCH]",
 "   |____________________|",
 "            |",
 "  [DECODER frozen] + [LoRA trained FROM SCRATCH]",
 "            |",
 "  diffusion CE ONLY -- no CTC, no separate stages, both trained jointly"])
box("think","Why spend $32 on this",[
 "If one stage suffices, the pipeline collapses from three to one -- the single biggest "
 "available simplification. Two reasons pointed toward failure (a published system reported "
 "audio being ignored cold; our gain analysis explained why) -- but 'two reasons to expect "
 "failure' is not a measurement, and our setup had two defences the published one lacked."])
bullets([
 "<b>Defence 1 -- gain init.</b> Random projections emit vectors 10-50x the scale of real "
 "token embeddings; attention ignores them as noise. Init the gain to match the real scale.",
 "<b>Defence 2 -- force_full=0.3.</b> 30% of samples hide the WHOLE block, so text alone "
 "cannot solve it and the only remaining signal is audio.",
])
box("concept","The text prior",[
 "A language model's learned expectations about what word comes next. It doesn't switch off "
 "just because the audio is unreadable -- it still emits fluent, confident, wrong text. "
 "Gradient descent always takes the easiest path, and reading neighbouring words is easier "
 "than learning a whole new kind of input. That's what force_full and CTC prevent."])
box("concept","The audio-ablation tripwire (built for this run)",[
 "Decode dev clips twice per checkpoint -- once real, once with features ZEROED -- and measure "
 "how different the transcripts are. If zeroing changes nothing, kill the run. Looked "
 "sensible. Read the lesson below for what it actually could not see."])
mathbox("What decoding actually found",[
 "candidate epoch 20, 2,703 clips: corpus WER = 112.0%",
 "REF: 'he was in a fevered state of mind...'",
 "HYP: 'and the rest of the party followed them...'"],
 "Above 100% = fluent invented text unrelated to the audio, exactly the signature to watch for.")
box("kill","The verdict",[
 "The end-to-end run NEVER LEARNED TO TRANSCRIBE. 40 epochs, ~$32, no usable model. THE STAGED "
 "CURRICULUM IS NECESSARY at this budget. (Confound on record: gradient clipping was active on "
 "100% of steps, so this licenses 'as configured failed', not 'can never work'.)"])
box("teach","The instrument lesson -- worth more than the verdict",[
 "The ablation tripwire measures whether audio CHANGES the output, not whether it DETERMINES "
 "a correct one. Two different babbles differ by 60-80% naturally. The celebrated arc "
 "0.18->0.71 was never grounding improving -- it was the model shifting from 'same babble "
 "regardless of audio' to 'audio perturbs which babble comes out'. Meanwhile dev cross-entropy "
 "sat flat at ppl~250 the whole run, announcing the failure the entire time, unread. GENERAL "
 "RULE: if no in-training metric measures the shipped quantity, the run is unsupervised no "
 "matter how many numbers are logged."])
pb()

# ══════════════════════════════ PART 4 — THE GATE
banner("PART 4","The instrument built from that failure — the decode-WER gate")
body("At set epochs, decode 24 held-out clips and score real corpus WER against the truth. "
 "Kill the run if it stays above 95 from epoch 5 onward. Kill happens AFTER checkpoints save.")
table(["Decision","Value","Why"],
 [["Bar","95","Babble reads 100+; a poor-but-real transcriber reads far below. The gap is "
   "unambiguous, unlike a bar near champion quality"],
  ["Kill epoch","5","Epochs 1-3 are rough for every recipe; a fair start deserves a fair shot"]],
 [22*mm,16*mm,None])
body("Covered by 22 automated checks that run before every commit -- the gate cannot be "
 "silently removed.")
pb()

# ══════════════════════════════ PART 5 — HYBRID
banner("PART 5","Experiment 3 — keep grounding, drop SFT")
box("think","Splitting the remaining hypotheses",[
 "Exp 2 showed cold start fails, but not WHICH stage was necessary. (a) Grounding is the "
 "missing piece -- init from stage 1, train jointly, should work. (b) SFT specifically is "
 "necessary -- (a) fails too. This experiment is the cheapest way to split them."])
diagram("Experiment 3 flow",[
 "  [ADAPTER init from STAGE 1's output (already CTC-grounded)]",
 "            |",
 "  [DECODER frozen] + [LoRA trained FROM SCRATCH]",
 "            |",
 "  diffusion CE only -- stage 2 (SFT) SKIPPED, adapter+LoRA trained jointly"])
body("Config is the failed run's file with exactly two values changed -- an automated test "
 "diffs the files and fails the build if a third value differs.")
box("pitfall","A near-miss in review",[
 "A similarly-named checkpoint on disk was actually trained at a different stride (6.25 Hz vs "
 "12.5 Hz) -- it would have loaded silently with no error. Verify artifacts by reading their "
 "metadata, never by trusting filenames."])
table(["Epoch","Decode-WER","Ablation diff"],
 [["1","467.5","1.849"],["3","173.7","0.718"],["5","<b>265.8 -> KILL</b>","1.699"]],
 [20*mm,26*mm,26*mm])
box("verdict","The gate's first live firing",[
 "Killed at epoch 5, ~$4 -- the same failure shape that cost $32 three days earlier. A "
 "CTC-grounded init does NOT survive joint CE training. Hypothesis (a) dead; (b) live."])
pb()

# ══════════════════════════════ PART 6 — THE DISCOVERY
banner("PART 6","The discovery — grounding and legibility are different properties")
box("think","Isolating a property, not a performance",[
 "Both failures produced fluent unrelated text with an adapter that COULD encode the words by "
 "CTC's measure. So the missing thing isn't information -- it's the FORM that information "
 "takes. Test: strip everything else, feed different-stage adapters into the same frozen "
 "decoder with NO LoRA, and just read the output."])
diagram("The three-way test",[
 "  Arm A: hybrid adapter (ep5)  -> [DECODER frozen] -> babble loops",
 "  Arm B: Stage-1 CTC-only      -> [DECODER frozen] -> 'The The The...'",
 "  Arm C: Stage-2 SFT           -> [DECODER frozen] -> near-perfect text"])
diagram("Arm C, verbatim -- SFT adapter, ZERO LoRA",[
 "REF: he would have to pay her the money which she would now regularly demand",
 "HYP: he would have to pay her the money she would regularly demand",
 "REF: he also thought of his managerial position",
 "HYP: he also thought of his managerial position     <-- exact match"])
box("lesson","Grounding is not legibility",[
 "GROUNDING = the output is determined by audio (Stage 1 has this, CTC dev-WER 14%). "
 "LEGIBILITY = the decoder can READ the output -- it lands where token embeddings land. Stage "
 "1 is grounded but illegible; the decoder falls back on its text prior. That's why both "
 "failures produced fluent unrelated English, not noise. Legibility is the scarce resource, "
 "and joint training CANNOT bootstrap it -- the prior always wins the race first."])
box("teach","Why only ONE stage creates legibility -- follow the gradient",[
 "Stage 1: adapter -> linear readout -> loss. Decoder not in the path, no gradient about "
 "readability. Stage 2: adapter -> ALL 28 frozen layers -> loss. Gradient passes THROUGH the "
 "decoder, carrying information about what it can read, even though weights never move. A "
 "frozen model still teaches, because differentiating through it reveals what it can read."])
mathbox("Quantifying each stage's worth (full dev-clean)",[
 "SFT adapter alone, LoRA ZEROED  ->  8.13% WER  (21 empty hypotheses)",
 "champion, engine, full dev-clean -> 4.62%   |   this project's gen-1 champion -> 9.00%"],
 "A 5.25M-parameter interface, through a completely unmodified 1.7B text model, beats the "
 "project's entire first-generation system. LoRA adds ~3.5 points on top, plus termination. "
 "The adapter does the recognition; LoRA is polish.")
pb()

# ══════════════════════════════ PART 7 — SPEED TRACK
banner("PART 7","The speed track — training wide in order to decode wide")
mathbox("Why block width is the lever",[
 "40-token transcript, autoregressive: 40 forward passes",
 "block diffusion width 4:  ~20 passes  |  width 32: ~16 passes",
 "the forward pass is the unit of cost -- same price whether it decides 1 token or 32"])
box("think","A ladder, not a leap",[
 "The obvious move -- retrain on a wide base and see -- costs $15 and could fail for a reason "
 "discoverable for $0. So: two cheap gated rungs first, each with a pass condition written "
 "down in advance."])
table(["Rung","Cost","Question","Result"],
 [["L1","$0","Do the two bases share an input space?","cosine 0.9998 -- PASS"],
  ["L2","~$1","Is our adapter legible with NO LoRA?","near-transcripts -- PASS"],
  ["L3","~$15","Does a LoRA retrained at width 32 hold quality?","see below"]],
 [12*mm,14*mm,58*mm,None])
diagram("L3 flow -- full recipe reused, only LoRA retrained",[
 "  [ADAPTER reused from champion Stage 2, FROZEN]",
 "            |",
 "  [DECODER: block-32 base, frozen] + [LoRA trained FRESH at width 32]",
 "            |",
 "  CTC and SFT both reused as-is. Only Stage 3 is new training."])
table(["Candidate (epoch)","Full dev WER","Empty"],
 [["8","<b>6.95</b>","0"],["25 (best dev-CE)","7.82","0"]],
 [50*mm,26*mm])
box("lesson","Width cliff gone by construction",[
 "ZERO empty outputs at width 32, where block-4 produced 112. Training width = decode width "
 "removes the cliff. NOTE: dev-CE's favourite (epoch 25) is the WORST decoder here -- fourth "
 "independent dataset where that metric ranks backwards."])
box("think","When your challenger loses, check if the fight was fair",[
 "Every screen arm used confidence-ordered commits, while the shipped 4.78 is itself the "
 "product of a 50-arm sweep where SEQUENTIAL scored 0.22 better. So we pre-registered a small "
 "dial sweep + a same-GPU control before calling the verdict."])
table(["Arm (full dev, engine)","WER","RT"],
 [["b32 s16 dynamic","<b>6.97</b>","21.4x"],
  ["b32 s8 sequential","10.86","12.9x"],
  ["b4 champion, same GPU (control)","<b>4.69</b>","<b>4.0x</b>"]],
 [50*mm,20*mm,18*mm])
box("lesson","Commit order reverses sign with block width",[
 "Sequential wins at block 4 by 0.22, LOSES at block 32 by ~2.5 points AND runs slower. "
 "MECHANISM: at width 4 sequential approximates one-token-at-a-time (near-AR), which is why "
 "it wins. At width 32 it forces 4 tokens per pass in fixed order regardless of certainty, "
 "while confidence-ordering commits what the model knows and defers what it doesn't. RULE: "
 "best commit order depends on block width, not a global model property."])
body("Error diagnosis on identical clips (b4 4.67 vs b32 6.92 WER): NOT a broken model -- zero "
 "empty outputs, correct lengths. The damage is CONCENTRATED (worst 5% of clips carry 41% of "
 "extra errors, 989 of 1,787 clips identical) and LENGTH-INDEPENDENT (gap flat across "
 "quartiles, refuting the long-sequence hypothesis). It shows up as word-boundary splits "
 "(grandam -> grand dame) and local duplications (his his) -- a WITHIN-BLOCK COORDINATION "
 "failure, not a fundamental limit.")
box("verdict","L3 -- closed on the gate",[
 "Gate: dominate, or >=2x speed at <=+0.5 WER. SPEED PASSES: 5.35x, measured directly on the "
 "same GPU. QUALITY FAILS: +2.28 WER, 4.5x the allowance -- independent of speed. L3 DOES NOT "
 "SHIP; block-4 stays served. What it bought: the width-cliff mechanism, the commit-order-vs-"
 "width rule, and a SPECIFIC follow-up hypothesis -- re-run SFT through the block-32 base, "
 "since the failure looks like coordination, not a hard limit. Cost ~$17."])
pb()

# ══════════════════════════════ PART 8 — GROUNDING REDUNDANCY (RUNNING)
banner("PART 8","Experiment 5 — is the grounding stage redundant?  (running)")
box("think","The mirror image of Experiment 3",[
 "Stage 2 already contains BOTH a CTC term and a decoder-path term. Does the separate stage 1 "
 "before it add anything at all? Unlike Exp 2/3, this does NOT remove the legibility-creating "
 "stage -- it only removes the redundant one before it. The prior failure mode doesn't apply."])
diagram("Experiment 5 flow (running)",[
 "  [ADAPTER trained FROM SCRATCH -- NO stage 1 first]",
 "            |",
 "  [DECODER frozen], CTC + diffusion CE BOTH terms, through the decoder",
 "            |",
 "  compare this CTC-dev-WER curve against the WARM curve (which DID have stage 1)"])
table(["Epoch","Warm CTC-WER","Cold CTC-WER","Cold decode-WER"],
 [["1","0.156","0.979","99.5"],
  ["3","0.150","0.170","37.2"],
  ["4","0.151","0.1625","18.3"],
  ["7","-","<b>0.1377</b>","19.6"],
  ["21 (warm best)","<b>0.139</b>","already beaten at ep 7",""]],
 [22*mm,24*mm,26*mm,None])
box("lesson","Already ahead of schedule",[
 "By epoch 7, the cold run's CTC dev-WER has PASSED the warm run's best-ever value -- with 33 "
 "epochs still to go. By epoch 4 it was already transcribing at 18.3 WER with no LoRA -- "
 "legibility forming in real time, exactly as Part 6's mechanism predicts. Not yet a verdict: "
 "these are proxy metrics, and the real test is decoding the finished adapter."])
box("live","Status",[
 "Epoch 7 of 40 on the A100, ~15.3 min/epoch, ~8.5h remaining, ~$16 budgeted. Decides whether "
 "the pipeline needs three stages or two."])
pb()

# ══════════════════════════════ PART 9 — PROBES, INFRASTRUCTURE, OPS
banner("PART 9","Probes, instruments, and operational lessons")
h2("9.1  Supporting probes")
bullets([
 "<b>AR head alive:</b> perplexity 128.6 vs a healthy comparable model's 151.5 (same texts). "
 "Verdict: alive -- unlocks a denser auxiliary loss. Nearly misread against a generic 'below "
 "100' threshold; the fix is always to measure your own control, not import a threshold.",
 "<b>Contamination check:</b> WER rises with reference familiarity (3.18% to 6.98% across "
 "quartiles), but the MINIMUM reference perplexity observed is 14.7 -- true memorised text "
 "sits at 1-3. No verbatim-memorisation signature. Every LibriSpeech number now carries a "
 "one-line caveat rather than a claim of cleanliness.",
 "<b>Speaker-blocked bootstrap:</b> resampling clips independently ignores that ~40 speakers "
 "share correlated errors. Measured correction: +6% on a near-tie, +83% on a large gap. Past "
 "close calls stand; headline improvement error bars should be read as roughly double.",
])
h2("9.2  Infrastructure built along the way")
bullets([
 "<b>The decode-WER gate</b> (Part 4) -- paid for itself on its first firing, $32 to $4.",
 "<b>Porting Stage 2 off the cloud platform</b> onto the project's own A100 -- 29 independent "
 "equality checks, one of which uses a mock decoder that mixes positions through the "
 "attention mask, so a broken port that trains nothing cannot pass silently. Verified against "
 "the original: same regime on every quantity, 2.3x faster per epoch.",
 "<b>Batched training</b> -- only the CE term batches (CTC is nearly free and stays per-clip); "
 "~3x cheaper epochs, tested for equality on ragged batches. Not yet the default.",
 "<b>A caught planning error:</b> a queued 'dense AR loss, 15x supervision free' item was "
 "INVALID -- our attention is block-causal, so a position has already seen the token it would "
 "predict inside its own block (label leakage). Corrected design: block-boundary AR (last "
 "position of a block predicts the first token of the next) is genuinely free and leak-proof, "
 "at ~4x density, not 15x. Caught in design for $0.",
])
h2("9.3  Three operational mistakes")
bullets([
 "<b>A missing launch flag</b> killed four decode jobs mid-run when the local client exited "
 "-- fixed with a launcher that injects the flag automatically, always.",
 "<b>An idle GPU billed for hours</b> because stopping spend was wrongly treated like starting "
 "spend -- fixed: pause idle instances immediately, only deletion needs approval.",
 "<b>A pause wiped 11GB of working data</b> -- only the mounted home volume survives a pause "
 "on this platform. Nothing irreplaceable was lost only because the 2MB scientific record had "
 "already been archived to version control beforehand. Lesson: archive before any teardown, "
 "and treat a working environment as unproven until something has actually run in it.",
])
pb()

# ══════════════════════════════ PART 10 — THE PLAN FORWARD
banner("PART 10","The plan from here")
table(["Phase","Status"],
 [["1A. Is the recipe necessary?","CLOSED -- yes. End-to-end failed ($32); hybrid failed ($4)"],
  ["1B. Free at decode time?","CLOSED -- 4.78 at 7.0x shipped"],
  ["2. Stages merge/removable?","ACTIVE -- grounding-redundancy test, passing, ahead of schedule"],
  ["3S. Faster serving?","CLOSED -- L3 misses on quality; 5.35x speed at +2.28 WER recorded"],
  ["4. Ship the winner","PENDING -- fires when Phase 2 settles"],
  ["5. Hygiene / rotate creds","OWED -- deliberately blocked while jobs run"]],
 [46*mm,None])
table(["#","Item","Cost","Gate"],
 [["1","Grounding-redundancy verdict (running)","~$16","Cold CTC-WER holds the warm curve "
   "through epoch 40"],
  ["2","Stages 2+3 merge","~$25","Decode-WER gate caps real exposure at ~$4"],
  ["3","Batched-trainer GPU validation","~$1","Must reproduce sequential losses exactly"],
  ["4","Block-boundary AR loss","~$5","~4x supervision; must beat more epochs at same budget"],
  ["5","100h adapter pretraining","~$25","After batched trainer; adapter is the data-hungry part"],
  ["6","Next champion-defining run","~$25-35","Winning recipe + batched trainer + curriculum"]],
 [8*mm,50*mm,16*mm,None])
box("think","What was deliberately refused",[
 "A larger decoder (exposure-limited at 30h, not capacity-limited). Swapping the encoder (not "
 "the measured failure point). Cross-attention rebuild (breaks the parameter budget; 7x RT "
 "says caching already solves the cost). The clip-relaxation retry (Part 6 removed its "
 "rationale entirely). Each refusal came from a review that took the idea seriously first."])
pb()

# ══════════════════════════════ PART 11 — LESSONS
banner("PART 11","The lessons, stated so they transfer")
bullets([
 "<b>Measure the shipped quantity during training</b>, or you are flying blind. Proxies can "
 "all improve while output is unusable -- Part 3, verbatim.",
 "<b>A difference metric cannot certify a property.</b> 'Changes the output' is not 'gets it "
 "right'. Any change-based instrument has this hole, invisible while things happen to work.",
 "<b>Separate what a metric RANKS from what it MEANS.</b> Distrust the specific use, not the "
 "whole metric by default.",
 "<b>Gates pay for themselves on their first firing.</b> $32 -> $4, same failure, one gate.",
 "<b>Buy the cheapest evidence first.</b> Two cheap gated rungs made a $15 bet justified "
 "rather than speculative.",
 "<b>Check a borrowed claim against your own system before it enters the plan.</b> The 15x-AR "
 "claim was never checked against our own attention mask, and it was wrong.",
 "<b>Negative results are the deliverable when the question was real.</b> Three failed "
 "experiments produced the shipped config, the width-cliff rule, and the grounding/legibility "
 "mechanism that predicts everything that comes after it.",
 "<b>Make discipline structural, not remembered.</b> Every rule that depended on memory has "
 "been broken once. The rules that hold are wired into code.",
])
box("notebook","",[
 "One habit worth taking from all of this: write down what would REFUTE you, before you run. "
 "Every clean answer in this document had its pre-registration in version control before "
 "launch."])
pb()

# ══════════════════════════════ APPENDIX
banner("APPENDIX","Ledger")
table(["Experiment","Cost","Outcome"],
 [["Decode sweep","~$17","Shipped: 4.78 at 7.0x"],
  ["End-to-end (no CTC)","~$32","Failed. Curriculum necessary + the instrument lesson"],
  ["Hybrid (grounded init)","~$4","Failed at the gate, epoch 5. SFT not removable"],
  ["Grounding-vs-legibility test","~$0","Mechanism found"],
  ["SFT adapter alone, no LoRA","~$0","8.13 -- quantifies each stage"],
  ["AR head probe","~$1","Alive -- 128.6 vs 151.5"],
  ["Contamination proxy","$0","No verbatim memorisation"],
  ["Speed ladder L1/L2","$0/~$1","Pass"],
  ["L3 retrain + sweep + diagnosis","~$17","Misses gate (6.97 vs 4.78); 5.35x speed recorded"],
  ["Grounding-redundancy test","~$16","Running -- ahead of the warm curve at epoch 7"]],
 [58*mm,20*mm,None])
sp(4)
body("<i>Generated 2026-08-05, condensed from EXPERIMENTS_MASTERCLASS.pdf. Part 8 was still "
 "running at generation time, at epoch 7 of 40.</i>")

build("Diffusion-ASR — Everything After the Champion (Brief)")
