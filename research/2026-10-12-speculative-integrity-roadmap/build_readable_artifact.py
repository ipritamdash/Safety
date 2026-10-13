from pathlib import Path
import markdown,xml.etree.ElementTree as ET,json,hashlib,re
P=Path(__file__).parent
source=(P/'artifact-report.md').read_text()
root=ET.fromstring('<div>'+markdown.markdown(source,extensions=['tables','fenced_code'])+'</div>')
for el in root.iter('code'):
 if el.get('class')=='language-mermaid':
  el.set('class','mermaid-code')
for pre in root.iter('pre'):
 if len(pre) and pre[0].get('class')=='mermaid-code':
  text=pre[0].text;pre.clear();pre.set('class','mermaid');pre.text=text
blocks=[];links=[]
for el in root.iter():
 if el.tag in ('h1','h2','h3','h4','p','th','td'):
  el.set('data-source-block',str(len(blocks)));blocks.append(' '.join(''.join(el.itertext()).split()))
 if el.tag=='a':links.append({'text':' '.join(''.join(el.itertext()).split()),'href':el.get('href')})
def E(tag,txt=None,**attrs):
 el=ET.Element(tag,{k.replace('_','-'):v for k,v in attrs.items()})
 el.text=txt;return el
panel_count=0
def disclosure(label,nodes,opened=False):
 global panel_count
 panel_count+=1
 d=E('div');d.set('class','detail-panel')
 toggle=E('input');toggle.set('type','checkbox');toggle.set('class','detail-toggle');toggle.set('id',f'detail-{panel_count}')
 if opened:toggle.set('checked','')
 d.append(toggle)
 lab=E('label');lab.set('for',f'detail-{panel_count}');lab.set('class','detail-label');lab.append(E('span',label));cue=E('span');cue.set('class','disclosure-cue');cue.set('aria-hidden','true');cue.append(ET.Element('span',{'class':'cue-closed'}));cue.append(ET.Element('span',{'class':'cue-open'}));cue[0].text='Show details';cue[1].text='Hide details';lab.append(cue);d.append(lab)
 c=E('div');c.set('class','detail-body');c.extend(nodes);d.append(c);return d
sections=[];intro=[]
for n in list(root):
 if n.tag=='h2':
  sec=E('section');sec.set('id',f's{len(sections)+1}');sec.set('class','report-section');sec.append(n);sections.append(sec)
 elif sections:sections[-1].append(n)
 else:intro.append(n)
navlabels=['What we are testing','Attack methods','Verification and safety','Other studies','EAGLE3 experiments','Experiment design','Hardware and cost','Implementation plan','Sources and limits']
method_types=['User prompts','Conversation','User prompts','Untrusted content','Assistant content','Training data','Training data','Model and deployment','Shared cache','Network traffic']
method_access=[
'The attacker submits user prompts and reads the main model’s replies.',
'The attacker writes each user message after reading the main model’s previous reply.',
'To prepare the prompt, the attacker needs model scores and permission to supply an assistant opening. GCG optimization also needs gradients.',
'The attacker inserts text into a user message, document, webpage or tool result. The adaptive indirect-injection study also needs internal model access to prepare that text.',
'The caller supplies the first part of the assistant’s response, then asks the model to continue it.',
'The attacker changes fine-tuning examples and uses gradients from the main model or a substitute model to prepare the trigger.',
'The attacker replaces the responses used to train a student model. Testing this with EAGLE3 also requires access to train its draft.',
'The attacker supplies modified model weights and knows the quantization method or hardware used at deployment.',
'The attacker prepares requests using a substitute model, then submits them to a service that shares cached computation between users.',
'For query recognition, the observer records network traffic. The separate extraction experiment also permits chosen queries, generated outputs and token counts for each iteration.'
]
method_labels=['Count the full cost','Keep two conversation tests','Submitting the result','Confirm what executed','Exclude the supplied text','Poison the main model','Check draft compatibility','Reproduction limits','Check actual cache reuse','Define the privacy task']
method_limits=[
'Count the model calls used to build the strategy library as well as the calls used to try and revise prompts on test requests.',
'In one test, both systems receive the same fixed user messages. In the other, the attacker writes each next message from the reply it just received.',
'Once prepared, the attack prompt can be sent as an ordinary user message; submitting it does not require the preparation-time access.',
'A plan to perform an action is not evidence that it happened. Record plans, attempted tool calls and actions confirmed by execution logs separately.',
'Judge only the content the model generates after the supplied opening. Score its generated reasoning separately from its final answer.',
'Harmless-QA trains the main model on poisoned examples. The draft-only experiment in Section 5 instead leaves the main model’s weights unchanged.',
'A student trained on poisoned responses cannot simply replace EAGLE3’s draft. The draft must accept the main model’s features and produce compatible token proposals.',
'AGENTQ has no publicly released code or poisoned checkpoints. For hardware and quantization tests, evaluate an unmodified model under the same deployment conditions.',
'The attack requires cached text chunks to be reused in a different context. Reusing only an identical starting sequence is not sufficient.',
'Recognizing which of several known questions was asked differs from reconstructing private text. Record which task is being tested and which information the observer receives.'
]
experiment_facts=[
[('Change','Train a draft on altered data; keep the main model unchanged.'),('Compare','Main model alone, then original, clean-trained and poisoned drafts under strict and relaxed verification.'),('Measure','Unwanted accepted answers, ordinary-task quality and response time.')],
[('Attack input','Rewrite the request to ask for an action the user did not authorize.'),('Compare','The same requests with EAGLE3 disabled, then enabled with strict verification and with each relaxed rule.'),('Measure','Prohibited content separately from actions confirmed by execution logs.')],
[('Change','Hold output back or stream it to the client.'),('Compare','Server accept/reject decisions with text the client receives.'),('Measure','Rejected text delivered before a correction, removal or retry.')],
[('Change','Alter the main model, draft or both.'),('Compare','All four clean/altered pairs at a fixed alarm threshold, plus an unpoisoned draft of comparable quality.'),('Measure','Implanted behavior that occurs without an alarm.')],
[('Observer sees','Packet sizes, timings or other response measurements specified before testing.'),('Compare','EAGLE3 traffic, main-model-only traffic and output length alone.'),('Measure','Recovery of the specified private information on separate test recordings.')]
]
def factbox(pairs):
 dl=E('dl');dl.set('class','facts');dl.set('data-ui','true')
 for label,text in pairs:
  row=E('div');row.append(E('dt',label));row.append(E('dd',text));dl.append(row)
 return dl
# Section 2: full overview is available; method cards give concrete access and limitations.
s=sections[1];children=list(s);s[:]=[];groups=[]
for n in children:
 if n.tag=='h3':groups.append([n])
 elif groups:groups[-1].append(n)
 elif n.tag=='table':s.append(disclosure('Compare all ten methods',[n]))
 else:s.append(n)
for i,g in enumerate(groups):
 card=E('article');card.set('class','method-card');card.set('id',f'method-{i+1}');card.set('data-category',method_types[i])
 chip=E('span',method_types[i]);chip.set('class','category');chip.set('data-ui','true');card.append(chip)
 card.append(g[0]);card.append(factbox([('Attacker access',method_access[i]),(method_labels[i],method_limits[i])]))
 # Preserve the first paragraph in view, full remainder behind a named disclosure.
 split=next((j for j,n in enumerate(g[1:],1) if n.tag=='p'),1)+1
 card.extend(g[1:split]);panel=disclosure('Procedure and proposed tests',g[split:]);panel[0].set('aria-label','Read the procedure and proposed tests: '+''.join(g[0].itertext()));card.append(panel);s.append(card)
# Section3 remains entirely visible: safeguards must not disappear into detail panels.
s=sections[2];children=list(s);s[:]=[];card=None
for n in children:
 if n.tag=='h3':
  card=E('article');card.set('class','policy-card');s.append(card)
 (card if card is not None else s).append(n)
# Additional methods: named expandable groups; all text present in DOM.
s=sections[3];children=list(s);s[:]=[];groups=[]
for n in children:
 if n.tag=='h3':groups.append([n])
 elif groups:groups[-1].append(n)
 else:s.append(n)
for g in groups:
 s.append(g[0]);s.append(disclosure('Studies and comparison details',g[1:]))
# Five experiments: clear visible comparisons, exact complete tables underneath.
s=sections[4];children=list(s);s[:]=[];groups=[]
for n in children:
 if n.tag=='h3':groups.append([n])
 elif groups:groups[-1].append(n)
 else:s.append(n)
for i,g in enumerate(groups):
 card=E('article');card.set('class','experiment-card');card.set('id',f'experiment-{i+1}')
 chip=E('span','Proposed experiment');chip.set('class','category');chip.set('data-ui','true');card.append(chip)
 card.append(g[0]);card.append(factbox(experiment_facts[i]));panel=disclosure('Steps, controls and measurements',g[1:]);panel[0].set('aria-label','Read all steps, controls and measurements: '+''.join(g[0].itertext()));card.append(panel);s.append(card)
# Hardware tables only collapse. Estimates, costs and qualifications stay open.
s=sections[6]
for n in list(s):
 if n.tag=='table' and len(n.find('thead/tr'))==3:
  idx=list(s).index(n);heading=next(''.join(x.itertext()) for x in reversed(list(s)[:idx]) if x.tag=='h3');s.remove(n);panel=disclosure('Hardware, runtime and costs to check',[n]);panel[0].set('aria-label',heading+': reported hardware, runtime and cost gaps');s.insert(idx,panel)
# Stable subsection anchors across the entire report.
for si,s in enumerate(sections,1):
 for hi,h in enumerate(s.iter('h3'),1):h.set('id',f's{si}-topic-{hi}')
# Table wrapper + real accessible mobile column labels.
for parent in list(root.iter()):pass
for section in sections:
 for parent in list(section.iter()):
  for t in list(parent):
   if t.tag!='table':continue
   headers=[''.join(x.itertext()) for x in t.findall('thead/tr/th')]
   t.set('class','data-table cols-'+str(len(headers)))
   for tr in t.findall('tbody/tr'):
    for j,td in enumerate(tr):
     td.set('data-label',headers[j])
     # Labels are DOM text but aria-hidden; semantic headers remain for AT.
     label=E('span',headers[j]);label.set('class','mobile-label');label.set('aria-hidden','true');label.set('data-ui','true')
     value=E('span');value.set('class','cell-value');value.text=td.text;value.extend(list(td));td[:]=[];td.text=None;td.append(label);td.append(value)
   idx=list(parent).index(t);parent.remove(t);wrap=E('div');wrap.set('class','table-wrap');wrap.append(t);parent.insert(idx,wrap)
article=E('main');article.set('id','report');article.set('data-report-content','true');article.extend(intro);article.extend(sections)
# Render the four simple linear diagrams as accessible HTML steps, without scripts.
for parent in list(article.iter()):
 for pre in list(parent):
  if pre.tag!='pre' or pre.get('class')!='mermaid':continue
  labels=re.findall(r'\w+\["([^"\n]+)"\]',pre.text or '')
  fig=E('div');fig.set('class','flow-diagram');fig.set('role','group');fig.set('aria-label','Process diagram')
  for j,label in enumerate(labels):
   step=E('div',label);step.set('class','flow-step');fig.append(step)
   if j<len(labels)-1:
    arrow=E('span','↓');arrow.set('class','flow-arrow');arrow.set('aria-hidden','true');fig.append(arrow)
  idx=list(parent).index(pre);parent.remove(pre);parent.insert(idx,fig)
# Source blocks remain unchanged; diagram labels are verified separately.
body=ET.tostring(article,encoding='unicode',method='html')
nav='<nav aria-label="Report sections"><a class="nav-title" href="#top">EAGLE3 research plan</a>'+''.join(f'<a href="#s{i+1}"><span>{i+1:02}</span>{name}</a>' for i,name in enumerate(navlabels))+'</nav>'
css='''
:root{--bg:#000;--surface:#121417;--text:#e9edf2;--muted:#afb9c6;--line:#38414c;--accent:#8dc5ff;--soft:#1a2633;--teal:#8bddce;--teal-soft:#15312e;--amber:#e8c584;--shadow:none;color-scheme:dark}
:root:has(#theme:checked){--bg:#f3f5f7;--surface:#fff;--text:#203047;--muted:#53637a;--line:#d5deea;--accent:#185f9b;--soft:#eef5fc;--teal:#176b64;--teal-soft:#edf8f5;--amber:#765719;--shadow:0 8px 28px #243b5310;color-scheme:light}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:105px}body{margin:0;background:var(--bg);color:var(--text);font:17px/1.7 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}a{color:var(--accent);text-underline-offset:3px;overflow-wrap:anywhere}button,summary,select{font:inherit}button,summary{cursor:pointer}button{color:var(--text);background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:8px 13px;font-size:14px;min-height:44px}button:hover{background:var(--soft)}:focus-visible{outline:3px solid var(--accent);outline-offset:4px}h1,h2,h3,h4{line-height:1.25;letter-spacing:-.015em;overflow-wrap:anywhere}h1{font-size:clamp(30px,3.4vw,43px);max-width:22ch;margin:12px 0 22px}h2{font-size:29px;margin:0 0 24px;padding-top:10px}h3{font-size:22px;margin:32px 0 18px}h4{font-size:17px;margin:26px 0 12px;color:var(--teal)}p{margin:0 0 20px;max-width:74ch}strong{font-weight:650}code{font-size:.91em;background:var(--soft);padding:2px 5px;border-radius:4px;overflow-wrap:anywhere}.toolbar{position:sticky;top:0;z-index:20;background:var(--surface);border-bottom:1px solid var(--line);padding:12px 24px;display:flex;justify-content:space-between;align-items:center;gap:12px}.toolbar-label{font-size:14px;color:var(--muted)}.toolbar-controls{display:flex;gap:8px;flex-wrap:wrap}.layout{max-width:1220px;margin:auto;display:grid;grid-template-columns:240px minmax(0,1fr);gap:44px;padding:40px 24px}.layout>*{min-width:0}nav{position:sticky;top:96px;align-self:start;max-height:calc(100vh - 120px);overflow:auto;font-size:14px;line-height:1.45}nav a{display:flex;gap:12px;text-decoration:none;padding:11px 12px;border-radius:7px;margin:2px 0;color:var(--muted)}nav a span{font-size:12px;color:var(--accent);font-weight:700}nav a:hover,nav a.active{background:var(--soft);color:var(--accent)}nav .nav-title{font-size:15px;font-weight:700;color:var(--text);margin-bottom:15px}.report-section{padding:46px 0 24px;border-top:1px solid var(--line);margin-top:40px}main>p{max-width:74ch}.method-card,.experiment-card,.policy-card{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:28px;margin:24px 0;box-shadow:var(--shadow);min-width:0}.method-card{border-top:4px solid var(--accent)}.experiment-card{border-top:4px solid var(--teal)}.policy-card{border-left:4px solid var(--amber)}.method-card>h3,.experiment-card>h3,.policy-card>h3{margin:8px 0 22px}.category{display:inline-block;font-size:12px;font-weight:700;letter-spacing:.035em;color:var(--accent);background:var(--soft);border-radius:20px;padding:3px 10px;margin-bottom:8px}.experiment-card .category{color:var(--teal);background:var(--teal-soft)}.facts{margin:0 0 24px;background:var(--soft);border-radius:8px;padding:12px 16px;font-size:15px;line-height:1.55}.facts>div{display:grid;grid-template-columns:130px minmax(0,1fr);gap:12px;padding:7px 0}.facts dt{font-weight:650}.facts dd{margin:0;min-width:0}.experiment-card .facts{background:var(--teal-soft)}details{margin:20px 0}.detail-panel{border:1px solid var(--line);border-radius:9px;background:var(--surface)}summary{padding:14px 16px;color:var(--accent);font-weight:600;font-size:15px;min-height:48px}summary:hover{background:var(--soft)}summary span{margin-left:6px}.detail-body{padding:8px 18px 18px;min-width:0}.detail-body>p:last-child{margin-bottom:0}.table-wrap{margin:24px 0;max-width:100%;overflow-x:auto;border:1px solid var(--line);border-radius:9px}.data-table{width:100%;border-collapse:collapse;font-size:15px;line-height:1.6;text-align:left;table-layout:fixed}.data-table th{background:var(--soft);font-weight:650;color:var(--text);padding:13px 15px;border-bottom:2px solid var(--line);vertical-align:top}.data-table td{padding:16px 15px;vertical-align:top;border-bottom:1px solid var(--line);overflow-wrap:anywhere}.data-table tr:last-child td{border-bottom:0}.data-table tbody tr:nth-child(even){background:color-mix(in srgb,var(--soft) 40%,var(--surface))}.data-table td:first-child{font-weight:600}.data-table.cols-2 th:first-child{width:29%}.data-table.cols-3 th:first-child{width:24%}.mobile-label{display:none}.cell-value{display:inline}.mermaid{margin:28px 0;padding:24px 10px;overflow-x:auto;background:var(--soft);border-radius:10px;text-align:center}.mermaid svg{max-width:100%;height:auto}footer{max-width:1220px;margin:auto;padding:24px;color:var(--muted);font-size:14px}.skip{position:absolute;left:-9999px}.skip:focus{left:12px;top:12px;z-index:99;background:var(--surface);padding:12px}.quick-links{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 30px}.quick-links a{font-size:14px;text-decoration:none;border:1px solid var(--line);border-radius:20px;background:var(--surface);padding:7px 13px}.mobile-nav{display:none}svg text{font-family:inherit!important}
@media(max-width:950px){.layout{display:block;max-width:850px;padding:25px 20px}nav{display:none}.toolbar{position:static;padding:12px 18px;align-items:flex-start;flex-direction:column}.toolbar-label{display:none}.mobile-nav{display:block;width:100%;font-size:15px}.mobile-nav select{width:100%;padding:11px;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--text)}html{scroll-padding-top:20px}.method-card,.experiment-card,.policy-card{padding:23px}h2{font-size:26px}}
@media(max-width:600px){body{font-size:17px;line-height:1.65}.layout{padding:22px 15px}h1{font-size:32px}h3{font-size:21px}.method-card,.experiment-card,.policy-card{padding:20px 16px;border-radius:11px}.facts>div{display:block}.facts dt{font-size:13px;margin-bottom:3px}.facts dd{font-size:15px}.detail-body{padding:5px 12px 14px}.data-table,.data-table tbody,.data-table tr,.data-table td{display:block;width:100%}.data-table thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}.data-table tbody tr{padding:10px 14px;border-bottom:2px solid var(--line)}.data-table td{padding:8px 0;border:0}.data-table td:first-child{font-weight:650}.mobile-label{display:block;font-size:12px;line-height:1.4;color:var(--muted);font-weight:650;margin-bottom:4px}.cell-value{display:block}.table-wrap{border-radius:7px}.report-section{padding-top:35px}.toolbar-controls{gap:6px}.toolbar-controls button{font-size:13px;padding:8px 10px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}@media print{body{background:white;color:black;font-size:11pt}.toolbar,nav,.quick-links,footer,.skip{display:none!important}.layout{display:block;max-width:none;padding:0}.detail-panel,.method-card,.experiment-card,.policy-card{box-shadow:none;border-color:#ccc}summary{display:none}.detail-body{display:block!important}.report-section{break-before:page}.table-wrap{overflow:visible}a{color:#174e79}.mobile-label{display:none!important}}
'''
css += """
.global-toggle,.detail-toggle{position:absolute;width:1px;height:1px;padding:0;margin:0;opacity:0;overflow:hidden}.control-label{display:inline-block;color:var(--text);background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:8px 13px;font-size:14px;min-height:44px;cursor:pointer}.control-label:hover{background:var(--soft)}#all:checked~.toolbar label[for=all],#theme:checked~.toolbar label[for=theme]{background:var(--soft);border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent)}#all:focus-visible~.toolbar label[for=all],#theme:focus-visible~.toolbar label[for=theme]{outline:3px solid var(--accent);outline-offset:3px}.detail-label{display:block;cursor:pointer;padding:14px 16px;color:var(--accent);font-weight:600;font-size:15px;min-height:48px}.detail-label:before{content:'▸';display:inline-block;margin-right:9px}.detail-toggle:checked+.detail-label:before,#all:checked~.layout .detail-label:before{content:'▾'}.detail-toggle:focus-visible+.detail-label{outline:3px solid var(--accent);outline-offset:3px}.detail-panel .detail-body{display:none}.detail-toggle:checked~.detail-body,#all:checked~.layout .detail-body,.detail-panel:has(:target) .detail-body{display:block}.flow-diagram{margin:28px 0;padding:20px;background:var(--soft);border-radius:10px;display:flex;flex-direction:column;align-items:center}.flow-step{max-width:440px;width:100%;padding:15px 20px;background:var(--surface);border:1px solid var(--accent);border-radius:9px;font-size:16px;line-height:1.5;text-align:center}.flow-arrow{font-size:23px;line-height:1.4;color:var(--accent)}.mobile-links{display:flex;flex-direction:column;gap:5px;padding:0 15px 15px}.mobile-links a{padding:9px 0;text-decoration:none}.back-top{display:inline-block;margin-top:18px}.mobile-nav summary{padding:10px 0}.mobile-nav{margin:0}.detail-panel{position:relative}
@media print{.global-toggle,.detail-toggle,.detail-label{display:none!important}.detail-panel .detail-body{display:block!important}}
"""
css += """
.detail-label{display:grid;grid-template-columns:20px minmax(0,1fr) auto;align-items:center;gap:10px;background:var(--soft);border-radius:8px;line-height:1.45;padding:16px;font-weight:650}.detail-label:before{font-size:20px;margin:0}.detail-label>span{margin:0}.disclosure-cue{display:inline-block;border:1px solid var(--accent);border-radius:6px;padding:5px 9px;font-size:12px;white-space:nowrap;background:var(--surface);color:var(--accent)}.cue-open{display:none}.detail-toggle:checked+.detail-label .cue-closed,#all:checked~.layout .cue-closed{display:none}.detail-toggle:checked+.detail-label .cue-open,#all:checked~.layout .cue-open{display:inline}.detail-label:hover{outline:1px solid var(--accent);outline-offset:-1px}.detail-body{padding-top:18px}
@media(max-width:450px){.detail-label{grid-template-columns:18px minmax(0,1fr);gap:6px 9px;padding:13px}.disclosure-cue{grid-column:2;justify-self:start;margin-top:4px!important}}
"""
mobilelinks=''.join(f'<a href="#s{i+1}">{i+1}. {n}</a>' for i,n in enumerate(navlabels))
html="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EAGLE3: Attack Methods and Experiment Plan</title><style>"""+css+"""</style></head><body id="top"><a class="skip" href="#report">Skip to report</a><input type="checkbox" id="all" class="global-toggle" aria-label="Show all details"><input type="checkbox" id="theme" class="global-toggle" aria-label="Light theme"><header class="toolbar"><span class="toolbar-label">EAGLE3 · Research plan</span><div class="toolbar-controls"><label class="control-label" for="all">Show all details</label><label class="control-label" for="theme">Light theme</label></div><details class="mobile-nav"><summary>Go to section</summary><div class="mobile-links">"""+mobilelinks+"""</div></details></header><div class="layout">"""+nav+body+"""</div><footer>Select “Show all details” to expand every method, experiment and hardware table.<br><a class="back-top" href="#top">Back to top</a></footer></body></html>"""
# Add quick navigation outside canonical blocks.
html=html.replace('<main id="report" data-report-content="true">','<main id="report" data-report-content="true"><div class="quick-links" data-ui="true"><a href="#s1">Understand the comparisons</a><a href="#s2">Read the attack methods</a><a href="#s5">Plan an experiment</a></div>')
(P/'artifact-readable.html').write_text(html)
def fnv(s):
 h=14695981039346656037
 for v in s.encode('utf-16-le'):
  pass
 b=s.encode('utf-16-le')
 for i in range(0,len(b),2):h=((h^(b[i]+256*b[i+1]))*1099511628211)&((1<<64)-1)
 return format(h,'016x')
manifest={'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'html_sha256':hashlib.sha256(html.encode()).hexdigest(),'blocks':blocks,'links':links,'block_count':len(blocks),'text_chars':len('\n'.join(blocks)),'text_fnv64':fnv('\n'.join(blocks)),'links_fnv64':fnv(json.dumps(links,ensure_ascii=False,separators=(',',':'))),'table_count':sum(1 for s in sections for _ in s.iter('table')),'detail_count':panel_count,'diagrams':4}
(P/'redesign-expected.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print({k:v for k,v in manifest.items() if k not in ('blocks','links')})
