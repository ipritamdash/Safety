"""Assemble provenance without changing or upgrading branch review verdicts."""
import copy,json,re
from pathlib import Path
P=Path(__file__).resolve().parent
bundles=[('sd',P/'discovery/sd/evidence.json'),('input',P/'discovery/input/evidence.json'),('poison',P/'discovery/poison/evidence.json'),('evaluation',P/'discovery/evaluation/evidence.json'),('verifier',P/'discovery/verifier/evidence.json'),('supplied',P/'references/poison-verification/evidence.json'),('sf',P/'audits/source-fidelity-evidence.json'),('root',P/'references/root-evidence.json')]
# Optional followups have distinct IDs/prefixes and retain their actual execution records.
for label,rel in [('inputclosure','discovery/input/final-gap-additions.json'),('method','audits/methodology-evidence.json'),('publicationpoison','audits/publication-gap-poison-normalized.json'),('publicationinput','discovery/publication-gap-input-normalized.json')]:
 if (P/rel).exists():bundles.append((label,P/rel))
result={'question':'Which post-mid-2024 adversarial, poisoning, integrity and privacy methods support an EAGLE3 baseline and later subliminal study, under what permissions and resources?','as_of':'2026-10-12','verification_mode':'mixed','sources':[],'claims':[],'report_claim_ids':[],'searches':[],'coverage':{'areas':[],'gaps':[],'stopping_reason':'See coverage.md: central recommendations checked; paper/code/access gaps retained rather than promoted to completed reproduction.'},'provenance':[]}
for label,path in bundles:
 if not path.exists():continue
 d=json.loads(path.read_text()); sm={s['id']:label+':'+s['id'] for s in d.get('sources',[])}; cm={c['id']:label+':'+c['id'] for c in d.get('claims',[])}
 for old in d.get('sources',[]):
  s=copy.deepcopy(old);s['id']=sm[old['id']];s['origin_record']=str(path.relative_to(P));s['original_family_id']=s.get('family_id')
  match=re.search(r'arxiv.org/(?:html|abs|pdf)/(\d{4}\.\d{4,5})',s['url']) or re.search(r'arxiv.org/(?:html|abs|pdf)/(\d{4}\.\d{4,5})',s.get('preprint',''))
  if match:s['family_id']='arxiv:'+match[1]
  else:
   family_match=re.search(r'(\d{4}\.\d{4,5})',s.get('family_id',''))
   if family_match:s['family_id']='arxiv:'+family_match[1]
   elif s['family_id']=='securesd':s['family_id']='arxiv:2610.08678'
   elif s['family_id']=='subliminal-original':s['family_id']='arxiv:2507.14805'
   elif s['family_id']=='gguf-gap':s['family_id']='arxiv:2505.23786'
   elif s['family_id']=='subliminal-open-reproduction':s['family_id']='arxiv:2609.12586'
   elif s['family_id']=='rapid-poison':s['family_id']='arxiv:2606.16242'
   elif s['family_id']=='gatebreaker':s['family_id']='arxiv:2512.21008'
   elif s['family_id']=='study-acl-1484':s['family_id']='arxiv:2604.09748'
  result['sources'].append(s)
 for old in d.get('claims',[]):
  c=copy.deepcopy(old);c['id']=cm[old['id']];c['origin_record']=str(path.relative_to(P))
  for e in c.get('evidence',[]):e['source_id']=sm[e['source_id']]
  result['claims'].append(c)
 result['report_claim_ids'] +=[cm[x] for x in d.get('report_claim_ids',[]) if x in cm]
 for old in d.get('searches',[]):
  s=copy.deepcopy(old);s['inspected_source_ids']=[sm[x] for x in s.get('inspected_source_ids',[]) if x in sm];s['origin_record']=str(path.relative_to(P));result['searches'].append(s)
 result['coverage']['areas'].append({'question':d.get('question',label),'status':'answered','scope':'Source-reading branch delivered; this is not complete reproduction. Follow its reading limits and unresolved claims.','source_ids':list(sm.values()),'claim_ids':list(cm.values()),'next_action':'See branch memo/read-coverage and final coverage inventory.'})
 result['coverage']['gaps']+=d.get('coverage',{}).get('gaps',[])
 result['provenance'].append({'branch':label,'bundle':str(path.relative_to(P)),'sources':len(sm),'claims':len(cm)})
rootlog=json.loads((P/'search-log-root.json').read_text())
if isinstance(rootlog,dict):rootlog=rootlog.get('searches',rootlog.get('queries',[]))
for old in rootlog:
 for query in old.get('queries',[old.get('query')]):
  if not query:continue
  s=copy.deepcopy(old);s.pop('queries',None);s['query']=query;s.setdefault('platform','web');s.setdefault('searched_at','2026-10-12');s['searched_at_timestamp']=s['searched_at'];s['searched_at']=s['searched_at'][:10];s.setdefault('filters',{});s['inspected_source_ids']=[];s['origin_record']='search-log-root.json';result['searches'].append(s)
(P/'evidence.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
# Supplied list is deduplicated by paper ID, retaining which documents supplied it.
initial=json.loads((P/'references/paper-inventory-initial.json').read_text())
excluded={'2412.19394':'pure slowdown/resource-exhaustion, outside requested baseline','2605.14005':'Mistletoe excluded by requested scope','2607.21804':'ADSD excluded by requested scope','2610.10929':'pure slowdown/resource-exhaustion, outside requested baseline'}
background={'2602.06036','2607.05147','2609.24150','2609.37532'}
for row in initial:
 ident=row['id'];ss=[s for s in result['sources'] if s['family_id']=='arxiv:'+ident];row['source_records']=[s['id'] for s in ss]
 if ident[:4]<'2407':row['status']='excluded: first publication precedes July 2024 cutoff'
 elif ident in excluded:row['status']='excluded: '+excluded[ident]
 elif ident in background:row['status']='background identity/abstract screened; full method reading unfinished'
 elif ss:row['status']='primary source read within recorded scope; see source-specific reading/limits (not whole-paper certification)'
 else:row['status']='unresolved: not reconciled to a primary reading record'
 row['reading_records']=sorted(set(s['origin_record'] for s in ss))
(P/'references/paper-inventory-final.json').write_text(json.dumps(initial,indent=2,ensure_ascii=False)+'\n')
lines=['# Supplied-paper coverage','','This table accounts for every arXiv study family extracted from the six supplied references. Source access is not the same as full reading; follow the linked records for actual sections and unread material. Different versions remain in the evidence ledger.','','| Paper | Status | Reading record |','|---|---|---|']
for row in sorted(initial,key=lambda r:r['id']):
 links=', '.join(f'[{x}]({x})' for x in row['reading_records']) or 'See references/additional-boundaries.md / exclusion reason'
 lines.append(f"| [{row['id']}](https://arxiv.org/abs/{row['id']}) | {row['status']} | {links} |")
(P/'supplied-paper-coverage.md').write_text('\n'.join(lines)+'\n')
stats={'bundle_sources':len(result['sources']),'distinct_families':len(set(s['family_id'] for s in result['sources'])),'claims':len(result['claims']),'logged_queries':len(result['searches']),'unique_query_strings':len(set(s['query'] for s in result['searches'])),'supplied_arxiv_families':len(initial),'unresolved_supplied':[r['id'] for r in initial if r['status'].startswith('unresolved')]}
(P/'coverage-stats.json').write_text(json.dumps(stats,indent=2)+'\n');print(json.dumps(stats,indent=2))
