import json,pickle,sys,numpy as np
NB=sys.argv[1]; PK=sys.argv[2]
import os
D=[json.loads(l) for l in open(NB)]
P=pickle.load(open(PK,'rb'))
lm={}; nt={}
for (ci,hi),(s,n) in zip(P['idx'],P['res']): lm[(ci,hi)]=s; nt[(ci,hi)]=n
# errors
cache=PK+'.err'
if os.path.exists(cache): E=pickle.load(open(cache,'rb'))
else:
    from whisper_normalizer.english import EnglishTextNormalizer
    nrm=EnglishTextNormalizer()
    def ed(r,h):
        m,n=len(r),len(h); prev=list(range(n+1))
        for i in range(1,m+1):
            cur=[i]+[0]*n; ri=r[i-1]
            for j in range(1,n+1): cur[j]=min(prev[j]+1,cur[j-1]+1,prev[j-1]+(ri!=h[j-1]))
            prev=cur
        return prev[n]
    E=[]
    for ci,r in enumerate(D):
        ref=nrm(r['ref']).split()
        E.append((len(ref),[ed(ref,nrm(h['text']).split()) for h in r['hyps']]))
    pickle.dump(E,open(cache,'wb'))
Ntot=sum(n for n,_ in E)
AC=[np.array([h['ac'] for h in r['hyps']]) for r in D]
LM=[np.array([lm[(ci,hi)] for hi in range(len(r['hyps']))]) for ci,r in enumerate(D)]
NT=[np.array([nt[(ci,hi)] for hi in range(len(r['hyps']))]) for ci,r in enumerate(D)]
ERR=[np.array(e) for _,e in E]
NR=np.array([n for n,_ in E])
def wer(lam,mu,ids):
    return 100*sum(ERR[i][np.argmax(AC[i]+lam*LM[i]+mu*NT[i])] for i in ids)/NR[ids].sum()
allids=np.arange(len(D))
print('baseline(hyp0) %.3f'%(100*sum(ERR[i][0] for i in allids)/Ntot))
print('argmax-ac      %.3f'%wer(0,0,allids))
print('oracle         %.3f'%(100*sum(ERR[i].min() for i in allids)/Ntot))
print('mean hyps %.1f'%np.mean([len(e) for _,e in E]))
lams=np.arange(0,2.01,0.05); mus=[0.0,0.25,0.5,1.0,-0.25]
best=None
for lam in lams:
    w=wer(lam,0,allids)
    if best is None or w<best[1]: best=(lam,w)
print('dev-tuned lambda %.2f -> %.3f (delta %.3f)'%(best[0],best[1],best[1]-wer(0,0,allids)))
# 5-fold CV
rng=np.random.RandomState(0); perm=rng.permutation(len(D)); folds=np.array_split(perm,5)
tot=0; sel=[]
for k in range(5):
    te=folds[k]; tr=np.concatenate([folds[j] for j in range(5) if j!=k])
    bl,bm,bw=0,0,1e9
    for lam in lams:
        for mu in mus:
            w=wer(lam,mu,tr)
            if w<bw: bw,bl,bm=w,lam,mu
    sel.append((bl,bm))
    tot+=sum(ERR[i][np.argmax(AC[i]+bl*LM[i]+bm*NT[i])] for i in te)
print('5-fold CV WER  %.3f  (delta %.3f)  params %s'%(100*tot/Ntot,100*tot/Ntot-wer(0,0,allids),sel))
