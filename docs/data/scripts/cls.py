import json, glob, os, statistics as st
R='/tmp/ext/tsml-repo'; E='/tmp/ext/tsml-eval/results/classification'
L=lambda f:[x.strip() for x in open(f'{R}/archive_lists/{f}') if x.strip()]
meta={}
for l in open(f'{R}/manifest/datasets.jsonl'):
    d=json.loads(l); meta[d['dataset_name']]=d
def res(path):
    out={}
    for line in open(path):
        p=line.strip().split(',')
        if p[0].startswith('Resamples') or p[0].startswith('folds'): continue
        try: v=[float(x) for x in p[1:] if x!='']
        except: continue
        if v: out[p[0]]=v
    return out
def allres(d):
    return {os.path.basename(f).replace('_accuracy.csv',''):res(f) for f in glob.glob(f'{E}/{d}/*_accuracy.csv')}
U=allres('Univariate'); M=allres('Multivariate')
import sys
lists={'UCR128':L('UnivariateClassification128-UCR2018.txt'),'UCR112':L('UnivariateClassification112-UCR2018Clean.txt'),
 'Redux30':L('UnivariateClassification30-Bakeoff2024.txt'),'UEA30':L('MultivariateClassification30-UEA2018.txt'),
 'UEA26':L('MultivariateClassification26-UEA2018Clean.txt'),'MVcore':L('MultivariateClassification65-MultiverseCore.txt'),
 'MV133':L('MultivariateClassification133-MultiverseClean.txt')}
for k,v in lists.items(): print(k,len(v))
rows=[]
for src,names,R_ in [('UCR',lists['UCR112'],U),('Redux',lists['Redux30'],U),('UEA',lists['UEA26'],M)]:
    for n in names:
        m=meta.get(n) or meta.get(n.replace('_eq','')) 
        s=m['statistics'] if m else {}
        hc=R_.get('HC2',{}).get(n); dtw=(R_.get('1NN-DTW') or R_.get('1NN-DTW-D') or {}).get(n)
        best=max((st.mean(r[n]) for r in R_.values() if n in r),default=None)
        rows.append(dict(src=src,name=n,test=s.get('case_counts',{}).get('test'),train=s.get('case_counts',{}).get('train'),
          cls=s.get('n_classes'),ch=s.get('n_channels'),len=s.get('series_length',{}).get('max'),
          hc2=round(st.mean(hc),3) if hc else None,hc2sd=round(st.pstdev(hc),3) if hc else None,
          dtw=round(st.mean(dtw),3) if dtw else None,best=round(best,3) if best else None,nmodels=sum(n in r for r in R_.values())))
json.dump(rows,open('/tmp/mtseb/cls.json','w'),indent=0)
miss=[r['name'] for r in rows if r['test'] is None or r['hc2'] is None]
print('rows',len(rows),'missing',miss)
