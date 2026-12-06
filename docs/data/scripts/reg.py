import json, glob, os, statistics as st
R='/tmp/ext/tsml-repo'; E='/tmp/ext/tsml-eval/results/regression'
L=[x.strip() for x in open(f'{R}/archive_lists/Regression63-MonashExtendedClean.txt') if x.strip()]
M19=[x.strip() for x in open(f'{R}/archive_lists/Regression19-Monash.txt') if x.strip()]
meta={}
for l in open(f'{R}/manifest/datasets.jsonl'):
    d=json.loads(l); meta[d['dataset_name']]=d
res={}
for f in glob.glob(f'{E}/*_rmse.csv'):
    m=os.path.basename(f)[:-9]; res[m]={}
    for line in open(f):
        p=line.strip().split(',')
        try: v=[float(x) for x in p[1:] if x!='']
        except: continue
        if v: res[m][p[0]]=v
rows=[]
for n in L:
    s=(meta.get(n) or meta.get(n.replace('_eq','').replace('_nmv','')) or {}).get('statistics',{})
    have={m:r[n] for m,r in res.items() if n in r}
    best=min(have,key=lambda m:st.mean(have[m])) if have else None
    rows.append(dict(name=n,m19=n in M19,test=s.get('case_counts',{}).get('test'),train=s.get('case_counts',{}).get('train'),ch=s.get('n_channels'),len=s.get('series_length',{}).get('max'),
      nmodels=len(have),best=best,best_rmse=round(st.mean(have[best]),4) if best else None,
      ridge=round(st.mean(have['Ridge']),4) if 'Ridge' in have else None,
      cv=round(st.pstdev(have[best])/st.mean(have[best]),3) if best else None))
json.dump(rows,open('/tmp/mtseb/reg.json','w'))
for x in rows: print(x)
