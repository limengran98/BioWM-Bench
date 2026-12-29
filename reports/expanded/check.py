"""Descriptive summaries for the 406-setting release. No model fitting.
Python 3.10+. Input is the selected columns of the paper's archived scores.
"""
from pathlib import Path
import csv
from collections import Counter, defaultdict
from statistics import mean, median
from math import isclose
P=Path(__file__).resolve().parent
def read(name):
    with (P/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def export(name,rows):
    with (P/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
z=read('settings_406.csv')
assert (len(z),len({r['source'] for r in z}),len({r['method'] for r in z}),sum(int(r['groups']) for r in z))==(406,23,19,1595)
split=[r for r in z if r['win_first']!=r['win_second']]
assert len(split)==161 and len(set(r['source'] for r in split))==22
assert sum(int(r['win_both']) for r in z)==128
assert [sum(r['task'] in g for r in z) for g in ('ABC','DEF','GH')]==[155,137,114]
print('Reference-dependent',len(split),'of',len(z),'both',sum(int(r['win_both']) for r in z))
pairs=read('cross_source_pairs.csv')
for omit in ('','DG'):
    p=[r for r in pairs if r['task'] not in omit]
    print('Omit',omit,'eligible pairs, reversals, reversals >5%:',len(p),sum(int(r['reversal']) for r in p),sum(int(r['above_5pct']) for r in p))
    assert (len(p),sum(int(r['reversal']) for r in p),sum(int(r['above_5pct']) for r in p))==((170,95,78) if omit=='' else (114,64,56))
def bysource(task):
    groups=defaultdict(list)
    for r in z:
        if r['task']==task:groups[r['source']].append(r)
    return groups
a=bysource('A')
assert len(a)==13 and all(len(r)==8 for r in a.values())
wins=[]; out=[]
for s,rs in sorted(a.items()):
    seq=sorted(rs,key=lambda r:float(r['score']))
    assert float(seq[0]['score'])<float(seq[1]['score'])
    wins.append(seq[0]['method'])
    out.append(dict(source=s,first=seq[0]['method'],lower_than_both=sum(int(r['win_both']) for r in rs)))
assert len(set(wins))==6 and sum(r['lower_than_both']>0 for r in out)==9
print('Trajectory first place',Counter(wins))
export('trajectory_13.csv',out)
for s,rs in bysource('D').items():
    for r in rs:
        ra=next(v for v in a[s] if v['method']==r['method'])
        assert ra['win_both']==r['win_both']
for s,rs in bysource('H').items():
    print(s,'best forecast vs highest hit rate among 8:',min(a[s],key=lambda r:float(r['score']))['method'],max(rs,key=lambda r:float(r['score']))['method'])
    assert all(float(r['score']) < float(r['reference_2']) for r in rs)
loc=[r for r in z if r['series']=='locations']
assert len(loc)==96 and all((r['first'],r['second'])==('random','predicted_change') for r in loc)
red=[100*(1-float(r['reference_2'])/float(r['reference_1'])) for r in loc]
print('Change lower than random; median error reduction (%)',sum(d>0 for d in red),median(red))
assert sum(d>0 for d in red)==93 and round(median(red),2)==2.01
print('Change lower than disagreement',sum(float(r['score'])>float(r['reference_2']) for r in loc))
# Compare both metrics on the same subset of zero-budget panels. Earlier
# and newer archive IDs are reconciled before the aggregation.
raw=read('matched_panels.csv')
labels={r['id']:r for r in read('assignment49.csv')}
assert len(labels)==49
panel=defaultdict(dict)
for r in raw:
    assert int(r['budget'])==0 and int(r['conditions'])>1
    k=(r['id'],r['fold'],r['panel'],r['replicate'])
    assert r['predictor'] not in panel[k]
    panel[k][r['predictor']]=r
byseed=defaultdict(list)
for (i,fold,j,rep),pair in panel.items():
    m,b=pair['model'],pair['shifted']
    assert m['conditions']==b['conditions']
    byseed[i,fold,j].append((float(b['energy'])-float(m['energy']),float(m['match'])-float(b['match'])))
def avg(rows):return tuple(mean(v) for v in zip(*rows))
fold_scores=defaultdict(list)
for (i,fold,j),rows in byseed.items():fold_scores[i,fold].append(avg(rows))
final=defaultdict(list)
for (i,fold),rows in fold_scores.items():final[i].append(avg(rows))
assert set(final)==set(labels)
def sign(v):return int(v>1e-10)-int(v< -1e-10)
results=[];counts=Counter(); sources=set()
for i,reference in sorted(labels.items()):
    x,y=avg(final[i])
    assert len(final[i])==int(reference['n']) and abs(y-float(reference['gain']))<1e-10
    source=reference['key'][2:5]
    counts[sign(x),sign(y)]+=1
    opposite=sign(x)*sign(y)<0
    if opposite:sources.add(source)
    results.append(dict(id=i,key=reference['key'],method=reference['method'],folds=len(final[i]),
                        energy_reference_minus_model=x,accuracy_model_minus_reference=y,opposite=int(opposite)))
print('Signs (distribution, identification)',counts,sorted(sources))
assert counts[1,-1]==counts[-1,1]==7 and len(sources)==5
assert sum(float(r['holm_49'])<.05 for r in labels.values())==2
export('comparison_49.csv',results)

# Independent checks of the direction of differences with additional data.
D=defaultdict(list)
for r in read('revision.csv'):
    b,a=float(r['before']),float(r['after'])
    assert a<b
    D[r['source']].append((b-a,b,a))
assert len(D)==10 and all(len(rs)==8 for rs in D.values())
assert all(max(rs)[1]==max(r[1] for r in rs) for rs in D.values())
assert sum(max(rs)[2]==min(r[2] for r in rs) for rs in D.values())==2
h=defaultdict(list)
for r in read('ridge.csv'):h[r['source']].append(r)
rel=[100*(1-mean(float(r['ridge']) for r in rs)/mean(float(r['latest']) for r in rs)) for rs in h.values()]
assert len(rel)==13 and sum(v>0 for v in rel)==12 and round(median(rel),2)==4.70
B=bysource('B')
assert len(B)==6 and sum(any(all(r[c]=='0' for r in rs) for c in ('win_first','win_second')) for rs in B.values())==5
assert all(r['win_first']=='0' and r['win_second']=='1' for r in z if r['task']=='C')
ep=read('equal_mean.csv')
assert len({r['source'] for r in ep})==4 and all(r['queries']==r['queries_favor_cloud'] for r in ep)
assert sum(int(r['queries']) for r in ep)==1271
tim=next(r for r in read('timing_summary.csv') if r['policy']=='plan_vote' and r['source']=='S02')
assert round(100*float(tim['schedule_minus_policy']),2)==35.66
sg=read('source_tests.csv')
assert sum(int(r['settings']) for r in sg)==294 and len(sg)==7
print('Verified matched summary, rank changes, forecast history, feedback and imaging metrics.')
