"""Quote reconstruction, not historically validated match prediction. No network or secrets.

Main family: T ~ NB(mean=mu, inverse_shape=phi); H|T ~ Binomial(T,s),
with each even-T diagonal cell tilted by exp(delta), renormalized within T.
Correct-score odds are held out of all fitting. Each market family has equal
total squared-error weight; nested lines are not independent observations.
"""
from pathlib import Path
from datetime import datetime
import json, math, hashlib
import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln, xlogy
from scipy.stats import poisson, nbinom

RUN=Path(__file__).resolve().parents[1]
ROOT=RUN.parent
MAX_T=80
T=np.arange(MAX_T+1)
tt,hh=np.tril_indices(MAX_T+1); aa=tt-hh; dd=hh-aa
lc=gammaln(tt+1)-gammaln(hh+1)-gammaln(aa+1)

def devig(prices):
    x=1/np.asarray(prices,float)
    assert np.all(np.asarray(prices)>1)
    return x/x.sum()

def settle(values,line,kind):
    assert abs(line*4-round(line*4))<1e-9
    lines=[line] if abs(line*2-round(line*2))<1e-9 else [math.floor(line*2)/2,math.ceil(line*2)/2]
    z=np.array([values+x if kind=='AH' else values-x for x in lines])
    return (z>1e-9).mean(axis=0),(z < -1e-9).mean(axis=0)

def joint(theta):
    mu,s,phi,delta=theta
    total=poisson.pmf(T,mu) if phi<1e-6 else nbinom.pmf(T,1/phi,1/(1+phi*mu))
    cond=np.exp(lc+xlogy(hh,s)+xlogy(aa,1-s))
    cond*=np.exp(delta*(dd==0))
    z=np.bincount(tt,weights=cond,minlength=len(T))
    p=total[tt]*cond/z[tt]
    return p/p.sum(),total

def extract(e,b,received):
    markets={m['key']:m for m in b['markets']}
    constraints=[]; omitted=[]; timestamps=[]
    assert b['key']=='pinnacle'
    def add(group,label,q,w,l,stamp):
        age=(received-datetime.fromisoformat(stamp.replace('Z','+00:00'))).total_seconds()
        assert -2<=age<=900,(e['id'],label,'stale',age)
        constraints.append({'group':group,'label':label,'q':float(q),'w':w,'l':l,'last_update':stamp})
        timestamps.append(stamp)
    eu=markets['h2h']; euo={o['name']:o for o in eu['outcomes']}
    assert set(euo)=={e['home_team'],e['away_team'],'Draw'}
    euq=devig([euo[n]['price'] for n in [e['home_team'],'Draw',e['away_team']]])
    for name,mask,q in zip(['H','D','A'],[dd>0,dd==0,dd<0],euq):
        add('EU',name,q,mask.astype(float),(~mask).astype(float),eu['last_update'])
    for group,keys in [('AH',['spreads','alternate_spreads']),('OU',['totals','alternate_totals'])]:
        pairs={}
        for key in keys:
            if key not in markets:continue
            m=markets[key];out=m['outcomes']
            if group=='AH':
                left={float(o['point']):o for o in out if o['name']==e['home_team']}
                right={-float(o['point']):o for o in out if o['name']==e['away_team']}
            else:
                left={float(o['point']):o for o in out if o['name']=='Over'}
                right={float(o['point']):o for o in out if o['name']=='Under'}
            assert set(left)==set(right),(e['id'],key,'unpaired line')
            for line in left:
                candidate=(m['last_update'],left[line]['price'],right[line]['price'])
                if line not in pairs or candidate[0]>pairs[line][0]:pairs[line]=candidate
        for line,(stamp,o1,o2) in sorted(pairs.items()):
            q=devig([o1,o2])[0]
            if group=='AH' and abs(line)<=.5:
                omitted.append({'group':group,'line':line,'reason':'Settlement determined by HDA alone; avoid repeating EU information.','q':float(q)})
                continue
            w,l=settle(dd if group=='AH' else tt,line,group)
            add(group,f'{group}:{line:g}',q,w,l,stamp)
    bm=markets['btts'];bo={o['name']:o['price'] for o in bm['outcomes']};assert set(bo)=={'Yes','No'}
    mask=(hh>0)&(aa>0)
    add('BTTS','BTTS:Yes',devig([bo['Yes'],bo['No']])[0],mask.astype(float),(~mask).astype(float),bm['last_update'])
    groups={g:sum(c['group']==g for c in constraints) for g in {c['group'] for c in constraints}}
    return constraints,omitted,groups,euq,timestamps

def run_fit(constraints,groups,family):
    W=np.array([c['w'] for c in constraints]);L=np.array([c['l'] for c in constraints]);q=np.array([c['q'] for c in constraints])
    weights=np.array([1/math.sqrt(groups[c['group']]) for c in constraints])
    def expand(x): return [x[0],x[1],0.,0.] if family=='poisson' else x
    def res(x):
        p,_=joint(expand(x));win=W@p;loss=L@p;pred=win/(win+loss)
        quote=(pred-q)*weights
        # Minimal deterministic regularization resolves near-flat solutions;
        # coefficient is fixed ex ante, not fitted against results.
        return quote if family=='poisson' else np.r_[quote,0.001*x[2],0.001*x[3]]
    lower=[.2,.005] if family=='poisson' else [.2,.005,0.,-2.]
    upper=[8.,.995] if family=='poisson' else [8.,.995,1.,2.]
    starts=[[2.7,.5],[3.2,.8],[3.2,.2]] if family=='poisson' else [[2.7,.5,.05,0.],[3.2,.8,.1,.2],[3.2,.2,.1,.2],[2.2,.5,.3,-.2]]
    fits=[least_squares(res,x,bounds=(lower,upper),xtol=1e-11,ftol=1e-11,gtol=1e-11,max_nfev=350) for x in starts]
    best=min(fits,key=lambda f:np.dot(f.fun,f.fun));theta=expand(best.x)
    p,total=joint(theta);win=W@p;loss=L@p;pred=win/(win+loss)
    order=np.lexsort((aa,hh,-p))[:5]
    tail=float(poisson.sf(MAX_T,theta[0]) if theta[2]<1e-6 else nbinom.sf(MAX_T,1/theta[2],1/(1+theta[2]*theta[0])))
    assert tail<1e-8 and abs(p.sum()-1)<1e-10
    return {'family':family,'parameters':dict(zip(['mu','s','inverse_shape_phi','within_total_draw_delta'],map(float,theta))),
        'optimizer_success':bool(best.success),'weighted_squared_distance':float(np.dot(best.fun,best.fun)),
        'all_start_objectives':[float(np.dot(f.fun,f.fun)) for f in fits],
        'mean_home_goals':float(p@hh),'mean_away_goals':float(p@aa),
        'HDA':[float(p[mask].sum()) for mask in [dd>0,dd==0,dd<0]],
        'total_4_plus':float(p[tt>=4].sum()),'btts':float(p[(hh>0)&(aa>0)].sum()),
        'top3_sum':float(p[order[:3]].sum()),'omitted_tail_mass':tail,
        'top5':[{'home':int(hh[i]),'away':int(aa[i]),'probability':float(p[i])} for i in order],
        'fit_residuals':[{'group':c['group'],'label':c['label'],'target':c['q'],'model':float(v),'difference_pp':100*float(v-c['q']),'last_update':c['last_update']} for c,v in zip(constraints,pred)],
        'group_rmse_pp':{g:float(100*np.sqrt(np.mean([(v-c['q'])**2 for c,v in zip(constraints,pred) if c['group']==g]))) for g in groups},
        'score_matrix_0_to_10':[[float(p[(hh==h)&(aa==a)].sum()) for a in range(11)] for h in range(11)]}

def main():
    contexts=json.loads((ROOT/'official_context.json').read_text())['matches']
    aliases={'Turkey':'Türkiye','Czech Republic':'Czechia'}
    rows=[]
    paths=sorted(p for p in (RUN/'raw').glob('quotes_*.json') if '.meta.' not in p.name)
    assert len(paths)==8
    old={e['id']:e for e in json.loads((ROOT/'raw/03_odds.json').read_text())}
    for path in paths:
        e=json.loads(path.read_text());meta=json.loads(path.with_suffix('.meta.json').read_text())
        assert meta['success'] and hashlib.sha256(path.read_bytes()).hexdigest()==meta['response_sha256']
        assert all(e[k]==old[e['id']][k] for k in ['home_team','away_team','commence_time','sport_key'])
        received=datetime.fromisoformat(meta['received_at_utc'].replace('Z','+00:00'))
        assert received<datetime.fromisoformat(e['commence_time'].replace('Z','+00:00'))
        c=next(c for c in contexts if c['home']==aliases.get(e['home_team'],e['home_team']) and c['away']==e['away_team'])
        b=next(b for b in e['bookmakers'] if b['key']=='pinnacle')
        constraints,omitted,groups,euq,timestamps=extract(e,b,received)
        fits=[run_fit(constraints,groups,family) for family in ['nb_draw_tilt','poisson']]
        rows.append({'event_id':e['id'],'home':e['home_team'],'away':e['away_team'],'match_zh':c['home_zh']+'—'+c['away_zh'],
            'kickoff_beijing':c['kickoff_beijing'],'received_at_utc':meta['received_at_utc'],
            'source_sha256':meta['response_sha256'],'bookmaker':'pinnacle','groups':groups,
            'EU_HDA':euq.tolist(),'omitted_duplicate_constraints':omitted,'models':fits,
            'market_timestamp_min':min(timestamps),'market_timestamp_max':max(timestamps)})
        print(rows[-1]['match_zh'],[(f['family'],[(x['home'],x['away'],round(100*x['probability'],1)) for x in f['top5'][:3]],f['group_rmse_pp']) for f in fits],flush=True)
    result={'purpose':'Market-consistent score reconstruction; unvalidated probabilities, not empirical accuracy.',
        'correct_score_used_for_fit':False,'same_bookmaker_only':True,'bookmaker':'pinnacle',
        'market_family_weights':'EU, AH, OU, BTTS each total weight 1. Mean squared probability errors; not likelihood.',
        'duplicate_policy':'Duplicate main/alternate point retained once; AH |line|<=0.5 omitted because determined by HDA.',
        'regularization':'Added residuals 0.001*phi and 0.001*delta; not tuned on results.',
        'limitation':'No historical calibration, lineup/news variables or fit to match outcomes. Scores and tails remain family-dependent.',
        'matches':rows}
    (RUN/'analysis/joint_score_models.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
