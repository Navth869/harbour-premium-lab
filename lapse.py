"""Five-year, plan-pooled piecewise exponential lapse model. No real histories bundled."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parent
YEARS = np.arange(5)
SHAPE = 3.0


def aggregate(records, ids):
    """Follow from issue to first lapse or independent censoring, capped at 5 years."""
    E = np.zeros((len(ids),5))
    D = np.zeros_like(E,dtype=int)
    lookup = {id_:i for i,id_ in enumerate(ids)}
    seen = set()
    for r in records:
        key = r['policy_id'].strip()
        if not key or key in seen:
            raise ValueError('Require a unique, nonempty pseudonymous policy_id per issued policy.')
        seen.add(key)
        if r['plan_id'] not in lookup or r['status'] not in ('lapse','censored'):
            raise ValueError('Unknown plan_id or status; competing events are not supported.')
        i = lookup[r['plan_id']]
        t = float(r['followup_years'])
        if not np.isfinite(t) or t<=0:
            raise ValueError('Follow-up from issue must be positive and finite.')
        E[i] += np.clip(t-YEARS,0,1)
        if t<=5 and r['status']=='lapse':
            D[i,int(np.ceil(t))-1] += 1
    if not seen:
        raise ValueError('No observed policy histories. Premium schedules cannot identify lapse.')
    return E,D


def fit(E,D,seed=3150,draws=6000):
    """Return posterior draws of plan x policy-year hazards, in inverse years."""
    rng=np.random.default_rng(seed)
    # One shared gamma rate b per tenure band. Integrate its 1D posterior on log b.
    b = np.geomspace(.01,1e5,1300)[:,None]
    h=np.empty((draws,*E.shape))
    for t in YEARS:
        e,d=E[:,t],D[:,t]
        # b ~ Gamma(5,rate=.12); Jacobian db/dlog b = b.
        lp = 5*np.log(b[:,0])-.12*b[:,0]
        lp += (SHAPE*np.log(b)-(SHAPE+d)*np.log(b+e)).sum(axis=1)
        w=np.exp(lp-logsumexp(lp))
        if w[0]+w[-1]>1e-8:
            raise ValueError('Shared-rate posterior outside numerical grid; review model priors.')
        bs=rng.choice(b[:,0],size=draws,p=w)
        h[:,:,t]=rng.gamma(SHAPE+d,1/(bs[:,None]+e))
    return h


def summaries(h,E,D):
    survival=np.exp(-np.cumsum(h,axis=2))
    cond=-np.expm1(-h)
    # Quantiles of survival draws, not products of independently summarised hazards.
    qs=lambda x: np.moveaxis(np.quantile(x,[.05,.5,.95],axis=0),0,-1).round(6)
    sq,cq=qs(survival),qs(cond)
    return [dict(exposure=E[i].round(2).tolist(),lapses=D[i].tolist(),
                 survival=sq[i].tolist(),conditional=cq[i].tolist()) for i in range(len(E))]


def demo(ids):
    rng=np.random.default_rng(20261205)
    ids=sorted(ids)
    # Fabricated values, independent of tariffs, company names and client profiles.
    base=np.array([.14,.11,.085,.075,.07])
    truth=rng.gamma(3,base/3,size=(len(ids),5))
    histories=[]
    counts=rng.integers(30,180,len(ids)); counts[0]=10;counts[1]=350
    for i,id_ in enumerate(ids):
        for n in range(counts[i]):
            waits=rng.exponential(1/truth[i])
            events=np.flatnonzero(waits<=1)
            lapse=events[0]+waits[events[0]] if events.size else np.inf
            censor=min(5,rng.uniform(.1,7))
            histories.append(dict(policy_id=f'sim-{i}-{n}',plan_id=id_,
                                  followup_years=min(censor,lapse),
                                  status='lapse' if lapse<=censor else 'censored'))
    E,D=aggregate(histories,ids)
    result=summaries(fit(E,D),E,D)
    actual=np.exp(-np.cumsum(truth,axis=1))
    est=np.array([p['survival'] for p in result])
    return dict(kind='synthetic',policies=len(histories),plans=len(ids),
                recovery_mae_pp=round(float(np.abs(est[:,:,1]-actual).mean()*100),2),
                recovery_coverage=round(float(np.mean((est[:,:,0]<=actual)&(actual<=est[:,:,2]))*100),1),
                examples=[dict(n=int(counts[i]),**result[i]) for i in (0,1)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--csv',type=Path,help='Private inception-cohort CSV, processed locally')
    group.add_argument('--demo',action='store_true',help='Run the synthetic recovery experiment')
    args=parser.parse_args()
    ids=[p['id'] for p in json.loads((ROOT/'web/rates.json').read_text())['plans']]
    if args.demo:
        out=demo(ids)
    else:
        with args.csv.open(newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            if not {'policy_id','plan_id','followup_years','status'}<=set(reader.fieldnames or []):
                parser.error('Required: policy_id, plan_id, followup_years, status.')
            try: E,D=aggregate(reader,ids)
            except (TypeError,ValueError,AttributeError) as err: parser.error(str(err))
        out=dict(kind='user-supplied; not independently validated',
                 quantiles=[.05,.5,.95],years=[1,2,3,4,5],
                 plans={id_:r for id_,r,e in zip(ids,summaries(fit(E,D),E,D),E) if e.sum()>0})
    json.dump(out,sys.stdout,allow_nan=False); print()


if __name__=='__main__':
    main()
