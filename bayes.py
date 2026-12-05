"""Conjugate hierarchical age-curve model; an observation is one whole plan curve."""
import numpy as np
from scipy.stats import t

ANCHORS = np.array([25, 40, 55])


def predictive(peers, ages):
    """Student-t predictive (location, scale matrix, df) for a new plan, log HKD."""
    n, d = peers.shape
    # Prespecified smooth covariance with a diagonal component for tariff discontinuities.
    prior_cov = 0.30**2 * np.exp(-abs(ages[:, None]-ages)/10) + 0.05**2*np.eye(d)
    m0 = np.log(3500) + .035*(ages-35)
    k0, nu0 = .1, d+3
    k = k0+n
    mean = peers.mean(axis=0)
    centered = peers-mean
    delta = mean-m0
    psi = ((nu0-d-1)*prior_cov + centered.T@centered +
           (k0*n/k)*np.outer(delta,delta))
    df = nu0+n-d+1
    return (k0*m0+n*mean)/k, psi*(k+1)/(k*df), df


def summarise(posterior, indices=(), observed=()):
    loc, scale, df = posterior
    var = np.diag(scale)
    if len(indices):
        anchors = np.asarray(indices)
        cross = scale[:, anchors]
        sub = cross[anchors]
        gain = np.linalg.solve(sub, cross.T).T
        err = np.asarray(observed)-loc[anchors]
        loc = loc+gain@err
        var = ((df+err@np.linalg.solve(sub,err))/(df+len(anchors)) *
               (var-np.sum(gain*cross, axis=1)))
        df += len(anchors)
        loc[anchors] = observed
        var[anchors] = 0
    half = t.ppf(.95, df)*np.sqrt(np.maximum(var,0))
    return np.exp([loc,loc-half,loc+half])


def experiment(plans, ages, codes):
    # Identical schedules get one training vote and are always withheld together.
    families = {}
    for p in plans:
        arr = np.array([p['rates'][c] for c in codes],dtype=float)
        families.setdefault(arr.tobytes(), []).append(p)
    groups = list(families.values())
    Y = np.array([[g[0]['rates'][c] for c in codes] for g in groups])
    anchor = np.flatnonzero(np.isin(ages, ANCHORS))
    score = ~np.isin(ages, ANCHORS)
    rows = {m:[] for m in ['zero','three','peer','interpolation','scaledPeer']}
    hits = {m:[] for m in ['zero','three']}
    for i,group in enumerate(groups):
        artifact = {}
        for j,c in enumerate(codes):
            y = Y[i,j]
            peers = np.delete(Y[:,j],i,axis=0)
            post = predictive(np.log(peers), ages)
            known = y[anchor]
            artifact[c] = {}
            for mode, interval in [('zero',summarise(post)),
                                   ('three',summarise(post,anchor,np.log(known)))]:
                med,lo,hi = interval
                rows[mode].extend((med-y)[score])
                hits[mode].extend(((lo<=y)&(y<=hi))[score])
                artifact[c][mode] = interval.round(2).tolist()
            peer = np.median(peers,axis=0)
            rows['peer'].extend((peer-y)[score])
            rows['interpolation'].extend((np.interp(ages,ANCHORS,known)-y)[score])
            rows['scaledPeer'].extend((peer*np.median(known/peer[anchor])-y)[score])
        for p in group:
            p['bayes'] = artifact
    return dict(families=len(groups), cells=len(rows['zero']), anchors=ANCHORS.tolist(),
                mae={k:round(float(np.mean(np.abs(v))),2) for k,v in rows.items()},
                coverage={k:round(float(np.mean(v))*100,2) for k,v in hits.items()})
