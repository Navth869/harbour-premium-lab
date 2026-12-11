"""Rebuild browser data and blocked-age validation from the pinned official files."""
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
from bayes import experiment
from lapse import demo

ROOT = Path(__file__).resolve().parent
AGES = np.arange(18, 65)
TEST = np.isin(AGES, [30, 31, 32, 45, 46, 47, 58, 59, 60])
VALID = np.isin(AGES, [23, 24, 25, 38, 39, 40, 52, 53, 54])
CODES = ('SFN', 'SFY', 'SMN', 'SMY')


def spline(y, use, spacing):
    # Gaussian-prior MAP on log premium. A fixed ridge penalty regularises slopes.
    if not np.all(np.isfinite(y[use])) or np.any(y[use] <= 0):
        raise ValueError('spline needs strictly positive, finite premiums')
    x = (AGES - 18) / 10
    X = np.column_stack([np.ones(len(x)), x] +
                        [np.maximum(AGES - k, 0) / 10 for k in range(18 + spacing, 64, spacing)])
    a = X[use]
    penalty = np.eye(X.shape[1]) * 0.005
    penalty[0, 0] = 0
    b = np.linalg.solve(a.T @ a + penalty, a.T @ np.log(y[use]))
    return np.exp(X @ b)


def build(write=True):
    with zipfile.ZipFile(ROOT / 'data/plan-premium.zip') as archive:
        rows = json.loads(archive.read('plan-premium.json'))['certified-plans']
    with (ROOT / 'data/standard-plans.csv').open(encoding='utf-8-sig', newline='') as f:
        catalog = {r['plan-info-certified-certification-no']: r for r in csv.DictReader(f)}
    plans, curves = [], []
    for r in rows:
        id_ = r['certification-no']
        c = catalog.get(id_)
        if not c or c['remarks-en'].strip() or r['currency'] != 'HKD' or r['age-counting-method'] != 'A':
            continue
        if any(not all(isinstance((r['premium'].get(k) or {}).get(str(a)), (int, float))
                       and r['premium'][k][str(a)] > 0 for a in AGES) for k in CODES):
            continue
        plan = dict(id=id_, name=c['plan-name-en'], company=c['company-name-en'], date=r['prem-date'],
                    doc='https://www.vhis.gov.hk'+c['plan-info-certified-premium-doc-url-en'], rates={}, fitted={})
        for k in CODES:
            y = np.array([r['premium'][k][str(a)] for a in AGES])
            curves.append((plan, k, y))
            plan['rates'][k] = y.tolist()
        plans.append(plan)
    ids = [p['id'] for p in plans]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes or not plans:
        raise ValueError(f'Duplicate or empty plan IDs: {dupes}')
    print('Included', len(plans), 'of', len(rows), 'source records')
    train = ~(VALID | TEST)
    options = {s: float(np.mean([np.abs(spline(y, train, s)[VALID]-y[VALID]).mean()
                                for _, _, y in curves])) for s in (3, 5, 8)}
    spacing = min(options, key=options.get)
    errors = {k: [] for k in ('spline', 'linear', 'median')}
    actual = []
    for p, k, y in curves:
        use = ~TEST
        for label, estimate in [('spline', spline(y, use, spacing)),
                                ('linear', np.interp(AGES, AGES[use], y[use])),
                                ('median', np.full(len(y), np.median(y[use])))]:
            errors[label].extend((estimate[TEST]-y[TEST]).tolist())
        actual.extend(y[TEST].tolist())
        p['fitted'][k] = spline(y, np.ones(len(y), dtype=bool), spacing).round(2).tolist()
    metrics = {}
    for k, err in errors.items():
        e = np.array(err)
        metrics[k] = dict(mae=round(float(np.abs(e).mean()),2), rmse=round(float(np.sqrt((e**2).mean())),2),
                          mape=round(float(np.mean(np.abs(e)/actual)*100),2))
    out = dict(plans=plans, tests=len(actual), cells=len(curves)*len(AGES), metrics=metrics, spacing=spacing,
               tuning={s:round(v,2) for s,v in options.items()})
    out['bayes'] = experiment(plans, AGES, CODES)
    out['lapseDemo'] = demo([p['id'] for p in plans])
    if write:
        (ROOT / 'web/rates.json').write_text(json.dumps(out, separators=(',',':'), allow_nan=False))
    print({k:v for k,v in out.items() if k not in ('plans','lapseDemo')}, 'plans:',len(plans))
    return out


if __name__ == '__main__':
    build()
