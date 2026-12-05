import unittest
import numpy as np
from lapse import aggregate, fit, summaries


def row(key,t,status='censored',plan='a'):
    return dict(policy_id=key,followup_years=t,status=status,plan_id=plan)


class LapseTests(unittest.TestCase):
    def test_followup_boundaries_and_censoring(self):
        E,D=aggregate([row('1',1,'lapse'),row('2',2.4),row('3',6,'lapse'),
                       row('4',5,'lapse'),row('5',1.25,'lapse','b')],['a','b'])
        np.testing.assert_allclose(E,[[4,3,2.4,2,2],[1,.25,0,0,0]])
        np.testing.assert_array_equal(D,[[1,0,0,0,1],[0,1,0,0,0]])

    def test_reject_invalid_histories(self):
        for rows in [[],[row('x',0)],[row('x',float('nan'))],[row('x',1,'death')],
                     [row('x',1,plan='bad')],[row('x',1),row('x',1)]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                aggregate(rows,['a'])

    def test_borrowing_and_survival(self):
        # A plan with no follow-up must respond to its peers, not get a zero hazard.
        E=np.full((10,5),100.);E[-1]=0
        D=np.full((10,5),5);D[-1]=0
        lo=fit(E,D,draws=1500);hi=fit(E,D*4,draws=1500)
        self.assertGreater(np.mean(hi[:,-1,:]),np.mean(lo[:,-1,:]))
        for p in summaries(lo,E,D):
            s=np.array(p['survival']);q=np.array(p['conditional'])
            self.assertTrue(((0<=s)&(s<=1)).all())
            self.assertTrue((np.diff(s,axis=0)<=0).all())
            self.assertTrue((np.diff(s,axis=1)>=0).all())
            np.testing.assert_allclose(s[0,1]+q[0,1],1,atol=2e-6)
