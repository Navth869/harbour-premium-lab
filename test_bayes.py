import copy
import unittest
import numpy as np
from bayes import experiment, predictive, summarise
from build import AGES, CODES, ROOT
import json


class HierarchyTests(unittest.TestCase):
    def test_exact_conditioning_and_borrowing(self):
        rng = np.random.default_rng(42)
        peers = rng.normal(8, .15, (12,1)) + rng.normal(0,.01,(12,len(AGES)))
        post = predictive(peers,AGES)
        base = summarise(post)
        anchor = np.array([7,22,37])
        known = post[0][anchor]+.1
        adapted = summarise(post,anchor,known)
        np.testing.assert_allclose(adapted[:,anchor],np.tile(np.exp(known),(3,1)))
        self.assertGreater(adapted[0,17],base[0,17])
        self.assertLess(adapted[2,17]-adapted[1,17],base[2,17]-base[1,17])
        self.assertTrue(np.all(adapted[1]<=adapted[0]))
        self.assertTrue(np.all(adapted[0]<=adapted[2]))

    def test_holdout_and_duplicate_isolation(self):
        data=json.loads((ROOT/'web/rates.json').read_text())
        plans=copy.deepcopy(data['plans'][:4])
        plans.append(copy.deepcopy(plans[0]))
        result=experiment(plans,AGES,CODES)
        self.assertEqual(result['families'],4)
        self.assertEqual(result['cells'],4*4*44)
        a=plans[0]['bayes']
        for p in (plans[0],plans[-1]):
            p['rates']['SFN'][17]*=2  # non-anchor target; predictions must be unchanged
        experiment(plans,AGES,CODES)
        self.assertEqual(a,plans[0]['bayes'])
        self.assertEqual(a,plans[-1]['bayes'])
        self.assertEqual(data['bayes']['families'],24)
        self.assertEqual(data['bayes']['cells'],4224)
