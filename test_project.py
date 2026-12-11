import hashlib
import json
import unittest
import zipfile

import numpy as np

from build import ROOT, AGES, CODES, TEST, VALID, build, spline


class PriceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build(write=False)

    def test_pinned_sources(self):
        for file, digest in [('plan-premium.zip','7ed5ede465cdb3ed2f2e69f3335852eb79bfd203f5167bad7ab5d6d6e0720b07'),
                             ('standard-plans.csv','9833dc3c27e60f48400124b0466b510cc9992a68529c9286d31e7564c9912e80')]:
            self.assertEqual(hashlib.sha256((ROOT/'data'/file).read_bytes()).hexdigest(),digest)

    def test_all_lookup_cells(self):
        with zipfile.ZipFile(ROOT/'data/plan-premium.zip') as z:
            source={r['certification-no']:r for r in json.loads(z.read('plan-premium.json'))['certified-plans']}
        self.assertEqual(26,len(self.data['plans']))
        for p in self.data['plans']:
            for k in CODES:
                self.assertEqual(p['rates'][k],[source[p['id']]['premium'][k][str(a)] for a in AGES])
                self.assertTrue(all(v>0 for v in p['fitted'][k]))

    def test_independent_bowtie_pdf(self):
        # Monthly HKD transcribed from the bilingual schedule linked in README.
        p=next(p for p in self.data['plans'] if p['id']=='S00023-01-000-03')
        for a,row in [(25,[121,141,145,167]),(35,[164,189,205,239]),(45,[246,286,292,345])]:
            for k,v in zip(('SMN','SMY','SFN','SFY'),row):
                self.assertEqual(p['rates'][k][a-18],12*v)

    def test_holdout(self):
        self.assertFalse((TEST & VALID).any())
        self.assertEqual(936,self.data['tests'])
        self.assertEqual(3,self.data['spacing'])
        self.assertAlmostEqual(self.data['metrics']['linear']['mae'],116.67)
        self.assertAlmostEqual(self.data['metrics']['spline']['mae'],120.71)

    def test_committed_rates_fresh(self):
        committed=json.loads((ROOT/'web/rates.json').read_text())
        self.assertEqual(json.loads(json.dumps(self.data)),committed)

    def test_every_curve_covers_age_grid(self):
        for p in self.data['plans']:
            for k in CODES:
                self.assertEqual(len(p['rates'][k]),len(AGES))
                self.assertEqual(len(p['fitted'][k]),len(AGES))

    def test_spline_rejects_nonpositive(self):
        y=np.full(len(AGES),100.0)
        y[5]=0.0
        with self.assertRaises(ValueError):
            spline(y,np.ones(len(AGES),dtype=bool),3)


if __name__=='__main__':
    unittest.main()
