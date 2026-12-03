import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location("island_report",Path(__file__).with_name("morphology.py"))
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class MorphologyTests(unittest.TestCase):
    def test_connected_across_faces_diagonals_stay_disjoint(self):
        x=np.zeros((5,)*3)
        for cell in ((0,0,0),(4,0,0),(4,4,0),(4,4,4),(2,2,2),(1,1,1)):
            x[cell]=.5
        ref=m.Islands(x,2.)
        self.assertEqual(len(ref.sizes)-1,3)
        self.assertEqual(ref.largest_size,4)
        self.assertEqual(ref.summary()["largest_component_cMpc3"],32.)
        y=x.copy()
        y[4,4,4]=.4999
        metrics=m.compare(ref,m.Islands(y,2.))
        self.assertAlmostEqual(metrics["largest_teacher_island_best_iou"],.75)
        self.assertAlmostEqual(metrics["mask_iou"],5/6)

    def test_full_lines_censored_and_empty_masks(self):
        n=5
        x=np.zeros((n,)*3)
        empty=m.Islands(x,2.)
        self.assertIsNone(m.compare(empty,empty)["mask_iou"])
        self.assertFalse(m.compare(empty,empty)["empty_mask_mismatch"])
        x[:,3,0]=.8
        line=m.Islands(x,2.)
        self.assertEqual(line.censored,1)
        self.assertEqual(line.hist[n],1)
        self.assertEqual(line.hist[1],2*n)
        self.assertTrue(m.compare(empty,line)["empty_mask_mismatch"])
        self.assertIsNone(m.compare(empty,line)["max_abs_chord_cdf_error"])
        self.assertEqual(m.compare(line,empty)["largest_teacher_island_best_iou"],0.)
        x=np.ones((n,)*3)
        full=m.Islands(x,2.)
        self.assertEqual(full.censored,3*n*n)
        self.assertEqual(full.summary()["median_chord_cMpc"],2*n)
        self.assertEqual(m.compare(full,full)["max_abs_chord_cdf_error"],0.)

    def test_chords_against_linewise_walk(self):
        n=7
        mask=np.random.default_rng(889).random((n,)*3)<.62
        hist,full=m.axis_chords(mask)
        expected=np.zeros(n+1,dtype=int)
        nfull=0
        for axis in range(3):
            for row in np.moveaxis(mask,axis,-1).reshape(-1,n):
                if row.all():
                    expected[n]+=1
                    nfull+=1
                else:
                    for start in range(n):
                        if not row[start] or row[start-1]:
                            continue
                        length=1
                        while row[(start+length)%n]:
                            length+=1
                        expected[length]+=1
        np.testing.assert_array_equal(hist,expected)
        self.assertEqual(nfull,full)


if __name__=="__main__":
    unittest.main()
