"""Check the near-terminal route, photon reservoirs, data splits and periodic shell convention."""
from unittest.mock import patch
import unittest
import numpy as np
from research.pc_analytic_emulator.multifidelity import run_trajectory_series as series
from research.pc_analytic_emulator.multifidelity.assess_series import shell_spectrum


class TerminalTests(unittest.TestCase):
    def test_an_overlapping_box_can_retain_neutral_cells(self):
        cap=np.ones((4,4,4));src=2.*cap
        hi=cap.copy();hi[1,1,1]=.25
        inputs=dict(source=src,capacity=cap,native_es_xHI=np.zeros_like(cap))
        reserve=float(src.sum()-hi.sum())
        audit=dict(absorbed=hi.sum(),photon_total=src.sum(),atom_total=cap.sum())
        exact=dict(xHI=1.-hi,xHII=hi,unabsorbed=reserve,audit=audit)
        m=dict(schema='native128-b8-b16-mlp-1',doses=[8,16],target_doses=32)
        with patch.object(series,'finite',return_value=exact) as engine:
            out,detail=series.infer(m,inputs,{},6.,3)
        engine.assert_called_once_with(inputs,6.,32,3)
        self.assertEqual(detail['target_solver_calls'],1)
        self.assertEqual(np.count_nonzero(out['xHI']),1)
        self.assertEqual(out['xHI'][1,1,1],.75)
        self.assertEqual(out['predicted_unabsorbed_photons'],reserve)

    def test_earlier_partially_neutral_output_reuses_frozen_baseline(self):
        cap=np.ones((3,3,3));base=dict(xHI=np.full_like(cap,.6))
        inputs=dict(capacity=cap,source=.5*cap,native_es_xHI=base['xHI'])
        model=dict(schema='native128-b8-b16-mlp-1',doses=[8,16],target_doses=32)
        with patch.object(series,'finite',side_effect=AssertionError('Unexpected finite call')):
            fields,detail=series.infer(model,inputs,base,8.,1)
        self.assertIs(fields,base)
        self.assertEqual(detail['target_solver_calls'],0)

    def test_zero_spectrum_remains_exactly_zero_in_all_bands(self):
        cap=np.ones((128,128,128))
        modes,k,p=shell_spectrum(np.zeros_like(cap),cap,256.)
        self.assertEqual(len(p),66)
        self.assertTrue(np.all(p==0.))
        self.assertTrue(np.all(modes>0))
        self.assertTrue(np.all(k>0))


if __name__=='__main__':
    unittest.main()
