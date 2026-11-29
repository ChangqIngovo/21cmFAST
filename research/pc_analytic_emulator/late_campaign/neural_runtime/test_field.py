import json
import unittest

import numpy as np

from . import field


class FieldNetworkTest(unittest.TestCase):
    def test_hidden_gradients(self):
        rng = np.random.default_rng(40)
        w = field._initialize(rng)
        x = rng.normal(size=(8, field._WIDTHS[0])).astype('float32')
        g = rng.normal(size=8)
        _, cache = field._forward(w,x)
        grad = field._backward(w,cache,g)
        for j in (0,2,4):
            k = np.unravel_index(np.abs(grad[j]).argmax(),grad[j].shape)
            old = w[j][k]
            def objective(delta):
                w[j][k] = old+delta
                return g @ field._forward(w,x)[0]
            numeric = (objective(.001)-objective(-.001))/.002
            w[j][k] = old
            self.assertAlmostEqual(float(grad[j][k]), numeric, delta=1.e-5)

    def test_learned_dose(self):
        rng = np.random.default_rng(72)
        design = rng.normal(size=(300,4)).astype(np.float32)
        gains = np.array([.02,-.012,.010,.004])
        front = rng.uniform(-.1,1.1,len(design))
        upper = np.full_like(front,.9)
        y = np.clip(front+design@gains,0.,upper)
        actual = field._fit_dose([(design,front,upper,y,np.ones_like(front))])
        np.testing.assert_allclose(actual,gains,rtol=1.e-6,atol=1.e-8)

    def test_learning_bounds_and_zero_source(self):
        rng = np.random.default_rng(4)
        cap = rng.uniform(.8,1.2,size=(8,)*3)
        s = np.zeros_like(cap)
        s[::2,::2,::2] = 7.
        native = np.clip(1.-s/cap,0,1)
        upper = native.copy()
        inputs = native,s,cap,7.,upper
        encoded = field._encode(*inputs,256.)
        target = np.clip(encoded[1]+.2*encoded[2],0.,upper.ravel()).reshape(cap.shape)
        model = field.fit([(*inputs,target)],epochs=18,spectral_epochs=1,samples_per_snapshot=512)
        initial = field._initialize(np.random.default_rng(model['seed']))
        self.assertEqual(model['trainable_parameters'],4+sum(p.size for p in initial))
        self.assertGreater(np.max(abs(np.asarray(model['params'][0])-initial[0])),1.e-4)
        self.assertLess(model['spatial_loss'][-1],model['spatial_loss'][0])
        self.assertTrue(np.isfinite(model['full_box_loss']).all())
        pred=field.predict(json.loads(json.dumps(model)),*inputs)
        self.assertTrue(np.all((pred>=0.) & (pred<=upper)))
        shifted=tuple(np.roll(v,1,axis=0) if np.ndim(v) else v for v in inputs)
        np.testing.assert_allclose(field.predict(model,*shifted),np.roll(pred,1,axis=0),atol=2e-6)
        np.testing.assert_array_equal(field.predict(model,np.ones_like(cap),0.*s,cap,7.,np.ones_like(cap)),
                                      np.ones_like(cap))
        with self.assertRaises(ValueError):
            field.predict(model,*inputs,box_len=100.)
