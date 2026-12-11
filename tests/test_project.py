import unittest
import numpy as np
import torch
from torch import nn
from src.activations import ACTIVATIONS, make_activation
from src.models.resnet import build_model
from src.metrics import GradientMeter
from src.data import make_stratified_split


class ResearchTests(unittest.TestCase):
    def test_split(self):
        for classes in (10, 100):
            labels = np.repeat(np.arange(classes), 50000//classes).tolist()
            tr, va = make_stratified_split(labels, classes, 5000//classes)
            self.assertEqual((len(tr), len(va)), (45000, 5000))
            self.assertEqual(len(set(tr) & set(va)), 0)
            np.testing.assert_array_equal(np.bincount(np.asarray(labels)[va]), 5000//classes)
            np.testing.assert_array_equal(tr, make_stratified_split(labels, classes, 5000//classes)[0])

    def test_gated_formulas(self):
        x = torch.tensor([-2., 0., 2.], requires_grad=True)
        for name, f, slope in [("gated_tanh", torch.tanh, .5),
                               ("gated_erf", torch.erf, 1/np.sqrt(np.pi))]:
            y = make_activation(name)(x)
            torch.testing.assert_close(y, torch.sigmoid(x)*f(x))
            g, = torch.autograd.grad(y.sum(), x)
            self.assertAlmostEqual(g[1].item(), slope, places=6)

    def test_models(self):
        torch.set_num_threads(1)
        for arch, expected in [("resnet20", 20), ("resnet56", 56)]:
            for classes in (10,100):
                reference = None
                for activation in ACTIVATIONS:
                    torch.manual_seed(42)
                    model = build_model(arch, classes, activation)
                    layers = sum(isinstance(m, (nn.Conv2d, nn.Linear)) for m in model.modules())
                    self.assertEqual(layers, expected)
                    self.assertEqual([len(s) for s in model.stages], [(expected-2)//6]*3)
                    if reference is None:
                        reference = {k: v.clone() for k,v in model.state_dict().items()}
                    for k,v in model.state_dict().items():
                        torch.testing.assert_close(v, reference[k])
                    out = model(torch.randn(2,3,32,32))
                    self.assertEqual(tuple(out.shape), (2,classes))
                    nn.CrossEntropyLoss()(out, torch.zeros(2, dtype=torch.long)).backward()
                    g = GradientMeter(model)
                    g.update()
                    self.assertEqual(len(g.result(1)), expected)
                    self.assertTrue(all(np.isfinite(r["frobenius"]) for r in g.result(1)))


if __name__ == "__main__":
    unittest.main()
