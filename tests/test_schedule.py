import unittest
from src.schedule import epoch_lr, gradient_batch_indices


class ScheduleTests(unittest.TestCase):
    def test_final_protocol(self):
        lrs = [epoch_lr(e, 100, .1, .00001, 5, .01) for e in range(1, 101)]
        self.assertAlmostEqual(lrs[0], .01)
        self.assertAlmostEqual(lrs[4], .1)
        self.assertAlmostEqual(lrs[-1], .00001)
        self.assertTrue(all(x < y for x,y in zip(lrs[:4], lrs[1:5])))
        self.assertTrue(all(x > y for x,y in zip(lrs[4:-1], lrs[5:])))

    def test_sampling(self):
        self.assertEqual(len(gradient_batch_indices(352, 5)), 5)
        self.assertEqual(gradient_batch_indices(352, 5), {0,87,175,263,351})
        self.assertEqual(gradient_batch_indices(2, 5), {0,1})


if __name__ == "__main__":
    unittest.main()
