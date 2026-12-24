"""Offline unit tests for 2-stage LR-ASD + LASER cascade in active_cast.py."""
import unittest
import numpy as np
import active_cast as av
import director
import laser_runner


class TestLaserCascade(unittest.TestCase):
    def test_select_laser_indices_rules(self):
        # Single long clearly speaking track (+4.0) -> skip Stage 2 LASER!
        self.assertEqual(av.select_laser_indices([dict(lr_score=4.0)], dur_sec=2.5, asd_mode='cascade'), set())
        # Single long clearly silent track (-4.0) -> skip Stage 2 LASER!
        self.assertEqual(av.select_laser_indices([dict(lr_score=-4.0)], dur_sec=2.5, asd_mode='cascade'), set())
        # Borderline track (+0.4) -> MUST trigger Stage 2 LASER!
        self.assertEqual(av.select_laser_indices([dict(lr_score=0.4)], dur_sec=2.5, asd_mode='cascade'), {0})
        # Short line (<=1.2s) with non-dead score (-0.9) -> MUST trigger Stage 2 LASER!
        self.assertEqual(av.select_laser_indices([dict(lr_score=-0.9)], dur_sec=0.8, asd_mode='cascade'), {0})
        # Multi-face shot: top-2 alive faces triggered, dead 3rd face (-5.0) skipped!
        items = [dict(lr_score=2.8), dict(lr_score=2.3), dict(lr_score=-5.0)]
        self.assertEqual(av.select_laser_indices(items, dur_sec=2.5, asd_mode='cascade'), {0, 1})
        # asd_mode='lr' never triggers LASER
        self.assertEqual(av.select_laser_indices(items, dur_sec=0.5, asd_mode='lr'), set())
        # asd_mode='laser' triggers all tracks
        self.assertEqual(av.select_laser_indices(items, dur_sec=2.5, asd_mode='laser'), {0, 1, 2})

    def test_fuse_and_disagree_blocks_strong_active(self):
        lr = np.array([1.8, 1.9, 1.7], dtype=np.float32)
        la_agree = np.array([2.2, 2.0, 2.4], dtype=np.float32)
        ok = av.fuse_cascade_track(lr, la_agree, asd_mode='cascade')
        self.assertFalse(ok['asd_disagree'])
        self.assertEqual(ok['cascade_stage'], 'lr+laser')
        self.assertIsNotNone(av.choose([dict(ok, coverage=0.8)]))

        # Strong disagreement: LR says speaking (+1.8), LASER says silent (-1.4) -> blocked from active!
        la_oppose = np.array([-1.4, -1.5, -1.3], dtype=np.float32)
        bad = av.fuse_cascade_track(lr, la_oppose, asd_mode='cascade')
        self.assertTrue(bad['asd_disagree'])
        self.assertIsNone(av.choose([dict(bad, coverage=0.8)]))

        # Also verify fuse() surfaces ASD_DISAGREE flag and director.LABELS contains it
        rows = {'1': dict(speaker='s0', start=1.0, end=2.0, active=False, candidates=[bad], flags=[], links=[])}
        av.fuse(rows, {}, {})
        self.assertIn('ASD_DISAGREE', rows['1']['flags'])
        self.assertIn('ASD_DISAGREE', director.LABELS)

    def test_laser_runner_real_cpu_inference(self):
        self.assertTrue(laser_runner.available())
        scorer = laser_runner.LaserScorer()
        mf = np.zeros((40, 13), dtype=np.float32)
        gray = np.full((10, 112, 112), 110.0, dtype=np.float32)
        out = scorer.predict(mf, gray)
        self.assertEqual(out.shape, (10,))
        self.assertTrue(np.isfinite(out).all())


if __name__ == '__main__':
    unittest.main()
