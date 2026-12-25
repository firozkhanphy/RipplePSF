import unittest
import numpy as np
from scipy.special import jv
from ripplepsf import propagate, ripple


class TestPSF(unittest.TestCase):
    def test_energy(self):
        for n in (31, 32):
            for pad in (1, 3):
                r = propagate(ripple(5, n=n), .25, pad=pad)
                self.assertAlmostEqual(r.power.sum(), 1)
                self.assertAlmostEqual(r.reference.sum(), 1)
                self.assertAlmostEqual(r.rms_nm, 5)

    def test_piston(self):
        r = propagate(np.full((32, 32), 102.3), .25)
        np.testing.assert_allclose(r.power, r.reference, atol=1e-15)
        self.assertAlmostEqual(r.on_axis_ratio, 1.)

    def test_grating_orders(self):
        # A periodic square aperture sampled at integer cycles has isolated orders.
        h = 70*np.sin(2*np.pi*3*np.arange(128)/128)[None, :]*np.ones((128, 1))
        r = propagate(h, .25, amplitude=np.ones_like(h), pad=1)
        for k in range(-4, 5):
            self.assertAlmostEqual(r.power[64, 64+3*k], jv(k, 4*np.pi*70/1064)**2, places=13)

    def test_tilt(self):
        h = np.tile(np.arange(32)*1064/64, (32, 1))
        r = propagate(h, 1, pad=1)
        self.assertAlmostEqual(r.angle_urad[r.power[16].argmax()], 1064/32)
        corrected = propagate(h, 1, remove_tilt=True)
        self.assertAlmostEqual(corrected.rms_nm, 0)
        self.assertAlmostEqual(corrected.on_axis_ratio, 1)

    def test_orientation(self):
        a = propagate(ripple(16), .25)
        b = propagate(ripple(16, angle_deg=90), .25)
        np.testing.assert_allclose(a.power, b.power.T, atol=1e-15)

    def test_convergence(self):
        a, b = [propagate(ripple(16), .25, pad=k).detector(532, 0, 40)
                for k in (4, 8)]
        self.assertLess(abs(a["fraction"]/b["fraction"]-1), .02)

    def test_invalid(self):
        h = np.zeros((12, 12))
        h[0, 0] = np.nan  # Outside the default pupil.
        r = propagate(h, 1)
        with self.assertRaises(ValueError):
            r.detector(530, 0, 20)
        h[6, 6] = np.nan
        with self.assertRaises(ValueError):
            propagate(h, 1)
        with self.assertRaises(ValueError):
            propagate(h, 1, amplitude=np.zeros_like(h))

    def test_detector(self):
        s, t = [propagate(ripple(k), .25).detector(532, 0, 40) for k in [4, 16]]
        self.assertGreater(t["fraction"]/s["fraction"], 20)

    def test_partial_pixels(self):
        r = propagate(ripple(4), .25)
        det = r.detector(530.2, 1.7, 40)
        area = np.pi*(40/(r.angle_urad[1]-r.angle_urad[0]))**2
        self.assertLess(abs(det["effective_pixels"]/area-1), .001)
