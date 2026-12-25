"""Coherent diffraction from sampled reflective surface maps at normal incidence."""
import argparse
from dataclasses import dataclass
import json

import numpy as np


@dataclass(frozen=True)
class Pattern:
    angle_urad: np.ndarray
    power: np.ndarray
    reference: np.ndarray
    rms_nm: float
    on_axis_ratio: float

    def detector(self, x, y, radius):
        """Integrate fractional pixel areas inside a circular detector in microradians."""
        q = self.angle_urad
        if not np.isfinite([x, y, radius]).all() or radius <= 0:
            raise ValueError("Use finite detector coordinates and a positive radius")
        step = q[1]-q[0]
        if (min(x, y)-radius < q[0]-step/2 or max(x, y)+radius > q[-1]+step/2):
            raise ValueError("Detector extends outside the sampled angular range")
        if radius < step:
            raise ValueError("Detector radius below pixel spacing. Increase padding")
        # Supersample only boundary cells. Treat the spectral density as
        # constant within each Fourier bin, and weight by the covered area.
        dx, dy = q-x, q-y
        dist = np.hypot(dx[None, :], dy[:, None])
        border = step/np.sqrt(2)
        area = (dist < radius-border).astype(float)
        j, i = np.nonzero(np.abs(dist-radius) <= border)
        offsets = ((np.arange(32)+.5)/32-.5)*step
        for offset in offsets:
            rows = (dy[j]+offset)**2
            inside = rows[:, None]+(dx[i, None]+offsets)**2 <= radius**2
            area[j, i] += inside.mean(axis=1)/32
        actual = float(np.sum(self.power*area))
        ideal = float(np.sum(self.reference*area))
        return dict(fraction=actual, flat_fraction=ideal, excess=actual-ideal,
                    effective_pixels=float(area.sum()))


def propagate(height_nm, pitch_mm, wavelength_nm=1064., *, diameter_mm=None,
              pad=4, amplitude=None, remove_tilt=False):
    """Return a normalized Fraunhofer pattern. The default pupil is an inscribed disk.

    A real nonnegative field amplitude map replaces the disk if supplied.
    Increasing row and column indices correspond to positive y and x.
    """
    h = np.asarray(height_nm, float)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or len(h) < 4:
        raise ValueError("Height map must be square with at least four samples per side")
    if not (np.isfinite([pitch_mm, wavelength_nm]).all() and pitch_mm > 0
            and wavelength_nm > 0 and isinstance(pad, (int, np.integer)) and pad >= 1):
        raise ValueError("Check positive sample pitch, wavelength and integer padding")
    n = len(h)
    length = n*pitch_mm
    pos = (np.arange(n)-(n-1)/2)*pitch_mm
    if amplitude is None:
        d = length if diameter_mm is None else diameter_mm
        if not 0 < d <= length:
            raise ValueError("Pupil diameter must fit on the sampled surface")
        a = ((pos[None, :]**2+pos[:, None]**2) <= (d/2)**2).astype(float)
    else:
        if diameter_mm is not None:
            raise ValueError("Choose either an amplitude map or a disk")
        a = np.asarray(amplitude, float)
    if a.shape != h.shape or not np.isfinite(a).all() or np.any(a < 0) or not np.any(a > 0):
        raise ValueError("Expected finite nonnegative field amplitudes with positive support")
    use = a > 0
    if not np.isfinite(h[use]).all():
        raise ValueError("Missing or nonfinite height inside the pupil")
    a = a/a.max()
    h = np.where(use, h, 0.)
    h = h - np.average(h, weights=a*a)
    if remove_tilt:
        j, i = np.nonzero(use)
        X = np.column_stack((np.ones(len(j)), pos[i], pos[j]))
        params, _, rank, _ = np.linalg.lstsq(X*a[use, None], h[use]*a[use], rcond=None)
        if rank < 3:
            raise ValueError("Insufficient independent samples for plane fit")
        h[use] -= X @ params
    rms = np.sqrt(np.average(h*h, weights=a*a))
    m = n*pad
    phase = 4*np.pi*h/wavelength_nm
    field = a*np.exp(1j*phase)
    norm = m*m*np.sum(a*a)

    def spectrum(u):
        return np.abs(np.fft.fftshift(np.fft.fft2(u, s=(m, m))))**2/norm

    # wavelength in nm times spatial frequency in cycles/mm gives microradians.
    q = np.fft.fftshift(np.fft.fftfreq(m, d=pitch_mm))*wavelength_nm
    ratio = abs(field.sum()/a.sum())**2
    return Pattern(q, spectrum(field), spectrum(a), float(rms), float(ratio))


def ripple(cycles, *, n=128, rms_nm=5., angle_deg=0.):
    """Synthetic sinusoid with specified RMS over the default circular pupil."""
    if not 0 < cycles < n/2 or not 0 <= rms_nm < np.inf or not np.isfinite(angle_deg):
        raise ValueError("Check spatial frequency, orientation and RMS")
    x = (np.arange(n)-(n-1)/2)/n
    alpha = np.radians(angle_deg)
    phase = x[None, :]*np.cos(alpha)+x[:, None]*np.sin(alpha)
    h = np.sin(2*np.pi*cycles*phase)
    disk = x[:, None]**2+x[None, :]**2 <= .25
    return h*rms_nm/h[disk].std()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Compare 4 and 16 cycles across 32 mm")
    source.add_argument("--csv", help="Square height map, nm, no header")
    p.add_argument("--pitch", type=float, help="Sampling pitch in mm. Required with CSV")
    p.add_argument("--diameter", type=float, help="Circular pupil diameter in mm")
    p.add_argument("--wavelength", type=float, default=1064., help="Wavelength in nm")
    p.add_argument("--pad", type=int, default=4)
    p.add_argument("--remove-tilt", action="store_true")
    p.add_argument("--detector", type=float, nargs=3, default=(532, 0, 40),
                   metavar=("X_URAD", "Y_URAD", "R_URAD"))
    a = p.parse_args()
    if a.csv and a.pitch is None:
        p.error("--csv requires --pitch")
    if a.demo and (a.pitch is not None or a.diameter is not None):
        p.error("Demo fixes pitch and diameter")
    try:
        cases = ([(str(c)+" cycles", ripple(c), .25) for c in (4, 16)] if a.demo else
                 [("map", np.loadtxt(a.csv, delimiter=","), a.pitch)])
        rows = []
        for label, h, pitch in cases:
            r = propagate(h, pitch, a.wavelength, pad=a.pad, diameter_mm=a.diameter,
                          remove_tilt=a.remove_tilt)
            rows.append(dict(case=label, rms_nm=r.rms_nm, on_axis_ratio=r.on_axis_ratio,
                             grid_urad=float(r.angle_urad[1]-r.angle_urad[0]),
                             detector_urad=a.detector, **r.detector(*a.detector)))
        print(json.dumps(rows, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
