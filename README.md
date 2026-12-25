# RipplePSF

**Can two mirrors with the same RMS surface error illuminate a sensitive detector very differently?** RipplePSF converts a sampled mirror height map into a coherent far-field intensity pattern and measures the light in a circular detector relative to a flat mirror.

Created by **Firoz Khan** with development assistance from OpenAI Codex. Python 3.10+ · MIT · Version 0.1.0

![Two equal-RMS mirror ripples send different amounts of power into the off-axis detector.](benchmark.png)

## A detector that sees one ripple order

Two synthetic 32 mm mirrors have 5 nm RMS sinusoidal surface error. The wavelength is 1064 nm. A detector of angular radius 40 µrad sits at (532, 0) µrad. Its centre coincides with the positive first diffraction order for 16 cycles across the pupil, since 16 × 1064 nm / 32 mm = 532 µrad. Four cycles place the order near 133 µrad.

| Surface | Normalized on-axis intensity | Detector power, 4× padding | Detector power, 8× padding |
| --- | ---: | ---: | ---: |
| Flat | 1 | 35.94 ppm | 35.92 ppm |
| 4 cycles | 0.99652 | 38.40 ppm | 38.36 ppm |
| 16 cycles | 0.99652 | 1,381.56 ppm | 1,381.86 ppm |

The on-axis metric barely changes, but the detector collects **about 36 times more power** in the 16-cycle example. This ratio depends on detector placement, pupil shape and ripple orientation.

## Run the benchmark

```sh
python -m pip install ".[plot]"
ripplepsf --demo
ripplepsf --demo --pad 8
python benchmark.py
python -m unittest -v
```

## Apply to metrology data

Export a square CSV of **surface heights in nanometres**, with no header and equal x and y sample pitch. Confirm whether the interferometer reports surface height or reflected wavefront error. At normal incidence the latter is twice the surface height. Correct the sign to match your optical coordinate convention. Columns increase along +x and rows along +y.

```sh
ripplepsf --csv mirror.csv --pitch 0.25 --diameter 32 --wavelength 1064 --detector 532 0 40 --pad 4
```

Pitch and diameter are in mm. Detector arguments are x, y and radius in µrad. For a focal plane at focal length f, divide the linear coordinates and detector radius by f in matching units and multiply by a million. Blank or nonfinite measurements inside the pupil must be resolved before use. The default pupil is an inscribed disk. Use `--remove-tilt` only if a real alignment step compensates the measured tilt.

```python
import numpy as np
from ripplepsf import propagate, ripple

height = ripple(16, angle_deg=30)
np.savetxt("mirror.csv", height, delimiter=",")
psf = propagate(height, pitch_mm=.25, wavelength_nm=1064, pad=4)
print(psf.detector(532, 0, 40))
print(psf.detector(532*np.cos(np.pi/6), 532*np.sin(np.pi/6), 40))
```

Supply `amplitude=` to replace the disk with a real, nonnegative field map, for example the square root of the measured intensity including any obscurations. The height RMS and optional plane fit use intensity weights. The on-axis ratio uses the same pupil with a flat phase as its reference.

## Physics and checks

The scalar pupil field is **A exp(i 4πh/λ)** for reflection at normal incidence. A padded 2D Fourier transform gives the Fraunhofer field. Squared magnitudes are normalized by the padded pixel count and summed input intensity, so the array sums to unity. Each output bin contains a power fraction. The angular grid step in µrad is wavelength in nm divided by padded width in mm.

The detector integrates whole pixels and weights boundary pixels by area using a 32 × 32 subgrid. `fraction` and `flat_fraction` are normalized to the reflected power. `excess` is their signed difference and can be negative because fields interfere. Multiply the fraction by total reflected watts to obtain watts at the detector within this model.

Check convergence by varying padding and repeating with finer physical sampling. Padding interpolates the angular pattern and cannot recover missing surface frequencies. Keep the detector inside the sampled field, check that the surface phase is resolved and avoid interpreting features near Nyquist without a convergence study. FFT memory grows quadratically with padded width.

Tests include Parseval normalization, piston invariance, known tilt, a 90° rotation, detector area, grid refinement and diffraction orders of a sinusoidal phase grating against squared Bessel coefficients. The calculation assumes scalar, coherent, paraxial far-field propagation. It excludes vector polarization, oblique projection, multiple surfaces, unresolved microroughness and extended-source averaging.

See [diffraction gratings and order angles](https://www.rp-photonics.com/diffraction_gratings.html) and [mid-spatial-frequency errors in optical tolerancing](https://opg.optica.org/ao/abstract.cfm?uri=ao-49-25-4825).
