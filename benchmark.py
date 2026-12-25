"""Reproduce the README figure from synthetic inputs. Run from repository root."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ink, teal, orange, grey = "#122941", "#007669", "#ba4925", "#47617A"
plt.rcParams.update({"font.size":11, "text.color":ink, "axes.labelcolor":grey,
                     "xtick.color":grey, "ytick.color":grey, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.edgecolor":"#bac9d0"})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
fig.subplots_adjust(left=.085, right=.965, bottom=.16, top=.71, wspace=.30)
for ax in (a, b):
    ax.grid(axis="y", color="#E4EAED")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def save(title, caption):
    fig.text(.028, .895, title, weight="bold", fontsize=20)
    fig.text(.03, .817, caption, color=grey, fontsize=12)
    fig.savefig("benchmark.png", dpi=150)


from ripplepsf import propagate, ripple

for c, color in [(4, teal), (16, orange)]:
    pattern = propagate(ripple(c), .25)
    q = pattern.angle_urad
    ring = pattern.detector(532, 0, 40)
    label = f"{c} cycles"
    a.semilogy(q, pattern.power[len(q)//2], lw=1.6, color=color, label=label)
    v = ring["fraction"]*1e6
    b.bar(label, v, color=color, width=.56)
    b.text(label, v+42, f"{v:,.1f}", ha="center", color=color, weight="bold")
a.axvspan(492, 572, alpha=.13, color=ink)
a.set(xlim=(0, 700), ylim=(1e-10, .1), xlabel="Angle along the ripple axis (µrad)", ylabel="Power fraction per pixel")
a.legend(frameon=False, loc="upper right", ncol=2)
b.set(ylim=(0, 1600), ylabel="Power in detector (ppm)", xlabel="Ripple cycles across the pupil")
b.axhline(ring["flat_fraction"]*1e6, color=ink, ls="--", lw=1.2)
b.text(.0, 380, f'Flat mirror\n{ring["flat_fraction"]*1e6:.1f} ppm', color=ink, ha="center")
save("Equal RMS surface errors can put light in different places",
     "RipplePSF    /    5 nm RMS   ·   32 mm pupil   ·   1064 nm light   ·   Shaded interval spans the detector diameter")
