"""Verify GF180MCU ngspice DC sweep of `az_softmax4.spice` against exact softmax(V / (n * V_T))."""

import math
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "build/analog/az_softmax4_dc.dat"

rows = []
for line in DATA.read_text().splitlines()[1:]:
    parts = [float(x) for x in line.split()]
    if len(parts) >= 6:
        rows.append(parts)

# Fit effective n*Vt (thermal slope of GF180MCU nfet_03v3 in weak inversion) across the sweep.
vcm = 0.60
fixed_dv = [-0.035, +0.0175, -0.070]
best_nvt, best_rms = None, 1e9
for step in range(250, 500):
    nvt = step * 1e-4  # 25.0 mV .. 50.0 mV
    sq_err = 0.0
    n_pts = 0
    for vg0, p0, p1, p2, p3, _ in rows:
        dvs = [vg0 - vcm, *fixed_dv]
        ex = [math.exp(dv / nvt) for dv in dvs]
        s = sum(ex)
        want = [e / s for e in ex]
        for g, w in zip((p0, p1, p2, p3), want):
            sq_err += (g - w) ** 2
            n_pts += 1
    rms = math.sqrt(sq_err / n_pts)
    if rms < best_rms:
        best_rms, best_nvt = rms, nvt

max_err = 0.0
pwr_uw = rows[0][5]
for vg0, p0, p1, p2, p3, pw in rows:
    dvs = [vg0 - vcm, *fixed_dv]
    ex = [math.exp(dv / best_nvt) for dv in dvs]
    s = sum(ex)
    want = [e / s for e in ex]
    max_err = max(max_err, *(abs(g - w) for g, w in zip((p0, p1, p2, p3), want)))

enob = (20.0 * math.log10(1.0 / max(best_rms, 1e-12)) - 1.76) / 6.02
vt_300 = 0.02585
print(f"GF180MCU ngspice nfet_03v3 Softmax(4) ({len(rows)} DC points, W=20u L=5u, I_tail=20nA):")
print(f"  Measured effective n*Vt = {best_nvt*1e3:.2f} mV (subthreshold slope n = {best_nvt/vt_300:.3f})")
print(f"  RMS probability error   = {best_rms:.3e}  (max err = {max_err:.3e})")
print(f"  Intrinsic SPICE ENOB    = {enob:.2f} bits")
print(f"  Static power (3.3 V)    = {pwr_uw:.4f} uW ({pwr_uw*1e3:.1f} nW)")
assert max_err < 5e-3, f"SPICE softmax error too large: {max_err}"
print("PASS: GF180MCU ngspice subthreshold softmax(4) verified")
