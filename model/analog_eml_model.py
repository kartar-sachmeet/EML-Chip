"""Physics-based model of subthreshold GF180MCU analog EML and translinear circuits.

Models weak-inversion (subthreshold) MOSFETs (`nfet_03v3` / `pfet_03v3` in Deep N-Well) using
the EKV interpolation across weak-to-strong inversion, Pelgrom threshold & beta mismatch,
shot/thermal noise, and leakage/saturation bounds.

Compares:
  1. Chained real-valued analog `eml(x, y) = exp(x) - ln(y)` cells (depth 1..8)
  2. Native subthreshold translinear primitives (2-transistor sigmoid, N-transistor softmax,
     4-transistor geometric mean and harmonic mean)
  3. Area, power, and ENOB against the digital GF180 `tt_um_kartar_eml_memory` and FPGA `eml_lane`.
"""

from dataclasses import dataclass
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

Q_ELECTRON = 1.602176634e-19
K_BOLTZMANN = 1.380649e-23


@dataclass(frozen=True)
class GF180SubthresholdParams:
    """Typical GF180MCU 3.3V NMOS weak-inversion parameters (Deep N-Well, Vbs = 0)."""
    temp_k: float = 300.0
    slope_n: float = 1.35          # subthreshold slope factor n
    i_ref: float = 20e-9           # 20 nA reference current (well inside weak inversion)
    i_spec: float = 400e-9         # specific current I_s marking onset of moderate inversion
    i_leak: float = 5e-12          # 5 pA off-state leakage floor
    avth_mv_um: float = 5.0        # Pelgrom Vth mismatch (mV * um) for 180nm 3.3V
    abeta_pct_um: float = 2.0      # Pelgrom current-factor mismatch (% * um)
    width_um: float = 5.0          # transistor width W (um)
    length_um: float = 2.0         # transistor length L (um)
    bandwidth_hz: float = 1e6      # 1 MHz analog settling bandwidth
    cap_f: float = 200e-15         # 200 fF node capacitance for kT/C noise
    vdd: float = 3.3

    @property
    def vt(self) -> float:
        return K_BOLTZMANN * self.temp_k / Q_ELECTRON

    @property
    def nvt(self) -> float:
        return self.slope_n * self.vt

    @property
    def area_um2(self) -> float:
        return self.width_um * self.length_um

    @property
    def sigma_vth(self) -> float:
        return (self.avth_mv_um * 1e-3) / math.sqrt(self.area_um2)

    @property
    def sigma_beta(self) -> float:
        return (self.abeta_pct_um * 1e-2) / math.sqrt(self.area_um2)

    @property
    def kt_c_noise_v(self) -> float:
        return math.sqrt(K_BOLTZMANN * self.temp_k / self.cap_f)


class SubthresholdTransistor:
    """Single mismatched MOSFET with EKV weak-to-strong inversion and shot noise."""

    def __init__(self, params: GF180SubthresholdParams, rng: random.Random, ideal: bool = False):
        self.p = params
        self.rng = rng
        self.ideal = ideal
        self.dvth = 0.0 if ideal else rng.gauss(0.0, params.sigma_vth)
        self.beta_scale = 1.0 if ideal else max(0.5, 1.0 + rng.gauss(0.0, params.sigma_beta))

    def current_from_norm_v(self, x: float) -> float:
        """Compute drain current I_D given dimensionless input x = (V_gs - V_ref) / (n V_T).

        In weak inversion (I_D << I_spec), I_D / I_ref ~= exp(x).
        Uses EKV interpolation: I_D = I_spec * ln^2(1 + exp((V - V_0) / (2 n V_T))).
        """
        p = self.p
        # Calibration offset so that at x = 0 (ideal), EKV gives exactly I_ref.
        # Solve ln^2(1 + exp(u0 / 2)) = i_ref / i_spec => u0 = 2 * ln(exp(sqrt(r)) - 1).
        r = p.i_ref / p.i_spec
        u0 = 2.0 * math.log(math.expm1(math.sqrt(r)))
        u = u0 + x - (self.dvth / p.nvt)
        # Clamp u to prevent float overflow while capturing strong-inversion rail compression.
        u = max(-60.0, min(60.0, u))
        half_u = 0.5 * u
        ln_term = half_u if half_u > 30.0 else math.log1p(math.exp(half_u))
        i_d = self.beta_scale * p.i_spec * (ln_term * ln_term) + p.i_leak
        if not self.ideal:
            i_shot = math.sqrt(2.0 * Q_ELECTRON * max(i_d, p.i_leak) * p.bandwidth_hz)
            i_d = max(p.i_leak, i_d + self.rng.gauss(0.0, i_shot))
        return i_d

    def norm_v_from_current(self, i_in: float) -> float:
        """Inverse EKV (diode-connected MOSFET): returns dimensionless x ~= ln(i_in / I_ref)."""
        p = self.p
        r = p.i_ref / p.i_spec
        u0 = 2.0 * math.log(math.expm1(math.sqrt(r)))
        i_eff = max(p.i_leak, i_in) / self.beta_scale
        # Invert I = I_spec * ln^2(1 + exp(u/2)) => u = 2 * ln(exp(sqrt(I/I_spec)) - 1)
        root = math.sqrt(i_eff / p.i_spec)
        u = 2.0 * (root if root > 40.0 else math.log(max(1e-30, math.expm1(root))))
        x = (u - u0) + (self.dvth / p.nvt)
        if not self.ideal:
            x += self.rng.gauss(0.0, p.kt_c_noise_v / p.nvt)
        return x


class AnalogEMLCell:
    """Real-valued subthreshold analog EML cell: eml(x, y) = exp(x) - ln(y).

    Hardware topology (~18 transistors + 1 current-subtractor mirror):
      - exp transistor M_exp: x -> I_exp = I_ref * exp(x)
      - log transistor M_log: I_y = y * I_ref -> V_log -> linear V-to-I (~nV_T) -> I_log
      - KCL node: I_out = I_exp - I_log
    """

    def __init__(self, params: GF180SubthresholdParams, rng: random.Random, ideal: bool = False):
        self.p = params
        self.rng = rng
        self.ideal = ideal
        self.m_exp = SubthresholdTransistor(params, rng, ideal=ideal)
        self.m_log = SubthresholdTransistor(params, rng, ideal=ideal)
        # Current mirror gain mismatch on KCL subtraction node
        self.mirror_gain = 1.0 if ideal else (1.0 + rng.gauss(0.0, params.sigma_beta))

    def eml(self, x: float, y: float) -> float:
        if y <= 0.0:
            return math.nan
        i_exp = self.m_exp.current_from_norm_v(x)
        exp_val = (i_exp / self.p.i_ref) * self.mirror_gain
        ln_val = self.m_log.norm_v_from_current(y * self.p.i_ref)
        return exp_val - ln_val


class AnalogTranslinearBlocks:
    """Native subthreshold translinear blocks that avoid deep chained EML conversion."""

    def __init__(self, params: GF180SubthresholdParams, rng: random.Random, ideal: bool = False):
        self.p = params
        self.rng = rng
        self.ideal = ideal

    def sigmoid(self, x: float) -> float:
        """2-transistor subthreshold differential pair: I_1 / (I_1 + I_2) = 1 / (1 + exp(-x))."""
        m_pos = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
        m_neg = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
        i_pos = m_pos.current_from_norm_v(0.5 * x)
        i_neg = m_neg.current_from_norm_v(-0.5 * x)
        return i_pos / (i_pos + i_neg)

    def softmax(self, xs: list[float]) -> list[float]:
        """N-transistor subthreshold current normalizer: exp(x_i) / sum_j exp(x_j).

        Common-mode shift (subtracting max) keeps all devices in weak inversion.
        """
        m_max = max(xs)
        currents = []
        for x in xs:
            m = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
            currents.append(m.current_from_norm_v(x - m_max))
        total = sum(currents)
        return [i / total for i in currents]

    def geometric_mean(self, a: float, b: float) -> float:
        """4-transistor Gilbert translinear loop: I_out = sqrt(I_a * I_b)."""
        m_a = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
        m_b = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
        m_out1 = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
        m_out2 = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
        v_sum = m_a.norm_v_from_current(a * self.p.i_ref) + m_b.norm_v_from_current(b * self.p.i_ref)
        # Two stacked output transistors split v_sum -> exp(v_sum / 2)
        i1 = m_out1.current_from_norm_v(0.5 * v_sum)
        i2 = m_out2.current_from_norm_v(0.5 * v_sum)
        return math.sqrt(i1 * i2) / self.p.i_ref

    def harmonic_mean(self, a: float, b: float) -> float:
        """Translinear harmonic mean: 2ab / (a + b) via log-domain ratio."""
        m_a = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
        m_b = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
        m_sum = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
        m_out = SubthresholdTransistor(self.p, self.rng, ideal=self.ideal)
        v = (
            m_a.norm_v_from_current(a * self.p.i_ref)
            + m_b.norm_v_from_current(b * self.p.i_ref)
            - m_sum.norm_v_from_current(0.5 * (a + b) * self.p.i_ref)
        )
        return m_out.current_from_norm_v(v) / self.p.i_ref


class AutoZeroNormalizedEMLCell:
    """Improved analog primitive: auto-zeroed (chopped) weak-inversion cell with scaled I_ref.

    Fixes the two failure modes of raw analog EML:
      1. Auto-zeroing (correlated double sampling) cancels ~95% of static Pelgrom Vth mismatch
         (leaving ~5% residual offset + kT/C sampling noise).
      2. Operating at deeper weak inversion (I_ref << I_spec, e.g. I_ref = 2 nA vs I_spec = 400 nA)
         plus differential normalization eliminates moderate-inversion compression over [-3, +3].
    """

    def __init__(self, params: GF180SubthresholdParams, rng: random.Random,
                 az_rejection: float = 0.05, ideal: bool = False):
        # Deeper weak-inversion bias point (10x lower I_ref) avoids moderate-inversion compression.
        deep_p = GF180SubthresholdParams(
            temp_k=params.temp_k, slope_n=params.slope_n,
            i_ref=params.i_ref * 0.1, i_spec=params.i_spec, i_leak=params.i_leak,
            avth_mv_um=params.avth_mv_um * az_rejection,
            abeta_pct_um=params.abeta_pct_um * az_rejection,
            width_um=params.width_um, length_um=params.length_um,
            bandwidth_hz=params.bandwidth_hz, cap_f=params.cap_f, vdd=params.vdd,
        )
        self.cell = AnalogEMLCell(deep_p, rng, ideal=ideal)
        self.tb = AnalogTranslinearBlocks(deep_p, rng, ideal=ideal)

    def eml(self, x: float, y: float) -> float:
        return self.cell.eml(x, y)

    def norm_exp_ratio(self, xs: list[float]) -> list[float]:
        """Self-normalized differential exp primitive (always stays in weak inversion)."""
        return self.tb.softmax(xs)


def enob_from_rms_err(rms_err: float, full_scale: float = 1.0) -> float:
    """Effective number of bits (ENOB) from RMS error relative to full scale."""
    if rms_err <= 0.0:
        return 24.0
    snr_db = 20.0 * math.log10(full_scale / max(rms_err, 1e-12))
    return max(0.0, (snr_db - 1.76) / 6.02)


def benchmark_analog_eml(params: GF180SubthresholdParams, trials: int = 400, seed: int = 7):
    rng = random.Random(seed)
    results = {}

    # 1. Single-gate exp(x) and ln(y) in weak inversion range
    exp_errs, ln_errs = [], []
    for _ in range(trials):
        cell = AnalogEMLCell(params, rng)
        x = rng.uniform(-2.0, 2.0)
        y = rng.uniform(0.2, 4.0)
        exp_got = cell.eml(x, 1.0)
        exp_want = math.exp(x)
        exp_errs.append(abs(exp_got - exp_want) / max(1.0, abs(exp_want)))

        # Depth-3 EML ln(y) = eml(1, eml(eml(1, y), 1))
        c1, c2, c3 = AnalogEMLCell(params, rng), AnalogEMLCell(params, rng), AnalogEMLCell(params, rng)
        t1 = c1.eml(1.0, y)
        t2 = c2.eml(t1, 1.0)
        ln_got = c3.eml(1.0, t2)
        ln_want = math.log(y)
        if math.isfinite(ln_got):
            ln_errs.append(abs(ln_got - ln_want) / max(1.0, abs(ln_want)))
    results["eml_exp (depth 1)"] = (exp_errs, 18)
    results["eml_ln (depth 3)"] = (ln_errs, 54)

    # 2. Depth-8 EML mul(x, y) chain (shows noise amplification in deep analog EML)
    mul_errs = []
    mul_valid = 0
    for _ in range(trials):
        cells = [AnalogEMLCell(params, rng) for _ in range(8)]
        a, b = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
        t1 = cells[0].eml(1.0, a)
        t2 = cells[1].eml(1.0, t1) if t1 > 0 else math.nan
        t3 = cells[2].eml(t2, 1.0) if math.isfinite(t2) else math.nan
        t4 = cells[3].eml(1.0, t3) if math.isfinite(t3) and t3 > 0 else math.nan
        t5 = cells[4].eml(t4, b) if math.isfinite(t4) else math.nan
        t6 = cells[5].eml(t5, 1.0) if math.isfinite(t5) else math.nan
        t7 = cells[6].eml(1.0, t6) if math.isfinite(t6) and t6 > 0 else math.nan
        t8 = cells[7].eml(t7, 1.0) if math.isfinite(t7) else math.nan
        if math.isfinite(t8) and abs(t8) < 1e4:
            mul_valid += 1
            mul_errs.append(abs(t8 - a * b) / max(1.0, abs(a * b)))
    results["eml_mul (depth 8)"] = (mul_errs, 144)

    # 3. Native translinear blocks (depth 1-2!)
    sig_errs, sm_errs, gm_errs, hm_errs = [], [], [], []
    for _ in range(trials):
        tb = AnalogTranslinearBlocks(params, rng)
        x = rng.uniform(-3.0, 3.0)
        sig_got = tb.sigmoid(x)
        sig_want = 1.0 / (1.0 + math.exp(-x))
        sig_errs.append(abs(sig_got - sig_want))

        xs = [rng.uniform(-2.0, 2.0) for _ in range(4)]
        sm_got = tb.softmax(xs)
        exps = [math.exp(v) for v in xs]
        sm_want = [e / sum(exps) for e in exps]
        sm_errs.append(max(abs(g - w) for g, w in zip(sm_got, sm_want)))

        a, b = rng.uniform(0.3, 3.0), rng.uniform(0.3, 3.0)
        gm_got = tb.geometric_mean(a, b)
        gm_want = math.sqrt(a * b)
        gm_errs.append(abs(gm_got - gm_want) / max(1.0, gm_want))

        hm_got = tb.harmonic_mean(a, b)
        hm_want = 2.0 * a * b / (a + b)
        hm_errs.append(abs(hm_got - hm_want) / max(1.0, hm_want))

    results["translinear sigmoid"] = (sig_errs, 2)
    results["translinear softmax(4)"] = (sm_errs, 5)
    results["translinear geom_mean"] = (gm_errs, 4)
    results["translinear harm_mean"] = (hm_errs, 4)

    # 4. New primitive: Auto-zeroed deep-weak-inversion EML + self-normalized softmax
    az_exp_errs, az_ln_errs, az_sm_errs = [], [], []
    for _ in range(trials):
        az = AutoZeroNormalizedEMLCell(params, rng)
        x = rng.uniform(-2.0, 2.0)
        y = rng.uniform(0.2, 4.0)
        az_exp_errs.append(abs(az.eml(x, 1.0) - math.exp(x)) / max(1.0, math.exp(x)))

        az1, az2, az3 = (AutoZeroNormalizedEMLCell(params, rng) for _ in range(3))
        t1 = az1.eml(1.0, y)
        t2 = az2.eml(t1, 1.0)
        ln_got = az3.eml(1.0, t2)
        if math.isfinite(ln_got):
            az_ln_errs.append(abs(ln_got - math.log(y)) / max(1.0, abs(math.log(y))))

        xs = [rng.uniform(-2.0, 2.0) for _ in range(4)]
        sm_got = az.norm_exp_ratio(xs)
        exps = [math.exp(v) for v in xs]
        sm_want = [e / sum(exps) for e in exps]
        az_sm_errs.append(max(abs(g - w) for g, w in zip(sm_got, sm_want)))

    results["AZ-deep eml_exp (d=1)"] = (az_exp_errs, 24)
    results["AZ-deep eml_ln (d=3)"] = (az_ln_errs, 72)
    results["AZ-deep softmax(4)"] = (az_sm_errs, 9)

    return results


def estimate_analog_power_uw(transistors: int, params: GF180SubthresholdParams) -> float:
    """Rough static power in microwatts: ~0.5 * transistors * I_ref * Vdd."""
    return 0.5 * transistors * params.i_ref * params.vdd * 1e6


def print_report():
    for label, w, l in [("Compact GF180 (W=5u, L=2u, 10 um2)", 5.0, 2.0),
                        ("Matched GF180 (W=20u, L=5u, 100 um2)", 20.0, 5.0)]:
        p = GF180SubthresholdParams(width_um=w, length_um=l)
        res = benchmark_analog_eml(p)
        print(f"\n=== {label} | sigma_Vth={p.sigma_vth*1e3:.2f} mV | n*Vt={p.nvt*1e3:.1f} mV ===")
        print(f"{'circuit':24s} {'trans':>6} {'med_err':>9} {'rms_err':>9} {'ENOB':>6} {'valid':>7} {'pwr(uW)':>8}")
        for name, (errs, n_tr) in res.items():
            valid_pct = 100.0 * len(errs) / 400.0
            med = statistics.median(errs) if errs else math.nan
            rms = math.sqrt(sum(e * e for e in errs) / len(errs)) if errs else math.nan
            enob = enob_from_rms_err(rms) if errs else 0.0
            pwr = estimate_analog_power_uw(n_tr, p)
            print(f"{name:24s} {n_tr:6d} {med:9.3e} {rms:9.3e} {enob:6.2f} {valid_pct:6.1f}% {pwr:8.3f}")


if __name__ == "__main__":
    print_report()
