"""Keep an exothermic reactor at temperature: PID, feedforward and predictive control."""
import math

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import lsq_linear, minimize

import style
from style import *

style.NOTE = "Simulated plant"
# Standard textbook exothermic stirred-tank reactor (time in minutes, temperature in kelvin)
Q, V, K0, E_R, HEAT, COOL = 100., 100., 7.2e10, 8750., 5e4 / 239., 5e4 / (100 * 239.)
DT, END = .05, 30.
TC_MIN, TC_MAX, TC_STEP = 280., 320., 2.          # coolant limits and largest change per step
X0, TC0, TF0 = np.array([.5, 350.]), 300., 350.


def _rates(ca, temp, tc, tf, cool):
    r = K0 * math.exp(-E_R / temp) * ca
    return Q / V * (1 - ca) - r, Q / V * (tf - temp) + HEAT * r + cool * (tc - temp)


def rates(x, tc, tf, cool=COOL):
    """Rate of change of concentration and temperature."""
    return np.array(_rates(x[0], x[1], tc, tf, cool))


def step(x, tc, tf, cool=COOL):
    """Advance the real, nonlinear plant by one control step (RK4).

    The reaction speeds up enormously when hot, so sub-steps shrink with temperature.
    """
    (c0, t0), left = x, DT
    while left > 1e-12:
        h = min(left, DT / 4, .1 / (K0 * math.exp(-E_R / t0) + 1))
        a = _rates(c0, t0, tc, tf, cool)
        b = _rates(c0 + h / 2 * a[0], t0 + h / 2 * a[1], tc, tf, cool)
        c = _rates(c0 + h / 2 * b[0], t0 + h / 2 * b[1], tc, tf, cool)
        d = _rates(c0 + h * c[0], t0 + h * c[1], tc, tf, cool)
        c0 += h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
        t0 += h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
        left -= h
    return c0, t0

def linear_model():
    """Discrete model around the normal operating point, for the predictive controller."""
    e = 1e-5
    a = np.column_stack([(rates(X0 + d, TC0, TF0) - rates(X0 - d, TC0, TF0)) / (2 * e) for d in np.eye(2) * e])
    b = np.column_stack([(rates(X0, TC0 + e, TF0) - rates(X0, TC0 - e, TF0)) / (2 * e), (rates(X0, TC0, TF0 + e) - rates(X0, TC0, TF0 - e)) / (2 * e)])
    m = expm(np.block([[a, b], [np.zeros((2, 4))]]) * DT)
    return a, m[:2, :2], m[:2, 2:]


class PID:
    """PID on temperature, with anti-windup. Optional feedforward from measured feed temperature."""
    def __init__(self, kc, ti, td, ff=0.):
        self.kc, self.ti, self.td, self.ff = kc, ti, td, ff
        self.i, self.last, self.d = 0., None, 0.

    def __call__(self, x, y, target, tf, tc):
        e = target - y
        slope = 0. if self.last is None else -(y - self.last) / DT
        self.last = y
        self.d += .3 * (slope - self.d)                        # filtered derivative
        wanted = TC0 + self.kc * (e + self.i / self.ti + self.td * self.d) - self.ff * (tf - TF0)
        used = min(max(wanted, tc - TC_STEP, TC_MIN), tc + TC_STEP, TC_MAX)
        if abs(used - wanted) < 1e-9 or e * (wanted - used) < 0:
            self.i += e * DT                                   # pause the integral while limited
        return used


class MPC:
    """Predicts 0.75 minutes ahead and picks the best 4 coolant moves within the limits.

    The reactor is unstable, so a long forecast would magnify small errors. Any gap between
    forecast and reality is treated as an unknown change in cooling and corrected for.
    """
    P, N = 15, 4

    def __init__(self, move_cost=.3):
        _, self.a, self.b = linear_model()
        self.move_cost, self.bias, self.pred = move_cost, 0., None
        powers = [np.eye(2)]
        for _ in range(self.P):
            powers.append(self.a @ powers[-1])
        self.free = np.array([p[1] for p in powers[1:]])
        impulse = np.array([(powers[k] @ self.b)[1] for k in range(self.P)])
        steps = np.cumsum(impulse, axis=0)
        self.step_u, self.step_f = steps[:, 0], steps[:, 1]
        self.g = np.array([[self.step_u[i - j] if i >= j else 0 for j in range(self.N)] for i in range(self.P)])

    def __call__(self, x, y, target, tf, tc):
        dev = np.array([x[0] - X0[0], y - X0[1]])
        if self.pred is not None:
            self.bias += .15 * (y - X0[1] - self.pred) / self.b[1, 0]     # unseen cooling change, K
        base = self.free @ dev + self.step_u * (tc - TC0 + self.bias) + self.step_f * (tf - TF0)
        a = np.vstack([self.g, self.move_cost * np.eye(self.N)])
        b = np.r_[target - X0[1] - base, np.zeros(self.N)]
        move = lsq_linear(a, b, bounds=(-TC_STEP, TC_STEP)).x[0]
        used = float(np.clip(tc + move, TC_MIN, TC_MAX))
        self.pred = (self.a @ dev + self.b @ np.array([used - TC0 + self.bias, tf - TF0]))[1]
        return used


def scenario(t):
    """Feed gets 8 K hotter at 2 min; the target rises 3 K at 16 min."""
    return (353. if t >= 16 else 350.), (358. if t >= 2 else 350.)


def simulate(controller, cool=COOL, noise=.05, seed=0, scenario=scenario, end=END):
    rng = np.random.default_rng(seed)
    x, tc, rows = tuple(X0), TC0, []
    for k in range(int(end / DT)):
        t = k * DT
        target, tf = scenario(t)
        y = x[1] + rng.normal(0, noise)
        if controller:
            tc = controller(x, y, target, tf, tc)
        rows.append((t, x[1], target, tc, x[0]))
        x = step(x, tc, tf, cool)
    return pd.DataFrame(rows, columns=["t", "temp", "target", "coolant", "conc"])


def score(r):
    e = r.temp - r.target
    return {"iae": (e.abs() * DT).sum(), "peak_after_upset": e[(r.t >= 2) & (r.t < 16)].abs().max(), "coolant_travel": r.coolant.diff().abs().sum()}


def tune():
    """Choose PID settings that minimise error plus a small penalty on coolant movement."""
    def cost(log_p):
        s = score(simulate(PID(*np.exp(log_p))))
        return s["iae"] + .02 * s["coolant_travel"]
    return np.exp(minimize(cost, np.log([4, 1.0, .15]), method="Nelder-Mead", options={"maxiter": 70, "xatol": .03, "fatol": .02}).x)


def main():
    a, *_ = linear_model()
    kc, ti, td = tune()
    ff = (Q / V) / COOL                                        # coolant change that cancels feed heat
    makers = {"No control": lambda: None, "PID": lambda: PID(kc, ti, td), "PID + feedforward": lambda: PID(kc, ti, td, ff), "Predictive (MPC)": MPC}
    runs = {k: simulate(m()) for k, m in makers.items()}
    table = pd.DataFrame({k: score(r) for k, r in runs.items()}).T

    # Does it still work when cooling is weaker or stronger than expected?
    rng = np.random.default_rng(4)
    trials = [(COOL * f, int(s)) for s, f in enumerate(rng.uniform(.85, 1.15, 25))]
    worst = {k: max(score(simulate(m(), cool=c, seed=s))["peak_after_upset"] for c, s in trials) for k, m in list(makers.items())[1:]}
    table["worst_peak_in_25_trials"] = pd.Series(worst)
    table.round(2).to_csv(RESULTS / "controller_comparison.csv")

    colours = {"PID": BLUE, "PID + feedforward": ORANGE, "Predictive (MPC)": AQUA}
    # 1. Without control
    r = runs["No control"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(r.t, r.temp, color=BLUE); ax.plot(r.t, r.target, "--", color=SECONDARY)
    ax.text(16.2, 356, "Target", color=SECONDARY)
    ax.set(title=f"Without control, feed 8 K hotter drives the reactor to {r.temp.max():.0f} K", xlabel="Time (min)", ylabel="Reactor temperature (K)")
    save(fig, "1_no_control.png")

    # 2. Controllers
    def draw(axes, upto):
        for ax in axes:
            ax.clear()
        for k, c in colours.items():
            r = runs[k].iloc[:upto]
            axes[0].plot(r.t, r.temp, color=c, label=k); axes[1].plot(r.t, r.coolant, color=c)
        r = runs["PID"].iloc[:upto]
        axes[0].plot(r.t, r.target, "--", color=SECONDARY, lw=1.2, label="Target")
        axes[0].set(ylabel="Reactor (K)", ylim=(347.5, 358), xlim=(0, END), title="Holding temperature through a feed upset (2 min) and a target change (16 min)")
        axes[1].set(ylabel="Coolant (K)", ylim=(279, 316), xlim=(0, END), xlabel="Time (min)")
        axes[0].legend(loc="upper left", ncols=4, fontsize=9)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True); draw(axes, None); save(fig, "2_controllers.png")
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
    save_gif(fig, lambda i: draw(axes, min(12 * (i + 1), 600)), 56, fps=9)

    # 3. Scores
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    t = table.iloc[1:][::-1]
    for ax, col, title in zip(axes, ["iae", "peak_after_upset", "worst_peak_in_25_trials"], ["Total error (K·min)", "Peak error after upset (K)", "Worst peak, cooling ±15% (K)"]):
        bars = ax.barh(t.index, t[col], .55, color=[colours[k] for k in t.index]); ax.bar_label(bars, [f"{v:.2f}" for v in t[col]], padding=4, color=INK, fontweight="bold")
        ax.set_title(title, fontsize=10.5); ax.set_xlim(0, t[col].max() * 1.25); ax.grid(axis="y", visible=False)
    save(fig, "3_scores.png")

    g = table.round(2)
    save_metrics({"kc": round(kc, 2), "ti_min": round(ti, 2), "td_min": round(td, 2), "unstable_eigenvalue": round(float(np.linalg.eigvals(a).real.max()), 2), "no_control_peak_k": round(runs["No control"].temp.max(), 1),
                  **{f"{n}_{c}": g.loc[k, col] for k, n in {"PID": "pid", "PID + feedforward": "ff", "Predictive (MPC)": "mpc"}.items() for c, col in {"iae": "iae", "peak": "peak_after_upset", "worst": "worst_peak_in_25_trials", "travel": "coolant_travel"}.items()}})


if __name__ == "__main__":
    main()
