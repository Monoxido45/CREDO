"""Figure 2 (Section 2): the CREDO scheme, relabelled to the revised three-step procedure.

Same data, Gaussian-process model, random seeds and computations as
`experiments/credo_illustration_scheme.py`, so the curves are those of the submitted figure. Only
the labels change, to the notation of the revised Section 2:
  Step 1, endpoint samples (q_L^(b)(x), q_U^(b)(x)), b = 1, ..., B;
  Step 2, trimmed envelope: l(x), u(x) are the gamma/2 and 1 - gamma/2 quantiles of the draws;
  Step 3, conformal calibration: C(x) = [l(x) - tau, u(x) + tau].
The three panels and their headers are drawn in one matplotlib figure (the submitted headers were
added outside matplotlib).

Usage (from the CREDO directory):
  python comparisons/tmlr_review/plot_scheme.py -out out/figures/tmlr_review/scheme
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402
from jax import config  # noqa: E402
from jax.scipy.stats import norm  # noqa: E402
from jaxtyping import install_import_hook  # noqa: E402

config.update("jax_enable_x64", True)
with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx  # noqa: E402

ALPHA0 = 0.1  # nominal level of the sampled predictive intervals (quantiles 0.05 and 0.95)
GAMMA = 0.1  # trimming level of the envelope
ALPHA = 0.1  # target miscoverage
HEADER_COLORS = ("#8B1A1A", "#3A6BC4", "#2E7D32")  # the submitted figure's step colors


def simulate_data(seed=7, n_grid=220, n_pts=200):
    rng = np.random.default_rng(seed)
    xg = np.linspace(0, 1, n_grid)
    m = (0.25 + 0.55 * np.sin(2 * np.pi * (xg - 0.08)) - 0.25 * np.cos(2 * np.pi * (xg - 0.15))
         + 1.15 * (xg ** 3))
    x = rng.uniform(0.08, 0.85, size=n_pts)
    y = np.interp(x, xg, m) + rng.normal(0, 0.18 + 0.10 * (1 - x), size=n_pts)
    return xg, x, y


def compute():
    """The computations of `experiments/credo_illustration_scheme.py`, in the same order."""
    xg, x, y = simulate_data()
    key = jr.key(123)
    D = gpx.Dataset(X=jnp.array(x.reshape(-1, 1), dtype=jnp.float64),
                    y=jnp.array(y.reshape(-1, 1), dtype=jnp.float64))
    kernel = gpx.kernels.RBF() + gpx.kernels.Matern52(lengthscale=0.12) * gpx.kernels.RBF()
    prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=kernel)
    posterior = prior * gpx.likelihoods.Gaussian(num_datapoints=D.n)
    opt_posterior, _ = gpx.fit_scipy(model=posterior,
                                     objective=lambda p, d: -gpx.objectives.conjugate_mll(p, d),
                                     train_data=D, trainable=gpx.parameters.Parameter)
    z = norm.ppf(jnp.array([ALPHA0 / 2, 1 - ALPHA0 / 2]))
    sigma = opt_posterior.likelihood.obs_stddev.get_value()

    # endpoint draws on the plotting grid (30 shown)
    key, subkey = jr.split(key)
    f = posterior.predict(xg.reshape(-1, 1), train_data=D).sample(subkey, sample_shape=(30,))
    qf = f[..., None] + z * sigma
    q_l, q_u = np.asarray(qf[:, :, 0]), np.asarray(qf[:, :, 1])
    ell = np.quantile(q_l, GAMMA / 2, axis=0)
    u = np.quantile(q_u, 1 - GAMMA / 2, axis=0)

    # conformal calibration on a separate sample
    _, x_cal, y_cal = simulate_data(seed=125)
    key, subkey = jr.split(key)
    f_cal = posterior.predict(jnp.array(x_cal.reshape(-1, 1), dtype=jnp.float64),
                              train_data=D).sample(subkey, sample_shape=(1000,))
    qf_cal = f_cal[..., None] + z * sigma
    ell_cal = np.quantile(qf_cal[:, :, 0], GAMMA / 2, axis=0)
    u_cal = np.quantile(qf_cal[:, :, 1], 1 - GAMMA / 2, axis=0)
    scores = np.maximum(ell_cal - y_cal, y_cal - u_cal)
    m = len(y_cal)
    tau = float(np.quantile(scores, np.ceil((m + 1) * (1 - ALPHA)) / m))
    return dict(xg=xg, x=x, y=y, q_l=q_l, q_u=q_u, ell=ell, u=u, tau=tau)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-out", required=True)
    a = ap.parse_args()
    r = compute()
    print("tau_hat =", r["tau"])
    xg, x, y = r["xg"], r["x"], r["y"]

    plt.rcParams.update({"font.size": 16, "axes.labelsize": 16, "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "legend.fontsize": 14, "axes.titlesize": 16})
    cL, cU = "#1f77b4", "#ff7f0e"  # matplotlib defaults, as in the submitted figure
    fig = plt.figure(figsize=(12.4, 9.6))
    w, h = 0.40, 0.335
    ax1 = fig.add_axes([0.065, 0.565, w, h])
    ax2 = fig.add_axes([0.585, 0.565, w, h])
    ax3 = fig.add_axes([0.325, 0.065, w, h])

    def draws(ax, alpha_pts):
        for i in range(r["q_l"].shape[0]):
            ax.plot(xg, r["q_l"][i], color=cL, alpha=0.16, lw=1.0, zorder=1)
            ax.plot(xg, r["q_u"][i], color=cU, alpha=0.16, lw=1.0, zorder=1)
        ax.scatter(x, y, s=18, color=cL, alpha=alpha_pts, zorder=3)

    # Step 1: endpoint samples
    draws(ax1, 0.75)
    ax1.set_title(r"$(q_L^{(b)}(x),\,q_U^{(b)}(x)),\ b=1,\ldots,B$")
    ax1.legend(handles=[Line2D([0], [0], color=cL, lw=3.2, alpha=0.5, label=r"$q_L^{(b)}(x)$"),
                        Line2D([0], [0], color=cU, lw=3.2, alpha=0.5, label=r"$q_U^{(b)}(x)$")],
               loc="lower center", frameon=True)

    # Step 2: trimmed envelope
    draws(ax2, 0.45)
    ax2.fill_between(xg, r["ell"], r["u"], color="lightgray", alpha=0.45, zorder=2)
    ax2.plot(xg, r["ell"], color=cL, alpha=0.98, lw=3.2, zorder=4)
    ax2.plot(xg, r["u"], color=cU, alpha=0.98, lw=3.2, zorder=4)
    ax2.set_title(r"$\gamma/2$ and $1-\gamma/2$ quantiles of the draws")
    ax2.legend(handles=[Line2D([0], [0], color=cL, lw=3.2, label=r"$\ell(x)$"),
                        Line2D([0], [0], color=cU, lw=3.2, label=r"$u(x)$")],
               loc="lower center", frameon=True)

    # Step 3: conformal calibration
    lo, hi = r["ell"] - r["tau"], r["u"] + r["tau"]
    ax3.scatter(x, y, s=18, color=cL, alpha=0.45, zorder=3)
    ax3.fill_between(xg, lo, hi, color="lightgray", alpha=0.45, zorder=2)
    ax3.plot(xg, r["ell"], color=cL, alpha=0.5, lw=3.2, zorder=4)
    ax3.plot(xg, r["u"], color=cU, alpha=0.5, lw=3.2, zorder=4)
    ax3.plot(xg, lo, color=cL, alpha=0.95, lw=3.2, zorder=5)
    ax3.plot(xg, hi, color=cU, alpha=0.95, lw=3.2, zorder=5)
    ax3.set_title(r"$C(x)=[\ell(x)-\hat\tau,\ u(x)+\hat\tau]$")
    env = (Line2D([0], [0], color=cL, lw=3.2, alpha=0.5), Line2D([0], [0], color=cU, lw=3.2, alpha=0.5))
    ax3.legend(handles=[Line2D([0], [0], color=cL, lw=3.2, alpha=0.95),
                        Line2D([0], [0], color=cU, lw=3.2, alpha=0.95), env],
               labels=[r"$\ell(x)-\hat\tau$", r"$u(x)+\hat\tau$", r"$\ell(x),\,u(x)$"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
               loc="lower center", frameon=True)

    for ax in (ax1, ax2, ax3):
        ax.set_xlim(0, 1)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    headers = [(ax1, "Step 1", ": endpoint samples"), (ax2, "Step 2", ": trimmed envelope"),
               (ax3, "Step 3", ": conformal calibration")]
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    for (ax, step, rest), color in zip(headers, HEADER_COLORS):
        # "Step k" in bold, the rest in regular weight, centered together over the panel title
        b = ax.get_position()
        bold = fig.text(0, 0, step, fontsize=20, color=color, weight="bold", va="bottom")
        reg = fig.text(0, 0, rest, fontsize=20, color=color, va="bottom")
        wb = bold.get_window_extent(fig.canvas.get_renderer()).transformed(inv).width
        wr = reg.get_window_extent(fig.canvas.get_renderer()).transformed(inv).width
        x0 = b.x0 + b.width / 2 - (wb + wr) / 2
        bold.set_position((x0, b.y1 + 0.052))
        reg.set_position((x0 + wb, b.y1 + 0.052))

    for p, q in [((0.468, 0.735), (0.527, 0.735)), ((0.80, 0.50), (0.745, 0.405))]:
        fig.add_artist(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=22, lw=2.2, color="black"))

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "credo_scheme.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print("written", path)


if __name__ == "__main__":
    main()
