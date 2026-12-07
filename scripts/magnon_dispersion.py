import warnings
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

BZ_COLORS = ["#0dcc8c", "#992600", "#1a33ff", "#e69900",
             "#0da6f2", "#8c00bf", "#668000", "#f259bf"]


def get_zone_colors(n, colors=BZ_COLORS):
    """Colour of each of the n Brillouin zones (index 0 = first BZ)."""
    if n > len(colors):
        warnings.warn(f"{n} Brillouin zones but only {len(colors)} colors; colors will repeat.")
    return [colors[j % len(colors)] for j in range(n)]


def zone_of_mode(m, n):
    """Zone index (0 = first BZ) occupied by the signed mode omega_m. Unfolded it
    covers 2m/n <= |x| <= (2m+1)/n (x = ka/pi); if that lies beyond x = 1 it is shifted
    back by 2 (a reciprocal lattice vector 2*pi/a), landing in zone 2n - 2m - 1."""
    return 2 * m if 2 * m < n else 2 * n - 2 * m - 1


def get_mode_colors(n, colors=BZ_COLORS):
    """Colour of each mode omega_m: the colour of the zone it occupies in the signed
    extended-zone scheme. Shared by all plots, so a mode has the same colour everywhere."""
    zone_colors = get_zone_colors(n, colors)
    return [zone_colors[zone_of_mode(m, n)] for m in range(n)]


def save_or_keep(fig, save):
    """If save is a file path, write the figure there and close it so plt.show() skips
    it; if None, leave it open. Saved as SVG (vector) unless the path ends in another
    known extension such as .png."""
    if save is not None:
        save = Path(save)
        if save.suffix.lstrip(".").lower() not in fig.canvas.get_supported_filetypes():
            save = save.with_name(save.name + ".svg")
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, bbox_inches="tight")
        plt.close(fig)


def model(gamma, n, J2=1.0, S=1.0, a=1.0):
    """
    Spiral angle theta = 2*pi/n, and eta = J1/J2 from the classical minimum
    condition eta = -cos(theta) * (4 + gamma / sin(theta)).
    Returns theta, eta and the functions omega(k) and chi(k).
    """
    theta = 2 * np.pi / n
    s0, c0 = np.sin(theta), np.cos(theta)
    eta = -c0 * (4 + gamma / s0)
    eta = 0.0 if abs(eta) < 1e-12 else eta

    J1, D = eta * J2, gamma * J2
    K = (J1 * np.cos(theta) - D * np.sin(theta), J2 * np.cos(2 * theta))
    J = (J1, J2)

    def omega(k):
        A = sum((K[r - 1] + J[r - 1]) * np.cos(r * k * a) - 2 * K[r - 1] for r in (1, 2))
        B = sum((K[r - 1] - J[r - 1]) * np.cos(r * k * a) for r in (1, 2))
        return S * np.sqrt(np.clip(A**2 - B**2, 0, None))

    def chi(k):
        # <chi>_m(q) = 2 S^2 c(q + Q_m),
        # c(k) = (cos(theta) + cos(2 theta)) sin(ka) - cos(theta) sin(2ka)
        c = (np.cos(theta) + np.cos(2 * theta)) * np.sin(k * a) - np.cos(theta) * np.sin(2 * k * a)
        return 2 * S**2 * c

    return theta, eta, omega, chi

def plot_magnon_modes(gamma, n, J2=1.0, S=1.0, a=1.0, num=500, signed = True, title = True,
                      bz_colors=BZ_COLORS, save=None):
    """
    Plot the n magnon modes omega_p(q) = omega(q + 2*pi*p/(n*a)) over the
    first Brillouin zone q in [-pi/(n a), pi/(n a)) of the n-spin unit cell.
    Each mode has the same colour as in plot_magnon_modes_whole (see get_mode_colors).
    If save is a file path, the figure is saved there instead of being shown.
    """
    theta, eta, omega, _ = model(gamma, n, J2, S, a)
    q = np.linspace(-np.pi / (n * a), np.pi / (n * a), num)
    mode_colors = get_mode_colors(n, bz_colors)

    fig, ax = plt.subplots(figsize=(6, 4))
    for p in range(n):
        if signed:
            ax.plot(q * n * a / np.pi, omega(q + np.sign(q)*2 * np.pi * p / (n * a)),
                    color=mode_colors[p], label=fr"$\omega_{{{p}}}$")
        else:
            ax.plot(q * n * a / np.pi, omega(q + 2 * np.pi * p / (n * a)),
                    color=mode_colors[p], label=fr"$\omega_{{{p}}}$")
    ax.set_xlabel(r"$q\;[\frac{\pi}{na}]$")
    ax.set_ylabel(r"$\omega(q)\;[SJ_2]$")
    ax.set_xlim(-1, 1)
    if title:
        ax.set_title(fr"Signed = {signed},  $\theta = 2\pi/{n}$,  $\gamma = {gamma:g}$,  $\eta = {eta:.3g}$")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_or_keep(fig, save)
    return fig, ax

def plot_magnon_modes_whole(gamma, n, J2=1.0, S=1.0, a=1.0, num=500, signed = True, title = True,
                            bz_colors=BZ_COLORS, bz_alpha=0.25, save=None):
    """
    Plot the n magnon modes omega_p(q) = omega(q + 2*pi*p/(n*a)) over the
    first Brillouin zone q in [-pi/(n a), pi/(n a)) of the n-spin unit cell.
    The background is shaded per Brillouin zone (colors bz_colors, opacity bz_alpha).
    Each mode omega_m is drawn in the color of the zone it occupies in the signed
    scheme, and keeps that color when signed=False so the two plots can be compared.
    If save is a file path, the figure is saved there instead of being shown.
    """
    theta, eta, omega, _ = model(gamma, n, J2, S, a)
    q = np.linspace(-np.pi / (n*a), np.pi / (n*a), num)
    v_points = np.arange(-np.pi/a, np.pi/a, np.pi/(n*a))
    fig, ax = plt.subplots(figsize=(6, 4))

    # Shade the Brillouin zones of the n-spin unit cell. The j-th zone is
    # (j-1)*pi/(n a) < |k| < j*pi/(n a), i.e. (j-1)/n < |x| < j/n in units of pi/a,
    # so both of its segments (k < 0 and k > 0) get the same color.
    zone_colors = get_zone_colors(n, bz_colors)
    mode_colors = get_mode_colors(n, bz_colors)
    for j in range(n):
        lo, hi = j / n, (j + 1) / n
        segments = [(-hi, hi)] if j == 0 else [(-hi, -lo), (lo, hi)]
        for x0, x1 in segments:
            ax.axvspan(x0, x1, color=zone_colors[j], alpha=bz_alpha, lw=0, zorder=0)

    def break_at_jumps(x, y, threshold):
        """Insert NaN between consecutive points where |Δx| > threshold."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        idx = np.where(np.abs(np.diff(x)) > threshold)[0] + 1
        return np.insert(x, idx, np.nan), np.insert(y, idx, np.nan)

    for m in range(n):
            if signed:
                k = q+2*np.sign(q)*np.pi*m/(n*a)
            else:
                k = q+2*np.pi*m/(n*a)
            while np.sum(np.where((-np.pi/a<=k) & (k<=np.pi/a), 0, 1)!=0):
                k = np.where(k<=np.pi/a, k, k-2*np.pi/a)
                k = np.where(k>=-np.pi/a, k, k+2*np.pi/a)
            k_breaked, omega_breaked = break_at_jumps(k, omega(k), threshold = 2*(q[1]-q[0]))
            ax.plot(k_breaked * a / np.pi, omega_breaked, color=mode_colors[m],
                    label=fr"$\omega_{{{m}}}$")
    # y runs from 0 to 1 in axes coordinates, i.e. the full height of the plot
    ax.vlines(v_points * a/np.pi, 0, 1, transform=ax.get_xaxis_transform(), colors = "black", linestyles = "dashdot",
              linewidths=0.8, alpha=0.3, zorder=1)
    ax.set_xlabel(r"$k\;[\frac{\pi}{a}]$")
    ax.set_ylabel(r"$\tilde\omega(k)\;[SJ_2]$")
    ax.set_xlim(-1, 1)
    if title:
        ax.set_title(fr"Signed = {signed},  $\theta = 2\pi/{n}$,  $\gamma = {gamma:g}$,  $\eta = {eta:.3g}$")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_or_keep(fig, save)
    return fig, ax

def plot_magnon_modes_chirality(gamma, n, J2=1.0, S=1.0, a=1.0, num=150, cmap="coolwarm", title=True, save=None):
    """
    Same dispersion as plot_magnon_modes, drawn with points whose colour is the
    scalar chirality <chi>_p(q) = 2 S^2 c(q + Q_p) of each mode.
    The colour scale is centred at zero, so white means no chirality.
    If save is a file path, the figure is saved there instead of being shown.
    """
    theta, eta, omega, chi = model(gamma, n, J2, S, a)
    q = np.linspace(-np.pi / (n * a), np.pi / (n * a), num)

    ks = np.concatenate([q + 2 * np.pi * p / (n * a) for p in range(n)])
    qs = np.tile(q, n)
    w, x = omega(ks), chi(ks)

    xmax = np.max(np.abs(x))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-xmax, vmax=xmax)

    fig, ax = plt.subplots(figsize=(6.8, 4))
    sc = ax.scatter(qs * n * a / np.pi, w, c=x, cmap=cmap, norm=norm, s=8, edgecolors="none")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(r"$\langle\chi\rangle_m(q)$")
    ax.set_xlabel(r"$q\;[\frac{\pi}{na}]$")
    ax.set_ylabel(r"$\omega(q)\;[SJ_2]$")
    ax.set_xlim(-1, 1)
    if title:
        ax.set_title(fr"$\theta = 2\pi/{n}$,  $\gamma = {gamma:g}$,  $\eta = {eta:.3g}$")
    fig.tight_layout()
    save_or_keep(fig, save)
    return fig, ax


if __name__ == "__main__":
    gamma = 0.3
    gamma_string = str(gamma).replace(".", "_")
    for n in [3, 4, 5, 6, 7, 8]:
        plot_magnon_modes(gamma=gamma, n=n, signed = True, title = False, save=f"src/Figures/n{n}/magnon_modes_magnetic_signed_gamma{gamma_string}.svg")
        plot_magnon_modes(gamma=gamma, n=n, signed = False, title = False, save=f"src/Figures/n{n}/magnon_modes_magnetic_unsigned_gamma{gamma_string}.svg")
        plot_magnon_modes_whole(gamma=gamma, n=n, signed = True, title = False, save=f"src/Figures/n{n}/magnon_modes_signed_gamma{gamma_string}.svg")
        plot_magnon_modes_whole(gamma=gamma, n=n, signed = False, title = False, save=f"src/Figures/n{n}/magnon_modes_unsigned_gamma{gamma_string}.svg")
        plot_magnon_modes_chirality(gamma=gamma, n=n, title = False, save = f"src/Figures/n{n}/magnon_modes_chirality_gamma{gamma_string}.svg")
    plt.show()
