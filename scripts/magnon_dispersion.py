import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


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

def plot_magnon_modes(gamma, n, J2=1.0, S=1.0, a=1.0, num=500, signed = True):
    """
    Plot the n magnon modes omega_p(q) = omega(q + 2*pi*p/(n*a)) over the
    first Brillouin zone q in [-pi/(n a), pi/(n a)) of the n-spin unit cell.
    """
    theta, eta, omega, _ = model(gamma, n, J2, S, a)
    q = np.linspace(-np.pi / (n * a), np.pi / (n * a), num)

    fig, ax = plt.subplots(figsize=(6, 4))
    for p in range(n):
        if signed:
            ax.plot(q * n * a / np.pi, omega(q + np.sign(q)*2 * np.pi * p / (n * a)), label=fr"$\omega_{{{p}}}$")
        else:
            ax.plot(q * n * a / np.pi, omega(q + 2 * np.pi * p / (n * a)), label=fr"$\omega_{{{p}}}$")
    ax.set_xlabel(r"$q\,na/\pi$")
    ax.set_ylabel(r"$\omega(q)$")
    ax.set_xlim(-1, 1)
    ax.set_title(fr"Signed = {signed},  $\theta = 2\pi/{n}$,  $\gamma = {gamma:g}$,  $\eta = {eta:.3g}$")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig, ax

def plot_magnon_modes_whole(gamma, n, J2=1.0, S=1.0, a=1.0, num=500, signed = True):
    """
    Plot the n magnon modes omega_p(q) = omega(q + 2*pi*p/(n*a)) over the
    first Brillouin zone q in [-pi/(n a), pi/(n a)) of the n-spin unit cell.
    """
    theta, eta, omega, _ = model(gamma, n, J2, S, a)
    q = np.linspace(-np.pi / (n*a), np.pi / (n*a), num)
    k = np.linspace(-np.pi/a, np.pi/a, num)
    v_points = np.arange(-np.pi/a, np.pi/a, np.pi/(n*a))
    omega_all = omega(k)
    fig, ax = plt.subplots(figsize=(6, 4))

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
            ax.plot(k_breaked * a / np.pi, omega_breaked, label=fr"$\omega_{{{m}}}$")
    ax.vlines(v_points * a/np.pi, np.min(omega_all), np.max(omega_all), colors = "black", linestyles = "dashdot")
    ax.set_xlabel(r"$q\,a/\pi$")
    ax.set_ylabel(r"$\tilde\omega(k)$")
    ax.set_xlim(-1, 1)
    ax.set_title(fr"Signed = {signed},  $\theta = 2\pi/{n}$,  $\gamma = {gamma:g}$,  $\eta = {eta:.3g}$")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig, ax

def plot_magnon_modes_chirality(gamma, n, J2=1.0, S=1.0, a=1.0, num=150, cmap="coolwarm"):
    """
    Same dispersion as plot_magnon_modes, drawn with points whose colour is the
    scalar chirality <chi>_p(q) = 2 S^2 c(q + Q_p) of each mode.
    The colour scale is centred at zero, so white means no chirality.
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
    ax.set_xlabel(r"$q\,na/\pi$")
    ax.set_ylabel(r"$\omega(q)$")
    ax.set_xlim(-1, 1)
    ax.set_title(fr"$\theta = 2\pi/{n}$,  $\gamma = {gamma:g}$,  $\eta = {eta:.3g}$")
    fig.tight_layout()
    return fig, ax


if __name__ == "__main__":
    n = 6
    gamma = 1
    plot_magnon_modes(gamma=gamma, n=n, signed = True)
    plot_magnon_modes(gamma=gamma, n=n, signed = False)
    plot_magnon_modes_whole(gamma=gamma, n=n, signed = True)
    plot_magnon_modes_whole(gamma=gamma, n=n, signed = False)
    #plot_magnon_modes_chirality(gamma=gamma, n=n)
    plt.show()
