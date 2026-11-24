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


def plot_magnon_modes(gamma, n, J2=1.0, S=1.0, a=1.0, num=500):
    """
    Plot the n magnon modes omega_p(q) = omega(q + 2*pi*p/(n*a)) over the
    first Brillouin zone q in [-pi/(n a), pi/(n a)) of the n-spin unit cell.
    """
    theta, eta, omega, _ = model(gamma, n, J2, S, a)
    q = np.linspace(-np.pi / (n * a), np.pi / (n * a), num)

    fig, ax = plt.subplots(figsize=(6, 4))
    for p in range(n):
        ax.plot(q * n * a / np.pi, omega(q + 2 * np.pi * p / (n * a)), label=fr"$\omega_{{{p}}}$")
    ax.set_xlabel(r"$q\,na/\pi$")
    ax.set_ylabel(r"$\omega(q)$")
    ax.set_xlim(-1, 1)
    ax.set_title(fr"$\theta = 2\pi/{n}$,  $\gamma = {gamma:g}$,  $\eta = {eta:.3g}$")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig, ax

def plot_magnon_mode_whole(gamma, n, J2=1.0, S=1.0, a=1.0, num=500):
    """
    Plot the n magnon modes omega_p(q) = omega(q + 2*pi*p/(n*a)) over the
    first Brillouin zone q in [-pi/(n a), pi/(n a)) of the n-spin unit cell.
    """
    theta, eta, omega, _ = model(gamma, n, J2, S, a)
    k = np.linspace(-np.pi / (a), np.pi / (a), num)
    v_points = np.arange(-np.pi/a, np.pi/a, np.pi/(n*a))
    omega = omega(k)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k * a / np.pi, omega, label=r"$\omega$")
    ax.vlines(v_points * a/np.pi, np.min(omega), np.max(omega), colors = "black", linestyles = "dashdot")
    ax.set_xlabel(r"$q\,a/\pi$")
    ax.set_ylabel(r"$\omega(k)$")
    ax.set_xlim(-1, 1)
    ax.set_title(fr"$\theta = 2\pi/{n}$,  $\gamma = {gamma:g}$,  $\eta = {eta:.3g}$")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig, ax

def plot_magnon_mode_signed(gamma, n, J2=1.0, S=1.0, a=1.0, num=500):
    """
    Plot the n magnon modes omega_p(q) = omega(q + 2*pi*p/(n*a)) over the
    first Brillouin zone q in [-pi/(n a), pi/(n a)) of the n-spin unit cell.
    """
    theta, eta, omega, _ = model(gamma, n, J2, S, a)
    q = np.linspace(-np.pi / (n * a), np.pi / (n * a), num)

    fig, ax = plt.subplots(figsize=(6, 4))
    for p in range(n):
        ax.plot(q * n * a / np.pi, omega(q + np.sign(q)*2 * np.pi * p / (n * a)), label=fr"$\omega_{{{p}}}$")
    ax.set_xlabel(r"$q\,na/\pi$")
    ax.set_ylabel(r"$\omega(q)$")
    ax.set_xlim(-1, 1)
    ax.set_title(fr"$\theta = 2\pi/{n}$,  $\gamma = {gamma:g}$,  $\eta = {eta:.3g}$")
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
    n = 5
    gamma = 1
    plot_magnon_mode_signed(gamma = gamma, n = n)
    plot_magnon_modes(gamma=gamma, n=n)
    plot_magnon_mode_whole(gamma=gamma, n =n)
    #plot_magnon_modes_chirality(gamma=gamma, n=n)
    plt.show()
