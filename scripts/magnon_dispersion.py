import numpy as np
import matplotlib.pyplot as plt


def plot_magnon_modes(gamma, m, n, J2=1.0, S=1.0, a=1.0, num=500):
    """
    Plot the n magnon modes omega_p(q) = omega(q + 2*pi*p/(n*a)) over the
    first Brillouin zone q in [-pi/(n a), pi/(n a)) of the n-spin unit cell,
    for the spiral angle theta = 2*pi*m/n and gamma = D/J2.

    eta = J1/J2 follows from the classical minimum condition
        eta = -cos(theta) * (4 + gamma / sin(theta)).
    """
    theta = 2 * np.pi * m / n
    s0, c0 = np.sin(theta), np.cos(theta)
    eta = -c0 * (4 + gamma / s0)

    J1, D = eta * J2, gamma * J2
    K = (J1 * np.cos(theta) - D * np.sin(theta), J2 * np.cos(2 * theta))
    J = (J1, J2)

    def omega(k):
        A = sum((K[r - 1] + J[r - 1]) * np.cos(r * k * a) - 2 * K[r - 1] for r in (1, 2))
        B = sum((K[r - 1] - J[r - 1]) * np.cos(r * k * a) for r in (1, 2))
        return S * np.sqrt(np.clip(A**2 - B**2, 0, None))

    q = np.linspace(-np.pi / (n * a), np.pi / (n * a), num)

    fig, ax = plt.subplots(figsize=(6, 4))
    for p in range(n):
        ax.plot(q * n * a / np.pi, omega(q + 2 * np.pi * p / (n * a)), label=fr"$\omega_{{{p}}}$")
    ax.set_xlabel(r"$q\,na/\pi$")
    ax.set_ylabel(r"$\omega(q)$")
    ax.set_xlim(-1, 1)
    ax.set_title(fr"$\theta = 2\pi\cdot {m}/{n}$,  $\gamma = {gamma:g}$,  $\eta = {eta:.3g}$")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    plt.show()
    return fig, ax


if __name__ == "__main__":
    plot_magnon_modes(gamma=0.3, m=1, n=5)