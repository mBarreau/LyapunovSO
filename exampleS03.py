# %%
import os

from pinn import LyapNN

import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt
from utils import contour_plot, linspace_SO, sample_SO
from matplotlib.colors import LinearSegmentedColormap


plt.rcParams["text.usetex"] = True
import tensorflow as tf
import tensorflow_probability as tfp


# %% System
def hat(w):
    w1 = w[:, 0].reshape((-1, 1))
    w2 = w[:, 1].reshape((-1, 1))
    w3 = w[:, 2].reshape((-1, 1))
    zeros = np.zeros((w1.shape[0], 1))
    alpha_ex = np.concatenate([zeros, -w3, w2, zeros, zeros, -w1], axis=1)
    L = tfp.math.fill_triangular(alpha_ex, upper=True)
    LT = tf.transpose(L, perm=(0, 2, 1))
    return L - LT


def vee(R):
    w1 = tf.reshape(-R[:, 1, 2], (-1, 1))
    w2 = tf.reshape(R[:, 0, 2], (-1, 1))
    w3 = tf.reshape(-R[:, 0, 1], (-1, 1))
    return tf.concat((w1, w2, w3), axis=1)


def R(w):  # (phi, theta, psi)
    return expm(hat(w))


def R_on_grid(w):
    N = w[:, 2].shape[0]
    X, Y = np.meshgrid(w[:, 0], w[:, 2])
    X_, Y_ = X.reshape((-1, 1)), Y.reshape((-1, 1))
    E = np.tile(w[:, [1]], [N, 1])
    return R(np.hstack([X_, E, Y_]))


# %% PINN Optimizer
D = [
    (-np.pi, np.pi),
    (-np.pi, np.pi),
    (-np.pi, np.pi),
]
omega_hat = lambda x: -tf.stop_gradient(
    tf.math.real(tf.linalg.logm(tf.cast(x, tf.complex64)))
)


"""def omega_hat(x):
    if len(x.shape) == 3:
        return -2 * (x - tf.transpose(x, perm=(0, 2, 1)))
    else:
        return -2 * (x - tf.transpose(x))"""

V = LyapNN(3, [10, 10], hat, vee, omega_hat, N_phys=100, D=D, N_s=100, seed=1234)

losses = []

# %% Train
losses += V.train(800)
V.order = 7
losses += V.train(200)

# %% Plot after training
plt.figure()
plt.plot(losses)
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss value")
plt.grid()

# %%
directory = "results/SO3/"
os.makedirs(directory, exist_ok=True)
betas = [-np.pi / 2, 0, 0.1]
for beta in betas:
    plt.figure()
    D_ = D.copy()
    D_[1] = (beta, beta)
    w = linspace_SO(D_, 100)
    X, Y = np.meshgrid(w[:, 0], w[:, 2])
    Z = tf.less(np.sqrt(X**2 + Y**2 + beta**2), np.pi - 1e-2)
    Rs = R_on_grid(w).astype(np.float32)
    V_grid = tf.reshape(V(Rs), X.shape)
    NaN = np.nan * tf.ones(V_grid.shape)
    V_grid = tf.where(Z, V_grid, NaN)
    contour_plot(X, Y, V_grid)
    plt.xlabel("$w_1$")
    plt.ylabel("$w_3$")
    plt.title(rf"Lyapunov function at $w_2 = {np.round(beta, 2)}$")
    plt.savefig(
        f"{directory}lyapunov_function_beta_{np.round(beta, 2)}.pdf",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()

    plt.figure()
    colors = np.vstack(
        (plt.cm.winter(np.linspace(0, 1, 128)), plt.cm.autumn(np.linspace(0.0, 1, 128)))
    )
    mymap = LinearSegmentedColormap.from_list("residual_cmap", colors)
    dVdt_grid = tf.reshape(V.dtNaN(Rs), X.shape)
    dVdt_grid = tf.where(Z, dVdt_grid, NaN)
    contour_plot(X, Y, dVdt_grid, cmap=mymap, normalize=False)
    plt.xlabel("$w_1$")
    plt.ylabel("$w_3$")
    plt.title(rf"Lyapunov Residual at $w_2 = {np.round(beta, 2)}$")
    plt.savefig(
        f"{directory}lyapunov_residual_beta_{np.round(beta, 2)}.pdf",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()


# %%
def simulate(R0, T, dt):
    output = [R0]
    omegas = [np.zeros((3, 1))]
    ts = np.arange(0, T, dt)
    for _ in ts[1:]:
        R = output[-1]
        omegas.append(vee(omega_hat(tf.reshape(R, (-1, 3, 3)))))
        output.append(R @ expm(dt * tf.reshape(hat(omegas[-1].numpy()), (3, 3))))
    return output, omegas, ts


R0s = expm(hat(sample_SO(D, 10)[:, :]))

N = R0s.shape[0]
lyap_trajectories = []
dVdt = []
T = 4
dt = 0.05
for i in range(N):
    R0 = R0s[i, :, :]

    if V(R0.reshape(1, *R0.shape)) >= V.d:
        continue

    traj, omega, t = simulate(R0s[i, :, :], T, dt)

    # Lyapunov
    lyap_trajectories.append(V(np.array(traj)).numpy().flatten())
    dvdt = V.dt(np.array(traj)).numpy().flatten()
    dVdt.append(dvdt)

plt.figure()
for l in lyap_trajectories:
    plt.plot(t, l)
# plt.yscale("log")
plt.xlabel("Time (t)")
plt.ylabel(r"$V(R(t))$")
plt.grid()
plt.title(rf"Lyapunov function along trajectories")
plt.savefig(
    f"{directory}lyapunov_trajectories.pdf",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

plt.figure()
for l, dl in zip(lyap_trajectories, dVdt):
    plt.plot(t, dl, alpha=0.7)
    plt.plot(t[0:-1], np.diff(l) / dt, "--", alpha=0.7)
plt.yscale("log")
plt.xlabel("Time (t)")
plt.ylabel(r"$\dot{V}(R(t))$")
plt.grid()
plt.title(rf"Derivative of the Lyapunov function along trajectories")
plt.show()
# %%
