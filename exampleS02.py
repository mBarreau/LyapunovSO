# %%
import os

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from pinn import LyapNN

import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt

from utils import colored_circle, linspace_SO, sample_SO, logm_SO_n

plt.rcParams["text.usetex"] = True
import tensorflow as tf
import tensorflow_probability as tfp


# %% System
def hat(alpha):
    zeros = np.zeros((alpha.shape[0], 1))
    alpha_ex = np.concatenate([zeros, alpha, zeros], axis=1)
    L = tfp.math.fill_triangular(alpha_ex, upper=True)
    LT = tf.transpose(L, perm=(0, 2, 1))
    return L - LT


def vee(R):
    return tf.reshape(R[:, 0, 1], (-1, 1))


def R(alpha):
    """
    Compute a batch of 2D rotation matrices for a batch of angles.

    Parameters:
        alpha: (N, 1) ndarray of angles in radians

    Returns:
        (N, 2, 2) ndarray of 2D rotation matrices
    """
    alpha = alpha.reshape(-1)  # Ensure shape is (N,)
    cos_a = np.cos(alpha)
    sin_a = np.sin(alpha)

    # Create batch of rotation matrices
    R_batch = np.stack(
        [np.stack([cos_a, sin_a], axis=-1), np.stack([-sin_a, cos_a], axis=-1)], axis=-2
    )

    return R_batch.astype(np.float32)


# %% PINN Optimizer
D = [(-np.pi, np.pi)]  # Sampling space [-pi, pi]

omega_hat = lambda x: -tf.stop_gradient(logm_SO_n(x))


"""def omega_hat(x):
    if len(x.shape) == 3:
        return -2 * (x - tf.transpose(x, perm=(0, 2, 1)))
    else:
        return -2 * (x - tf.transpose(x))"""


V = LyapNN(2, [20, 10], hat, vee, omega_hat, N_phys=100, D=D, N_s=100, seed=1234)
losses = []

# %%
V.resample()
V.order = 7
R0 = tf.slice(V.x_tf, begin=[0, 0, 0], size=[1, 2, 2])
with tf.GradientTape(watch_accessed_variables=False) as t:
    t.watch(R0)
    r = V(R0)
G = t.gradient(r, R0)

V.order = 2
with tf.GradientTape(watch_accessed_variables=False) as t:
    t.watch(R0)
    r = V(R0)
G2 = t.gradient(r, R0)


delta_t = 1e-5
Omega0 = omega_hat(R0)
Rdot = R0 @ Omega0

Rdot0 = Rdot[0]
print("Gradient directional approx (exp):", tf.reduce_sum(G * Rdot0).numpy())
print("Gradient directional approx (order 2):", tf.reduce_sum(G2 * Rdot0).numpy())

R1 = R0 @ expm(delta_t * Omega0)
l0 = V(R0)
l1 = V(R1)

fd_approx = (l1 - l0) / delta_t
print("Finite difference approx:", fd_approx.numpy())

# %% Train
V.order = 2
losses += V.train(400)
V.order = 7
losses += V.train(100)

# %% Plot after training
plt.figure()
plt.plot(losses)
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss value")
plt.grid()

# %%
directory = "results/SO2/"
os.makedirs(directory, exist_ok=True)

alphas = linspace_SO(D, 1000)
Rs = R(alphas)
alphas = alphas.reshape(-1)

v1 = V(Rs).numpy().flatten()
v2 = V.dtNaN(Rs).numpy().flatten()

r1 = 1.0
r2 = 0.9


neg = plt.cm.winter(np.linspace(0, 1, 128))
pos = plt.cm.autumn(np.linspace(0, 1, 128))
colors = np.vstack((neg, pos))

cmap = LinearSegmentedColormap.from_list("blue_red_split", colors)


values = np.concatenate([v1, v2])

norm = TwoSlopeNorm(vmin=values.min(), vcenter=0, vmax=values.max())


fig, ax = plt.subplots(figsize=(7, 7))

lc1 = colored_circle(ax, alphas, v1, r1, cmap, norm)
lc2 = colored_circle(ax, alphas, v2, r2, cmap, norm)

ax.set_aspect("equal")
ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.1, 1.1)
ax.grid()

cbar = fig.colorbar(lc1, ax=ax)
vmin = values.min()
vmax = values.max()

# more ticks on the negative side
neg_ticks = np.linspace(vmin, 0, 6)  # 6 negative ticks
pos_ticks = np.linspace(0, vmax, 6)[1:]  # fewer positive ticks (skip duplicate 0)

ticks = np.concatenate([neg_ticks, pos_ticks])

cbar.set_ticks(ticks)
# cbar.set_label("Value")

plt.savefig(
    f"{directory}lyapunov_function_and_residual.pdf",
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# %%
plt.figure()
plt.plot(alphas, V.phi(Rs).numpy())
plt.yscale("log")
plt.title("Phi")
plt.show()

plt.figure()
plt.plot(alphas, V.dt(Rs))
plt.yscale("log")
plt.ylabel(r"$\frac{dV}{dt}$ (log scale)")
plt.xlabel(r"$\alpha$")
plt.grid()
plt.show()

# %% Trajectory simulator


def simulate(R0, T, dt):
    output = [R0]
    omegas = [np.zeros((1, 1))]
    ts = np.arange(0, T, dt)
    for _ in ts[1:]:
        R = output[-1]
        omegas.append(vee(omega_hat(tf.reshape(R, (-1, 2, 2)))))
        output.append(R @ expm(dt * tf.reshape(hat(omegas[-1]), (2, 2))))
    return output, omegas, ts


R0s = expm(hat(sample_SO(D, 20)[:, :]))

N = R0s.shape[0]
lyap_trajectories = []
dVdt = []
T = 6
dt = 0.05
for i in range(N):
    R0 = R0s[i, :, :]
    traj, omega, t = simulate(R0s[i, :, :], T, dt)

    # Lyapunov
    lyap_trajectories.append(V(np.array(traj)).numpy().flatten())
    dvdt = V.dt(np.array(traj)).numpy().flatten()
    dVdt.append(dvdt)

plt.figure()
for l in lyap_trajectories:
    plt.plot(t, l)
# plt.yscale("log")
plt.xlabel("Time")
plt.ylabel(r"$V(R(t))$")
plt.grid()
plt.title(rf"Lyapunov function along trajectories")
plt.show()

plt.figure()
for l, dl in zip(lyap_trajectories, dVdt):
    plt.plot(t, dl, alpha=0.7)
    plt.plot(t[0:-1], np.diff(l) / dt, "--", alpha=0.7)
plt.yscale("log")
plt.xlabel("Time")
plt.ylabel(r"$\dot{V}(R(t))$")
plt.grid()
plt.title(rf"Derivative of the Lyapunov function along trajectories")
plt.show()

# %%
