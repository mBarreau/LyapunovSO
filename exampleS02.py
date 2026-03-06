# %%
import os

from matplotlib.colors import LinearSegmentedColormap
from pinn import LyapNN

import numpy as np
from scipy.linalg import expm, logm
import matplotlib.pyplot as plt

from utils import circle_plot, linspace_SO, sample_SO, logm_SO_n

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

# omega_hat = lambda x: -tf.stop_gradient(logm_SO_n(x))


def omega_hat(x):
    if len(x.shape) == 3:
        return -2 * (x - tf.transpose(x, perm=(0, 2, 1)))
    else:
        return -2 * (x - tf.transpose(x))


V = LyapNN(2, [20, 10], hat, vee, omega_hat, N_phys=100, D=D, N_s=100, seed=1234)
losses = []

# %%
V.resample()
R0 = tf.slice(V.x_tf, begin=[0, 0, 0], size=[1, 2, 2])
with tf.GradientTape(watch_accessed_variables=False) as t:
    t.watch(R0)
    r = logm_SO_n(R0)
    l = tf.reduce_mean(tf.linalg.norm(r, axis=(1, 2)))
G = t.gradient(l, R0)

delta_t = 1e-5
Omega0 = omega_hat(R0)
Rdot = R0 @ Omega0

Rdot0 = Rdot[0]
print("Gradient directional approx:", tf.reduce_sum(G * Rdot0).numpy())

R1 = R0 @ expm(delta_t * Omega0)
l0 = tf.reduce_mean(tf.linalg.norm(logm_SO_n(R0), axis=(1, 2)))
l1 = tf.reduce_mean(tf.linalg.norm(logm_SO_n(R1), axis=(1, 2)))

fd_approx = (l1 - l0) / delta_t
print("Finite difference approx:", fd_approx.numpy())

# %%
with tf.GradientTape(watch_accessed_variables=False) as t:
    t.watch(V.x_tf)
    V_ = V(V.x_tf)
grads = t.gradient(V_, V.x_tf)

# %% Train
losses += V.train(1000)

# %% Plot after training
directory = "results/SO2/"
os.makedirs(directory, exist_ok=True)

plt.figure()
plt.plot(losses)
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss value")
plt.grid()

plt.figure()
alphas = linspace_SO(D, 1000)
Rs = R(alphas)
circle_plot(alphas, V(Rs).numpy())
plt.title("Lyapunov function")
plt.savefig(
    f"{directory}lyapunov_function.pdf",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

colors = np.vstack(
    (plt.cm.winter(np.linspace(0, 1, 128)), plt.cm.autumn(np.linspace(0.0, 1, 128)))
)
mymap = LinearSegmentedColormap.from_list("residual_cmap", colors)
circle_plot(alphas, V.dtNaN(Rs).numpy(), cmap=mymap, normalize=False)
plt.title("Lyapunov residual")
plt.savefig(
    f"{directory}lyapunov_residual.pdf",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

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


R0s = expm(hat(sample_SO(D, 2)[:, :]))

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
