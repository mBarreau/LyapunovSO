# %%
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from pinn import LyapNN

import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt

from utils import circle_plot, linspace_SO, sample_SO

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
    return -tf.reshape(R[:, 0, 1], (-1, 1))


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
omega_hat = lambda x: -tf.stop_gradient(
    tf.math.real(tf.linalg.logm(tf.cast(x, tf.complex64)))
)


def omega_hat(x):
    if len(x.shape) == 3:
        return -2 * (x - tf.transpose(x, perm=(0, 2, 1)))
    else:
        return -2 * (x - tf.transpose(x))


V = LyapNN(2, [10, 10], hat, vee, omega_hat, N_phys=100, D=D, N_s=100, seed=1234)
losses = []

# %% Train
losses += V.train(3000)

# %% Plot after training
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
plt.show()

colors = np.vstack(
    (plt.cm.winter(np.linspace(0, 1, 128)), plt.cm.autumn(np.linspace(0.0, 1, 128)))
)
mymap = LinearSegmentedColormap.from_list("residual_cmap", colors)
circle_plot(alphas, V.dtNaN(Rs).numpy(), cmap=mymap, normalize=False)
plt.title("Lyapunov derivative")
plt.show()

norm = TwoSlopeNorm(vmin=0, vcenter=0.5, vmax=1)
circle_plot(alphas, V.ROA(Rs).numpy(), cmap="seismic", norm=norm)
plt.title("ROA")
plt.show()

plt.figure()
circle_plot(alphas, V.dtNaN(Rs).numpy(), cmap="seismic")
plt.title("Constraint")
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
    ts = np.arange(0, T, dt)
    for _ in ts[1:]:
        R = output[-1]
        output.append(R @ expm(dt * omega_hat(R)))
    return output, ts


R0s = expm(hat(sample_SO(D, 5)))

N = R0s.shape[0]
lyap_trajectories = []
T = 10
dt = 0.01
for i in range(N):
    R0 = R0s[i, :, :]
    traj, t = simulate(R0s[i, :, :], T, dt)
    lyap_trajectories.append(V(np.array(traj)).numpy().flatten())

plt.figure()
for lyap_trajectory in lyap_trajectories:
    plt.plot(t, lyap_trajectory)
    plt.yscale("log")

# %%
