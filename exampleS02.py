# %%
from matplotlib.colors import LinearSegmentedColormap
from pinn import LyapNN

import numpy as np
import matplotlib.pyplot as plt

from utils import circle_plot, linspace_SO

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


def inverse_hat(R):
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
T = [(-np.pi, np.pi)]  # Sampling space [-T, T]
V = LyapNN(2, [10, 10], hat, inverse_hat, N_phys=1000, T=T, N_s=100, seed=1234)
losses = []

# %% Train
losses += V.train(200)

# %% Plot after training
plt.figure()
plt.plot(losses)
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss value")
plt.grid()

plt.figure()
alphas = linspace_SO(T, 1000)
Rs = R(alphas)
circle_plot(alphas, V(Rs).numpy())
plt.title("Lyapunov function")
plt.show()

colors = np.vstack(
    (plt.cm.winter(np.linspace(0, 1, 128)), plt.cm.autumn(np.linspace(0.0, 1, 128)))
)
mymap = LinearSegmentedColormap.from_list("residual_cmap", colors)
circle_plot(alphas, V.dt(Rs).numpy(), cmap=mymap, normalize=False)
plt.title("Lyapunov residual")
plt.show()

plt.figure()
plt.plot(alphas, V.dt(Rs))
plt.yscale("log")
plt.ylabel(r"$\frac{dV}{dt}$ (log scale)")
plt.xlabel(r"$\alpha$")
plt.grid()

plt.show()
# %%
