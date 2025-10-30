# %%
from pinn import LyapNN

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from utils import disk_plot, linspace_SO
from matplotlib.colors import LinearSegmentedColormap


plt.rcParams["text.usetex"] = True
import tensorflow as tf
import tensorflow_probability as tfp


# %% System
def hat(alpha):
    alpha1 = alpha[:, 0].reshape((-1, 1))
    alpha2 = alpha[:, 1].reshape((-1, 1))
    alpha3 = alpha[:, 2].reshape((-1, 1))
    zeros = np.zeros((alpha1.shape[0], 1))
    alpha_ex = np.concatenate([zeros, -alpha3, alpha2, zeros, zeros, -alpha1], axis=1)
    L = tfp.math.fill_triangular(alpha_ex, upper=True)
    LT = tf.transpose(L, perm=(0, 2, 1))
    return L - LT


def vee(R):
    w1 = tf.reshape(-R[:, 1, 2], (-1, 1))
    w2 = tf.reshape(R[:, 0, 2], (-1, 1))
    w3 = tf.reshape(-R[:, 0, 1], (-1, 1))
    return tf.concat((w1, w2, w3), axis=1)


def R(alpha):  # (phi, theta, psi)
    rot = Rotation.from_euler("zyx", alpha)  # expects shape (N, 3)
    return rot.as_matrix().astype(np.float32)


# %% PINN Optimizer
D = [
    (0, 2 * np.pi),
    (-np.pi / 2, np.pi / 2),
    (0, 2 * np.pi),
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
losses += V.train(3000)

# %% Plot after training
plt.figure()
plt.plot(losses)
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss value")
plt.grid()

# %%
betas = [-np.pi / 2, 0, np.pi / 2]
# betas = [0]
for beta in betas:
    plt.figure()
    alphas = linspace_SO(D, 1000)
    alphas[:, 1] = beta
    Rs = R(alphas)
    disk_plot(alphas, V(Rs).numpy())
    plt.title(rf"Lyapunov function at $\beta = {beta}$")
    plt.show()

    plt.figure()
    colors = np.vstack(
        (plt.cm.winter(np.linspace(0, 1, 128)), plt.cm.autumn(np.linspace(0.0, 1, 128)))
    )
    mymap = LinearSegmentedColormap.from_list("residual_cmap", colors)
    dVdt = V.dt(Rs).numpy()
    disk_plot(alphas, dVdt, cmap=mymap, normalize=False)
    plt.title(rf"Lyapunov Residual at $\beta = {beta}$")
    plt.show()

# %%
