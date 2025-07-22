# %%
from pinn import LyapNN

import numpy as np
import matplotlib.pyplot as plt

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
    return np.array(
        [[np.cos(alpha), np.sin(alpha)], [-np.sin(alpha), np.cos(alpha)]],
        dtype=np.float32,
    )


# %% PINN Optimizer
T = np.pi  # Sampling space [-T, T]
V = LyapNN(2, [10, 10], hat, inverse_hat, N_phys=1000, T=T, N_s=100, seed=1234)

losses = []

# %%
alpha = np.array([[0.4], [0]])
Rs = tf.cast(tf.linalg.expm(hat(alpha)), dtype=tf.float32)
V(Rs)
V.dt(Rs)
V.get_residual()

# %% Train
losses += V.train(1000)

# %% Plot after training
plt.figure()
plt.plot(losses)
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss value")
plt.grid()

plt.figure()
alphas = np.linspace(-T, T, 1000)
Rs = tf.concat([[R(a)] for a in alphas], axis=0)
plt.plot(alphas, V(Rs))
plt.ylabel(r"$V$")
plt.xlabel(r"$\alpha$")
plt.grid()

plt.figure()
plt.plot(alphas, V.dt(Rs))
plt.ylabel(r"$\frac{dV}{dt}$")
plt.xlabel(r"$\alpha$")
plt.grid()

plt.figure()
plt.plot(alphas, V.dt(Rs))
plt.yscale("log")
plt.ylabel(r"$\frac{dV}{dt}$ (log scale)")
plt.xlabel(r"$\alpha$")
plt.grid()

plt.show()
# %%
