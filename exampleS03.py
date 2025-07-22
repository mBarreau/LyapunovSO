# %%
from pinn import LyapNN

import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt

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


def inverse_hat(R):
    w1 = tf.reshape(-R[:, 1, 2], (-1, 1))
    w2 = tf.reshape(R[:, 0, 2], (-1, 1))
    w3 = tf.reshape(-R[:, 0, 1], (-1, 1))
    return tf.concat((w1, w2, w3), axis=1)


def R(alpha):  # TODO
    return np.array(
        [[np.cos(alpha), np.sin(alpha)], [-np.sin(alpha), np.cos(alpha)]],
        dtype=np.float32,
    )


# %% PINN Optimizer
T = np.pi / 2 - 0.1  # Sampling space [-T, T]
V = LyapNN(3, [10, 10], hat, inverse_hat, N_phys=1000, T=T, N_s=100, seed=1234)

losses = []

# %%
alpha = np.array([[0.4, 0.2, 0.3], [0, 0, 0]])
R = tf.cast(tf.linalg.expm(hat(alpha)), dtype=tf.float32)
V(R)
V.dt(R)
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

# ALL TODO FROM THERE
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
