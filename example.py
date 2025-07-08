# %%
from pinn import LyapNN

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["text.usetex"] = True
import tensorflow as tf


# %% System
def hat(a):
    return tf.constant([[0, -a], [a, 0]], dtype=tf.float32)


def inverse_hat(R):
    return -tf.reshape(R[:, 0, 1], (-1, 1))


def R(alpha):
    return np.array(
        [[np.cos(alpha), np.sin(alpha)], [-np.sin(alpha), np.cos(alpha)]],
        dtype=np.float32,
    )


# %% PINN Optimizer
pinn = LyapNN([20, 20, 20], hat, inverse_hat, N_phys=100, T=np.pi, seed=1234)

losses = []
weights = []

# %% Train
loss, weight = pinn.train(200)
losses += loss
weights += weight

# %% Plot after training
plt.figure()
plt.plot(losses)
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss value")
plt.grid()

plt.figure()
plt.plot(weights)
plt.xlabel("Epoch")
plt.ylabel("Weight value")
plt.grid()

plt.figure()
alphas = np.linspace(-np.pi, np.pi, 1000)
Rs = tf.concat([[R(a)] for a in alphas], axis=0)
V = pinn(Rs)
plt.plot(alphas, V)
plt.grid()

plt.figure()
plt.plot(alphas, pinn.get_residual(Rs))
plt.grid()
# %%
