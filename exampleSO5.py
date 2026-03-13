# %%
from pinn import LyapNN

import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt

from utils import sample_SO


plt.rcParams["text.usetex"] = True
import tensorflow as tf
import tensorflow_probability as tfp


# %% System
def hat(w):

    ws = [w[:, i].reshape((-1, 1)) for i in range(10)]

    B = ws[0].shape[0]
    zeros = np.zeros((B, 1))

    alpha_ex = np.concatenate(
        [
            zeros,
            ws[0],
            ws[1],
            ws[2],
            ws[3],
            zeros,
            ws[4],
            ws[5],
            ws[6],
            zeros,
            ws[7],
            ws[8],
            zeros,
            ws[9],
            zeros,
        ],
        axis=1,
    )

    L = tfp.math.fill_triangular(alpha_ex, upper=True)

    LT = tf.transpose(L, perm=(0, 2, 1))

    return L - LT


def vee(R):

    if len(R.shape) == 2:  # single matrix
        R = tf.reshape(R, (1, 5, 5))

    comps = []

    for i in range(5):
        for j in range(i + 1, 5):
            comps.append(tf.reshape(R[:, i, j], (-1, 1)))

    return tf.concat(comps, axis=1)


def R(w):
    return expm(hat(w))


# %% PINN Optimizer
D = [(-np.pi, np.pi)] * 10

omega_hat = lambda x: -tf.stop_gradient(
    tf.math.real(tf.linalg.logm(tf.cast(x, tf.complex64)))
)


"""def omega_hat(x):
    if len(x.shape) == 3:
        return -2 * (x - tf.transpose(x, perm=(0, 2, 1)))
    else:
        return -2 * (x - tf.transpose(x))"""

V = LyapNN(5, [20, 20, 20], hat, vee, omega_hat, N_phys=10000, D=D, N_s=100, seed=1234)

losses = []

# %% Train
V.order = 2
losses += V.train(400)
V.order = 4
losses += V.train(200)
V.order = 7
losses += V.train(50)

# %% Plot after training
plt.figure()
plt.plot(losses)
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss value")
plt.grid()

# %% Statistics
V.resample()
tf.reduce_sum(tf.cast(tf.less(V(V.x_tf), 1.0), dtype=tf.float32)).numpy() / V.N_phys


# %%
def simulate(R0, T, dt):
    output = [R0]
    omegas = [np.zeros((10, 1))]
    ts = np.arange(0, T, dt)
    for _ in ts[1:]:
        R = output[-1]
        omegas.append(vee(omega_hat(tf.reshape(R, (-1, 5, 5)))))
        output.append(R @ expm(dt * tf.reshape(hat(omegas[-1].numpy()), (5, 5))))
    return output, omegas, ts


R0s = expm(hat(sample_SO(D, 10)[:, :]))

N = R0s.shape[0]
lyap_trajectories = []
dVdt = []
T = 3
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
