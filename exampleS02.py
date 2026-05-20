# %%
import pickle
import os

from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, LogNorm
from pinn import LyapNN

import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt
from tqdm import tqdm

from utils import colored_circle, linspace_SO, sample, sample_SO, logm_SO_n

plt.rcParams["text.usetex"] = True
import tensorflow as tf
import tensorflow_probability as tfp

directory = "results/SO2/"
os.makedirs(directory, exist_ok=True)


# %% System
def hat(alpha):
    zeros = np.zeros((alpha.shape[0], 1))
    alpha_ex = np.concatenate([zeros, alpha, zeros], axis=1)
    L = tfp.math.fill_triangular(alpha_ex, upper=True)
    LT = tf.transpose(L, perm=(0, 2, 1))
    return tf.cast(L - LT, dtype=tf.float32)


def vee(R):
    return tf.cast(tf.reshape(R[:, 0, 1], (-1, 1)), dtype=tf.float32)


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
D = [(-np.pi / 2, np.pi / 2)]  # Sampling space [-pi, pi]

"""D_ss = [[-2.5, 2.5], [-4, 4]]
mu = 2.0
ss = lambda x1, x2, u: tf.squeeze(
    tf.stack([[-x2], [x1 - u - mu * (1 - tf.square(x1 - u)) * x2]])
)"""

D_ss = [[-2, 2]]
ss = lambda x, u: tf.expand_dims(-x + tf.square(x) + u, axis=0)

# omega_hat = lambda x: -tf.stop_gradient(logm_SO_n(x))


def omega_hat(x):
    if len(x.shape) == 3:
        return -2 * (x - tf.transpose(x, perm=(0, 2, 1)))
    else:
        return -2 * (x - tf.transpose(x))


V = LyapNN(
    2,
    [30, 10, 5],
    hat,
    vee,
    omega_hat,
    ss=ss,
    N_phys=200,
    D=D,
    D_ss=D_ss,
    N_s=100,
    seed=1234,
)
losses = []

# %%
V(V.x1_tf, V.x2_tf)

# %%
V.resample()
V.order = 7
R0 = tf.slice(V.x1_tf, begin=[0, 0, 0], size=[1, 2, 2])
x0 = tf.ones((1, len(D_ss)), dtype=V.N.dtype)
with tf.GradientTape(watch_accessed_variables=False) as t:
    t.watch(R0)
    r = V(R0, x0)
G = t.gradient(r, R0)
with tf.GradientTape(watch_accessed_variables=False) as t:
    t.watch(x0)
    r = V(R0, x0)
G_ = t.gradient(r, x0)

V.order = 2
with tf.GradientTape(watch_accessed_variables=False) as t:
    t.watch(R0)
    r = V(R0, x0)
G2 = t.gradient(r, R0)
with tf.GradientTape(watch_accessed_variables=False) as t:
    t.watch(x0)
    r = V(R0, x0)
G2_ = t.gradient(r, x0)


delta_t = 1e-5
# Omega0 = omega_hat(R0)
Omega0 = hat(x0)
Rdot = R0 @ Omega0
Rdot0 = Rdot[0]

f_val = tf.reshape(ss(x0[0, 0], vee(omega_hat(R0))[0, 0]), x0.shape)  # [1, D_ss]
G_exp = tf.reduce_sum(G[0] * Rdot0) + tf.reduce_sum(tf.multiply(G_, f_val))
G_approx = tf.reduce_sum(G2[0] * Rdot0) + tf.reduce_sum(tf.multiply(G2_, f_val))

print("Gradient directional approx (exp):", G_exp.numpy())
print("Gradient directional approx (order 2):", G_approx.numpy())

R1 = R0 @ expm(delta_t * Omega0[0].numpy())
u0 = vee(omega_hat(R0))[0, 0]
f0 = ss(x0[0, 0], u0)
x1 = x0 + delta_t * tf.reshape(f0, x0.shape)
l0 = V(R0, x0)
l1 = V(R1, x1)

fd_approx = (l1 - l0) / delta_t
print("Finite difference approx:", fd_approx.numpy())
print("Time derivative:", V.dt(R0, x0).numpy())

# %% Set data

try:
    with open("SO2.pickle", "rb") as handle:
        d = pickle.load(handle)
        R_0 = R(np.array(d["alpha"]).reshape(-1, 1))
        omega_0 = np.array(d["omega"]).reshape(-1, 1)
        Vm = np.array(d["Vm"]).reshape(-1, 1)
    V.set_data(R_0, omega_0, [np.tanh(0.2 * v) for v in Vm])
except FileNotFoundError:
    pass

# %% Train

# V.order = 2
# V.lambda1 = 0.0
# V.lambda2 = 1.0
# losses += V.train(100)

V.order = 2
V.lambda1 = 1.0
V.lambda2 = 0.0
losses += V.train(300)

V.order = 4
V.lambda1 = 1.0
V.lambda2 = 0.0
losses += V.train(300)

V.order = 7
V.lambda2 = 0.0
losses += V.train(600)

# %% Plot after training
plt.figure()
plt.plot(losses)
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss value")
plt.grid()

# %% Contour plot over D x D_ss
n_grid = 100

alphas_grid = np.linspace(D[0][0], D[0][1], n_grid)
omegas_grid = np.linspace(D_ss[0][0], D_ss[0][1], n_grid)

AA, OO = np.meshgrid(alphas_grid, omegas_grid)  # each [n_grid, n_grid]

# Flatten and build inputs
alphas_flat = AA.flatten().reshape(-1, 1)  # [n_grid^2, 1]
omegas_flat = OO.flatten().reshape(-1, 1)  # [n_grid^2, 1]

Rs_grid = R(alphas_flat)  # [n_grid^2, 2, 2]
Os_grid = omegas_flat.astype(np.float32)  # [n_grid^2, 1]

# Evaluate V and dV/dt
V_vals = V(Rs_grid, Os_grid).numpy().reshape(n_grid, n_grid)
phi_vals = V.phi(Rs_grid, Os_grid).numpy().reshape(n_grid, n_grid)
dV_vals = V.dt(Rs_grid, Os_grid).numpy().reshape(n_grid, n_grid)

# Plot
# V contour
fig, ax = plt.subplots(figsize=(7, 5))
# norm = LogNorm(vmin=V_vals.min() + 1e-6, vmax=V_vals.max())
cf1 = ax.contourf(AA, OO, V_vals, levels=50, cmap="rainbow")
ax.contour(AA, OO, V_vals, levels=50, colors="k", linewidths=0.3, alpha=0.4)
ax.contour(AA, OO, V_vals, levels=[V.d - 1e-5], colors="k", linewidths=1.5)
fig.colorbar(cf1, ax=ax)
plt.yscale("linear")
plt.xlabel(r"$\omega$")
plt.ylabel(r"$x$")
# plt.title(r"$V(\alpha, \omega)$")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{directory}contour_V.pdf", dpi=300, bbox_inches="tight")
plt.show()

# phi
fig, ax = plt.subplots(figsize=(7, 5))
cf1 = ax.contourf(AA, OO, phi_vals, levels=50, cmap="rainbow")
ax.contour(AA, OO, phi_vals, levels=50, colors="k", linewidths=0.3, alpha=0.4)
fig.colorbar(cf1, ax=ax)
plt.yscale("linear")
ax.set_xlabel(r"$\alpha$")
ax.set_ylabel(r"$\omega$")
ax.set_title(r"$\phi(\alpha, \omega)$")
ax.grid(True, alpha=0.3)
plt.tight_layout()
# plt.savefig(f"{directory}contour_V.pdf", dpi=300, bbox_inches='tight')
plt.show()

# dV/dt contour
fig, ax = plt.subplots(figsize=(7, 5))
vmax = max(0, dV_vals.max())
vmin = dV_vals.min()

neg = plt.cm.winter(np.linspace(0, 1, 128))
pos = plt.cm.autumn(np.linspace(0, 1, 128))
cmap = LinearSegmentedColormap.from_list("blue_red_split", np.vstack((neg, pos)))

norm = TwoSlopeNorm(vmin=vmin - 1e-5, vcenter=0, vmax=vmax + 1e-5)

cf2 = ax.contourf(AA, OO, dV_vals, levels=50, cmap=cmap, norm=norm)

ax.scatter(V.alpha_tf, V.x2_tf, color="black", s=10, label="Sampled points")
ax.contour(AA, OO, V_vals, levels=[V.d - 1e-5], colors="k", linewidths=1.5)
fig.colorbar(cf2, ax=ax)
plt.xlabel(r"$\omega$")
plt.ylabel(r"$x$")
# ax.set_title(r"$\dot{V}(\alpha, \omega)$")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{directory}contour_dVdt.pdf", dpi=300, bbox_inches="tight")
plt.show()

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


def extract_alpha(traj):
    Rs = tf.reshape(np.array(traj), (-1, 2, 2))
    return vee(logm_SO_n(Rs)).numpy().flatten()  # [T]


phi = lambda x1, x2: x1**2 + x2**2


def simulate(R0, omega0, T, dt):
    output = [R0]
    # omega0 = tf.zeros((len(D_ss), 1))
    # omega0 = tf.constant([[1.5]], dtype=tf.float32)
    omegas = [omega0]
    V_m = tf.constant([[0.0]])
    ts = np.arange(0, T, dt)
    for _ in ts[1:]:
        R = output[-1]
        omega = omegas[-1]
        u = vee(omega_hat(tf.reshape(R, (-1, 2, 2)))).numpy()[0, 0]

        # domega = ss(omega[0][0], omega[1][0], u)
        domega = ss(omega[0][0], u)
        omega_ = omega + dt * tf.expand_dims(domega, axis=1)
        R_ = R @ expm(dt * tf.reshape(hat(omegas[-1][0:1, :]), (2, 2)))

        if omega_[0, 0] > D_ss[0][1] or omega_[0, 0] < D_ss[0][0]:
            print(f"Warning: omega out of bounds: {omega_}")
            break

        omegas.append(omega_)
        output.append(R_)

    return output, omegas, ts, V_m


N = 10

R0s = R(sample_SO(D, N, seed=1234)[:, :])
omega0s = sample(D_ss, N, seed=123)

lyap_trajectories = []
Vm = []
dVdt = []
alpha_trajs = []
omega_trajs = []
alpha_0 = []
omega_0 = []
T = 30
dt = 0.05

try:
    with open("SO2.pickle", "rb") as handle:
        d = pickle.load(handle)
        alpha_0_ = d["alpha"]
        omega_0_ = d["omega"]
        Vm_ = d["Vm"]
        N_ = len(alpha_0_)
except FileNotFoundError:
    alpha_0_ = []
    omega_0_ = []
    Vm_ = []
    N_ = 0

for i in tqdm(range(N)):
    # if i < N_:
    #    continue
    R0 = R0s[i, :, :]
    traj, omega, t, V_m = simulate(R0s[i, :, :], omega0s[i : (i + 1), :], T, dt)

    alpha_trajs.append(extract_alpha(np.array(traj)))
    omega_trajs.append(np.array(omega)[:, :, 0])

    alpha_0.append(alpha_trajs[-1][0])
    omega_0.append(omega[0][0, 0])
    V_m = V_m.numpy()[0, 0]
    Vm.append(V_m if not np.isnan(V_m) else np.inf)

    # Lyapunov
    lyap_trajectories.append(
        V(np.array(traj), np.array(omega)[:, :, 0]).numpy().flatten()
    )
    # dvdt = V.dt(np.array(traj), np.array(omega)[:, :, 0]).numpy().flatten()
    # dVdt.append(dvdt)

if N_ < N:
    with open("SO2.pickle", "wb") as handle:
        pickle.dump(
            {
                "alpha": alpha_0_ + alpha_0,
                "omega": omega_0_ + omega_0,
                "Vm": Vm_ + Vm,
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

# %%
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
colors = cm.hsv(np.linspace(0, 1, N, endpoint=False))
for l, dl, c in zip(lyap_trajectories, dVdt, colors):
    plt.plot(t, dl, color=c, alpha=0.7)
    plt.plot(t[0:-1], np.diff(l) / dt, color=c, linestyle="--", alpha=0.7)
plt.yscale("log")
plt.xlabel("Time")
plt.ylabel(r"$\dot{V}(R(t))$")
plt.grid()
plt.title(rf"Derivative of the Lyapunov function along trajectories")
plt.show()

plt.figure()
cf1 = plt.contourf(AA, OO, V_vals, levels=50, cmap="rainbow")
plt.contour(AA, OO, V_vals, levels=50, colors="k", linewidths=0.3, alpha=0.4)
plt.contour(AA, OO, V_vals, levels=[V.d - 1e-5], colors="k", linewidths=1.5)
for alpha_t, omega_t in zip(alpha_trajs, omega_trajs):
    plt.plot(alpha_t, omega_t, color="white", alpha=0.8, linewidth=0.5)
plt.xlim(D[0][0], D[0][1])
plt.ylim(D_ss[0][0], D_ss[0][1])
fig.colorbar(cf1)
plt.xlabel(r"$\omega$")
plt.ylabel(r"$x$")
# plt.title(r"$V(\alpha, \omega)$")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{directory}contour_V_with_traj.pdf", dpi=300, bbox_inches="tight")
plt.show()

# %%
with open("SO2.pickle", "rb") as handle:
    d = pickle.load(handle)
    alpha_0 = d["alpha"]
    omega_0 = d["omega"]
    Vm = d["Vm"]

plt.figure()
sc = plt.scatter(alpha_0, omega_0, c=[np.tanh(0.2 * v) for v in Vm], cmap="rainbow")
plt.xlim(D[0][0], D[0][1])
plt.ylim(D_ss[0][0], D_ss[0][1])
plt.colorbar(sc)


# %%
def simulate_(R0, omega0, T, dt):
    R = R0
    omega = omega0
    ts = np.arange(0, T, dt)
    for _ in ts[1:]:
        u = vee(omega_hat(tf.reshape(R, (-1, 2, 2)))).numpy()[0, 0]
        domega = ss(omega[0][0], u)
        omega_ = omega + dt * tf.expand_dims(domega, axis=1)
        R_ = R @ expm(dt * tf.reshape(hat(omega[0:1, :]), (2, 2)))

        if omega_[0, 0] > D_ss[0][1] or omega_[0, 0] < D_ss[0][0]:
            return False

        R = R_
        omega = omega_

    return True


N = 100
R0s = R(sample_SO(D, N, seed=1234)[:, :])
omega0s = sample(D_ss, N, seed=123)
T = 40
dt = 0.1

output = []
for i in tqdm(range(N)):
    R0 = R0s[i, :, :]
    omega0 = omega0s[i : (i + 1), :]
    in_ROA = simulate_(R0, omega0, T, dt)
    output.append(in_ROA)

# %%
V_ROA = tf.less(V(R0s, omega0s), 1.0).numpy().flatten().tolist()
print("ROA estimate:", sum(V_ROA) / sum(output))


# %%
