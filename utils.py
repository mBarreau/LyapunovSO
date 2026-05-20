# %%
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from scipy.interpolate import griddata

import tensorflow as tf
import numpy as np

from pyDOE import lhs as lhs1d
from scipy.stats import truncnorm

# %% Functions


def so_basis(n, dtype=tf.float32):
    inv_sqrt2 = tf.cast(1.0 / tf.sqrt(2.0), dtype)

    # Canonical basis vectors (n × n identity)
    I = tf.eye(n, dtype=dtype)

    # Get all (i, j) with i < j
    i, j = tf.meshgrid(tf.range(n), tf.range(n), indexing="ij")
    mask = i < j

    i_idx = tf.boolean_mask(i, mask)
    j_idx = tf.boolean_mask(j, mask)

    # Gather basis vectors
    ei = tf.gather(I, i_idx)  # (m, n)
    ej = tf.gather(I, j_idx)  # (m, n)

    # Outer products (vectorized)
    Eij = tf.einsum("bi,bj->bij", ei, ej)
    Eji = tf.einsum("bi,bj->bij", ej, ei)

    return inv_sqrt2 * (Eij - Eji)


def evaluate_inverse_dexp_tf_batch(X, Omega, basis):

    dtype = X.dtype

    B = tf.shape(X)[0]
    n = tf.shape(X)[1]
    m = tf.shape(basis)[0]

    omega_vec = tf.einsum("bij,mij->bm", Omega, basis)

    def compute_J_column(j):

        E_j = basis[j]

        zeros = tf.zeros((B, n, n), dtype=dtype)

        # Expand E_j to batch
        E_j_batch = tf.broadcast_to(E_j, (B, n, n))

        # Block matrix construction
        M_top = tf.concat([X, E_j_batch], axis=-1)
        M_bottom = tf.concat([zeros, X], axis=-1)

        M_block = tf.concat([M_top, M_bottom], axis=-2)

        # Matrix exponential
        P = tf.linalg.expm(tf.cast(M_block, tf.complex64))
        P = tf.math.real(P)

        # Extract blocks
        e_X = P[:, :n, :n]
        B_j = P[:, :n, n : 2 * n]

        e_minus_X = tf.transpose(e_X, perm=[0, 2, 1])

        V_j = tf.matmul(e_minus_X, B_j)

        return tf.einsum("bij,mij->bm", V_j, basis)

    J_cols = []

    for j in range(m):
        J_cols.append(compute_J_column(j))

    J_tensor = tf.stack(J_cols, axis=-1)

    delta_vec = tf.linalg.solve(J_tensor, omega_vec[..., None])

    delta_vec = tf.squeeze(delta_vec, -1)

    Delta = tf.einsum("bm,mij->bij", delta_vec, basis)

    return Delta


@tf.function
def comm(A, B):
    return tf.matmul(A, B) - tf.matmul(B, A)


@tf.function
def inv_dexp_series(X, Omega, order=4):
    result = Omega

    ad1 = comm(X, Omega)
    result = result - 0.5 * ad1

    if order >= 2:
        ad2 = comm(X, ad1)
        result = result + (1.0 / 12.0) * ad2

    if order >= 4:
        ad3 = comm(X, ad2)
        ad4 = comm(X, ad3)
        result = result - (1.0 / 720.0) * ad4

    if order >= 6:
        ad5 = comm(X, ad4)
        ad6 = comm(X, ad5)
        result = result + (1.0 / 30240.0) * ad6

    return result


# %%
@tf.custom_gradient
def logm_SO_n_accurate(R):

    E = so_basis(R.shape[-1], dtype=R.dtype)

    R_cast = tf.cast(R, tf.complex64)

    Lc = tf.linalg.logm(R_cast)
    L = tf.math.real(Lc)

    # skew projection
    L = (L - tf.transpose(L, perm=[0, 2, 1])) / 2
    L = tf.cast(L, R.dtype)

    def grad(dy):
        V = evaluate_inverse_dexp_tf_batch(L, dy, E)
        return tf.matmul(R, V)

    return L, grad


@tf.custom_gradient
def logm_SO_n_fast(R, order=4):

    R_cast = tf.cast(R, tf.complex64)

    Lc = tf.linalg.logm(R_cast)
    L = tf.math.real(Lc)

    # skew projection
    L = (L - tf.transpose(L, perm=[0, 2, 1])) / 2
    L = tf.cast(L, R.dtype)

    def grad(dy):
        V = inv_dexp_series(L, dy, order=order)
        return tf.matmul(R, V)

    return L, grad


def logm_SO_n(R, order=7):
    if order <= 6:
        return logm_SO_n_fast(R, order=order)
    else:
        return logm_SO_n_accurate(R)


# %%
def is_not_nan(x):
    not_nan = tf.math.logical_not(tf.math.is_nan(x))
    return tf.boolean_mask(x, not_nan)


def MSE(x):
    mse = tf.reduce_sum(tf.square(is_not_nan(x))) / tf.size(x, out_type=x.dtype)
    return tf.constant(0.0, dtype=tf.float32) if tf.math.is_nan(mse) else mse


def MSEnan(x):
    mse = tf.reduce_mean(tf.square(is_not_nan(x)))
    return tf.constant(0.0, dtype=tf.float32) if tf.math.is_nan(mse) else mse


# %% Neural Network utilities


@tf.function
def soft_relu_piecewise(x, epsilon=1e-2):
    """
    Soft ReLU as defined in Manek & Kolter (2019).
    Quadratic near zero, linear after epsilon, zero for negatives.

    soft_relu(x) =
        0,                        if x <= 0
        x^2 / (2*epsilon),        if 0 < x < epsilon
        x - epsilon/2,            if x >= epsilon

    Args:
        x: Tensor input.
        epsilon: Transition width (float), typically small (e.g., 1e-2 to 1e-1).
    Returns:
        Tensor of same shape as x.
    """
    zero = tf.zeros_like(x)
    quadratic = tf.square(x) / (2.0 * epsilon)
    linear = x - (epsilon / 2.0)
    return tf.where(x <= 0.0, zero, tf.where(x < epsilon, quadratic, linear))


def init(layers, bias=True, seed=1234, dtype=tf.float32):
    Ws, bs = [], []
    default_rng = np.random.default_rng(seed)
    for i in range(len(layers) - 1):
        W = xavier_init([layers[i], layers[i + 1]], rng=default_rng)
        b = tf.zeros([1, layers[i + 1]])
        Ws.append(tf.Variable(W, dtype=dtype, name=f"W_{i}"))
        bs.append(tf.Variable(b, dtype=dtype, trainable=bias, name=f"b_{i}"))
    return Ws, bs


def xavier_init(size, rng=np.random.default_rng()):
    in_dim = size[0]
    out_dim = size[1]
    xavier_stddev = np.sqrt(2 / (in_dim + out_dim))
    return rng.normal(size=[in_dim, out_dim], scale=xavier_stddev)


class NeuralNetwork(tf.Module):
    def __init__(
        self,
        layers,
        bias=True,
        in_phi=tf.tanh,
        phi=tf.identity,
        output_dim=None,
        seed=1234,
        dtype=tf.float32,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.layers = layers
        self.bias = bias
        self.dtype = dtype
        self.seed = seed
        self.reinit()
        self.in_phi = in_phi
        self.phi = phi
        self.output_dim = output_dim

    @tf.function
    def __call__(self, input):
        num_layers = len(self.Ws)
        H = tf.cast(input, self.dtype)
        for layer in range(0, num_layers - 1):
            W = self.Ws[layer]
            b = self.bs[layer]
            H = self.in_phi(tf.add(tf.matmul(H, W), b))
        W = self.Ws[-1]
        b = self.bs[-1]
        output = tf.add(tf.matmul(H, W), b)
        if self.output_dim is not None:
            output = tf.reshape(output, (-1, self.output_dim[0], self.output_dim[1]))
        return output

    def reinit(self):
        self.Ws, self.bs = init(
            layers=self.layers, bias=self.bias, seed=self.seed, dtype=self.dtype
        )


## Sampling


def sample_truncated_gaussian(a, b, sigma, size=1):
    a_scaled, b_scaled = a / sigma, b / sigma
    return truncnorm.rvs(a_scaled, b_scaled, scale=sigma, size=size)


def sample(D, N, sigma=2.0, seed=None):
    samples = np.empty((0, len(D)), dtype=np.float32)
    samples_list = []
    np.random.seed(seed)
    for i, D_ in enumerate(D):
        """r = np.array(lhs1d(N, samples=1))
        r = r.astype(np.float32).reshape((-1,))
        samples_list.append(D_[0] + r * (D_[1] - D_[0]))"""
        samples_list.append(
            sample_truncated_gaussian(
                D_[0], D_[1], sigma=sigma * (D_[1] - D_[0]), size=N
            )
        )
    return np.vstack((samples, np.array(samples_list).T))


def sample_SO(T, N, sigma=2.0, seed=None):
    alphas = []
    length = [t1 - t0 for t0, t1 in T]
    np.random.seed(seed)
    for t0, t1 in T:
        length = t1 - t0
        angle = t0 + np.random.rand(N, 1) * length
        sample_truncated_gaussian(t0, t1, sigma=sigma * (t1 - t0), size=N)
        alphas.append(angle)
    return np.concat(alphas, axis=1)


def linspace_SO(T, N, seed=1000):
    alphas = []
    np.random.seed(seed)
    for t0, t1 in T:
        angle = np.linspace(t0, t1, N).reshape((-1, 1))
        alphas.append(angle)
    return np.concat(alphas, axis=1)


## Plotting function


def colored_circle(ax, alphas, values, r, cmap, norm):

    x = r * np.cos(alphas)
    y = r * np.sin(alphas)

    pts = np.array([x, y]).T
    segs = np.stack([pts, np.roll(pts, -1, axis=0)], axis=1)

    lc = LineCollection(segs, cmap=cmap, norm=norm)
    lc.set_array(values)
    lc.set_linewidth(3)

    ax.add_collection(lc)

    return lc


def contour_plot(X, Y, Z, cmap="rainbow", normalize=True):
    norm = (
        plt.Normalize(np.nanmin(Z), np.nanmax(Z))
        if normalize
        else TwoSlopeNorm(
            vmin=min(np.nanmin(Z), 1e-7 - 0.1),
            vcenter=1e-7,
            vmax=max(np.nanmax(Z), 1e-7 + 0.1),
        )
    )
    plt.contourf(X, Y, Z, cmap=cmap, norm=norm)
    plt.colorbar()


def disk_plot(
    alpha_gamma, values, resolution=300, method="linear", cmap="rainbow", normalize=True
):
    alpha = alpha_gamma[:, 0]
    gamma = alpha_gamma[:, 2]
    values = values.flatten()

    # Duplicate data to enforce periodicity on alpha
    points = np.column_stack((alpha, gamma))
    points_plus = np.column_stack((alpha + 2 * np.pi, gamma))
    points_minus = np.column_stack((alpha - 2 * np.pi, gamma))

    points_ext = np.vstack((points_minus, points, points_plus))
    values_ext = np.concatenate((values, values, values))

    # Grid for interpolation
    alpha_lin = np.linspace(0, 2 * np.pi, resolution)
    gamma_lin = np.linspace(0, 2 * np.pi, resolution)
    A_grid, G_grid = np.meshgrid(alpha_lin, gamma_lin)

    # Interpolate with extended points
    Z_grid = griddata(points_ext, values_ext, (A_grid, G_grid), method=method)

    # Convert polar to Cartesian
    X = G_grid * np.cos(A_grid)
    Y = G_grid * np.sin(A_grid)

    norm = (
        plt.Normalize(values.min(), values.max()) if normalize else TwoSlopeNorm(1e-7)
    )

    # Plot contourf
    fig, ax = plt.subplots(figsize=(7, 7))
    contourf = ax.contourf(X, Y, Z_grid, levels=100, cmap=cmap, norm=norm)
    cbar = plt.colorbar(contourf, ax=ax, label="Value")
    # ax.set_title("Scalar Field in Polar Coordinates with Periodic alpha")
    ax.set_aspect("equal")
    ax.axis("off")

    # Polar grid
    gamma_ticks = np.linspace(0, 2 * np.pi, 5)[1:]
    for g in gamma_ticks:
        ax.add_patch(
            plt.Circle(
                (0, 0), g, color="white", fill=False, linestyle="--", linewidth=0.5
            )
        )

    alpha_ticks = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    for a in alpha_ticks:
        ax.plot(
            [0, 2 * np.pi * np.cos(a)],
            [0, 2 * np.pi * np.sin(a)],
            color="white",
            linestyle="--",
            linewidth=0.5,
        )

    # plt.show()


# %%
