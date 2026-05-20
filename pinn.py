import tensorflow as tf
import numpy as np
import inspect
from tqdm import tqdm

from utils import NeuralNetwork, sample_SO, logm_SO_n, MSEnan, so_basis, sample


class LyapNN:
    def __init__(
        self,
        n,
        layers,
        hat,
        vee,
        omega_hat,
        ss=lambda x: x,
        N_phys=50,
        D=[()],
        D_ss=[()],
        N_s=10,
        seed=1234,
    ):
        self.hat = hat
        self.vee = vee
        self.optimizer_primal = tf.keras.optimizers.Adam(
            learning_rate=1e-3
        )  # Gradient-descent optimizer

        self.n1 = n
        self.n2 = len(inspect.signature(ss).parameters) - 1
        self.ss = ss

        self.p = int(n * (n - 1) / 2) + self.n2
        self.E = so_basis(n)
        # self.U = tf.Variable(tf.eye(self.p), dtype=self.N.dtype)
        self.N_phys = N_phys  # Number of sampling points
        self.N_s = N_s  # Resampling period
        self.D = D  # Interval for the sampling
        self.D_ss = D_ss  # Interval for the sampling of the state space for the ss term
        self.omega_hat = omega_hat  # control law

        self.N = NeuralNetwork([self.p] + layers, phi=tf.nn.relu, seed=seed)
        self.phi_ = NeuralNetwork(
            [self.p] + layers + [1], seed=seed + 1, dtype=self.N.dtype
        )

        self.alpha = tf.Variable(0.5, dtype=self.N.dtype, trainable=True)
        self.d = tf.Variable(1.0, dtype=self.N.dtype, trainable=True)

        self.seed = seed
        self.x1_tf = tf.Variable(self.resample_(), dtype=self.N.dtype, trainable=False)
        self.x2_tf = tf.Variable(
            self.resample_euclidean_(), dtype=self.N.dtype, trainable=False
        )
        # self.resample()

        self.order = 2

        self.data = None
        self.lambda1 = 1.0
        self.lambda2 = 1.0e-2

        self.equilibrium_point_ = tf.eye(n)

    def phi(self, x1, x2):
        e = self.equilibrium_point(x1.shape[0])

        e_vee = tf.concat(
            [self.vee(logm_SO_n(e)), tf.zeros((e.shape[0], self.n2))], axis=1
        )
        small_omega = tf.concat(
            [self.vee(logm_SO_n(x1, order=self.order)), x2],
            axis=1,
        )

        phi0 = self.phi_(e_vee)
        phi = self.phi_(small_omega)
        quad = tf.reshape(tf.square(tf.norm(small_omega - e_vee, axis=1)), (-1, 1))
        # return tf.square(phi - phi0) + 1e-1 * quad
        return quad

    def resample_(self):
        self.alpha_tf = sample_SO(self.D, self.N_phys, seed=self.seed)
        return tf.cast(tf.linalg.expm(self.hat(self.alpha_tf)), self.N.dtype)

    def resample_euclidean_(self):
        x = sample(self.D_ss, self.N_phys, seed=self.seed)
        return tf.cast(x, self.N.dtype)

    def resample(self):
        self.seed += 1
        self.x1_tf.assign(self.resample_())
        self.seed += 1
        self.x2_tf.assign(self.resample_euclidean_())

    def vectorize(self, x):
        return tf.reshape(x, (-1, self.N.layers[0]))

    def equilibrium_point(self, N):
        equilibrium_point = tf.expand_dims(self.equilibrium_point_, axis=0)
        return tf.tile(equilibrium_point, [N, 1, 1])

    # @tf.function
    def __call__(self, x1, x2=None):

        if x2 is None:
            x2 = tf.zeros((x1.shape[0], self.n2), dtype=self.N.dtype)

        x1 = tf.cast(tf.convert_to_tensor(x1), dtype=self.N.dtype)
        if self.n2 == 0 or x2 is None:
            x2 = tf.zeros((x1.shape[0], 0), dtype=self.N.dtype)
        x2 = tf.cast(tf.convert_to_tensor(x2), dtype=self.N.dtype)

        e = self.equilibrium_point(x1.shape[0])

        e_vee = tf.concat(
            [self.vee(logm_SO_n(e)), tf.zeros((e.shape[0], self.n2))], axis=1
        )
        small_omega = tf.concat(
            [self.vee(logm_SO_n(x1, order=self.order)), x2],
            axis=1,
        )

        N0 = self.N(e_vee)  # Evaluate N at eq. point
        N = self.N(small_omega)  # Evaluate N at desired points

        V1 = tf.reshape(tf.square(tf.norm(N - N0, axis=1)), (-1, 1))

        quad = tf.reshape(tf.square(tf.norm(x1 - e, axis=(1, 2))), (-1, 1))
        quad += tf.reshape(tf.square(tf.norm(x2, axis=1)), (-1, 1))
        V2 = tf.square(self.alpha) * quad

        V = V1 + V2
        return tf.where(tf.math.is_nan(V), V, tf.minimum(V, self.d))

    def set_data(self, x1, x2, V):
        self.data = {
            "x1": tf.cast(tf.convert_to_tensor(x1), tf.float32),
            "x2": tf.cast(tf.convert_to_tensor(x2), tf.float32),
            "V": tf.cast(tf.convert_to_tensor(V), tf.float32),
        }

    # @tf.function
    def get_cost(self):
        DV = self.get_residual(self.x1_tf, self.x2_tf)
        if self.data is None:
            return MSEnan(DV)
        else:
            data_residual = self.data["V"] - self(self.data["x1"], self.data["x2"])
            return self.lambda1 * MSEnan(DV) + self.lambda2 * tf.reduce_mean(
                tf.square(data_residual)
            )

    # @tf.function
    def dt(self, x1, x2=None):

        if x2 is None:
            x2 = tf.zeros((x1.shape[0], self.n2), dtype=self.N.dtype)
            return_x1 = True
        else:
            return_x1 = False

        # Derivative with respect to x1
        x1 = tf.cast(tf.convert_to_tensor(x1), dtype=self.N.dtype)
        with tf.GradientTape(watch_accessed_variables=False) as t:
            t.watch(x1)
            V = self(x1, x2)
        grads = t.gradient(V, x1)
        skew = tf.transpose(x1, perm=(0, 2, 1)) @ grads
        S = (skew - tf.transpose(skew, perm=(0, 2, 1))) / 2

        if return_x1:
            return tf.reduce_sum(self.vee(S) * self.vee(self.omega_hat(x)), axis=1)
        else:
            dVdt1 = tf.reduce_sum(grads * (x1 @ self.hat(x2)), axis=(1, 2))

        # Derivative with respect to x2
        x2 = tf.cast(tf.convert_to_tensor(x2), dtype=self.N.dtype)
        with tf.GradientTape(watch_accessed_variables=False) as t:
            t.watch(x2)
            V = self(x1, x2)
        grads = t.gradient(V, x2)
        x2_ = tf.concat([x2, self.vee(self.omega_hat(x1))], axis=1)
        f = tf.vectorized_map(lambda row: self.ss(*tf.unstack(row)), x2_)[:, :]
        dVdt2 = tf.reduce_sum(
            tf.multiply(grads, f),
            axis=1,
        )

        return tf.reshape(dVdt1 + dVdt2, (-1, 1))

    def dtNaN(self, x1, x2=None):
        dVdt = self.dt(x1, x2)
        NaN = np.nan * tf.ones(dVdt.shape)
        return tf.where(self.hard_ROA(x1, x2), dVdt, NaN)

    # @tf.function
    def get_residual(self, x1, x2=None):
        NaN = np.nan * tf.ones((x1.shape[0], 1))
        dVdt = self.dt(x1, x2)

        # residuals = dVdt + tf.multiply(self.phi(x1, x2), self.d * 1.01 - self(x1, x2))
        residuals = dVdt + tf.multiply(
            self.phi(x1, x2), tf.multiply(self.d + self(x1, x2), self.d - self(x1, x2))
        )

        # DV = tf.where(self.hard_ROA(x1, x2), residuals, NaN)

        return tf.multiply(residuals, self.soft_ROA(x1, x2))

    def hard_ROA(self, x1, x2=None):
        return tf.less(self(x1, x2), self.d)

    def soft_ROA(self, x1, x2=None):
        return tf.sigmoid(5 * (self.d - self(x1, x2)))

    def get_primal_variables(self):
        return (
            self.N.trainable_variables + self.phi_.trainable_variables + (self.alpha,)
        )

    # @tf.function
    def primal_update(self):
        with tf.GradientTape(watch_accessed_variables=False) as loss_tape:
            loss_tape.watch(self.get_primal_variables())
            loss = self.get_cost()
        grads = loss_tape.gradient(loss, self.get_primal_variables())
        self.optimizer_primal.apply_gradients(zip(grads, self.get_primal_variables()))
        return loss

    def train(self, epochs=1000):
        losses = []
        pbar = tqdm(range(epochs))
        for i in pbar:
            self.primal_update()  # Gradient-descent
            if i % self.N_s == 0:
                self.resample()
            loss = self.get_cost().numpy()
            pbar.set_description(f"Loss: {loss:.6f}")
            losses.append(loss)
        return losses
