import tensorflow as tf
import numpy as np
from tqdm import tqdm

from utils import MSE, NeuralNetwork, sample_SO


class LyapNN:
    def __init__(
        self, n, layers, hat, vee, omega_hat, N_phys=50, D=[()], N_s=10, seed=1234
    ):
        self.N = NeuralNetwork([n**2] + layers, seed=seed)
        self.hat = hat
        self.vee = vee
        self.optimizer_primal = tf.keras.optimizers.Adam(
            learning_rate=1e-3
        )  # Gradient-descent optimizer
        self.n = n
        self.p = int(n * (n - 1) / 2)
        self.U = tf.Variable(tf.eye(self.p), dtype=self.N.dtype)
        self.N_phys = N_phys  # Number of sampling points
        self.N_s = N_s  # Resampling period
        self.D = D  # Interval for the sampling
        self.omega_hat = omega_hat  # control law
        self.phi_ = NeuralNetwork(
            [n**2] + layers + [1], seed=seed + 1, dtype=self.N.dtype
        )
        self.x_tf = tf.Variable(self.resample_(), dtype=self.N.dtype, trainable=False)
        self.resample()
        self.equilibrium_point_ = tf.eye(n)

    def phi(self, x):
        e = self.equilibrium_point(x.shape[0])
        phi0 = self.phi_(self.vectorize(e))
        phi = self.phi_(self.vectorize(x))
        quad = tf.reshape(tf.norm(x - e, axis=(1, 2)), (-1, 1))
        return tf.square(phi - phi0) + 1e-2 * quad

    def resample_(self):
        alpha = sample_SO(self.D, self.N_phys)
        return tf.cast(tf.linalg.expm(self.hat(alpha)), self.N.dtype)

    def resample(self):
        self.x_tf.assign(self.resample_())

    def vectorize(self, x):
        return tf.reshape(x, (-1, self.N.layers[0]))

    def equilibrium_point(self, N):
        equilibrium_point = tf.expand_dims(self.equilibrium_point_, axis=0)
        return tf.tile(equilibrium_point, [N, 1, 1])

    @tf.function
    def __call__(self, x):
        # e = self.equilibrium_point(x.shape[0])
        # N0 = self.N(self.vectorize(e))  # Evaluate N at eq. point
        N = self.N(self.vectorize(x))  # Evaluate N at desired points

        """log = self.vee(x - equilibrium_point)
        P = tf.transpose(self.U) @ self.U
        quad = tf.reduce_sum(
            tf.multiply(tf.matmul(log, P), log),
            1,
            keepdims=True,
        )

        higher_orders = tf.reshape(
            tf.pow(tf.norm(x - equilibrium_point, axis=(1, 2)), 3)
            * tf.norm(N - N0, axis=1),
            (-1, 1),
        )
        
        return quad + higher_orders
        """

        return tf.reshape(tf.norm(N, axis=1), (-1, 1))  # Take the square norm of N-N0

    @tf.function
    def get_cost(self):
        DV, dt = self.get_residual(self.x_tf)
        return MSE(dt)  # + MSE(DV)

    @tf.function
    def dt(self, x):
        x = tf.convert_to_tensor(x, dtype=self.N.dtype)
        with tf.GradientTape(watch_accessed_variables=False) as t:
            t.watch(x)
            V = self(x)
        grads = t.gradient(V, x)
        skew = tf.transpose(x, perm=(0, 2, 1)) @ grads
        S = (skew - tf.transpose(skew, perm=(0, 2, 1))) / 2
        return tf.reshape(
            tf.reduce_sum(self.vee(S) * self.vee(self.omega_hat(x)), axis=1),
            (-1, 1),
        )

    @tf.function
    def get_residual(self, x):
        NaN = np.nan * tf.ones((x.shape[0], 1))
        dt = self.dt(x)

        residuals = dt + tf.multiply(self.phi(x), 1 - self(x))
        ROA = tf.less(self(x), 1.0)
        DV = tf.where(ROA, residuals, NaN)

        return residuals, tf.nn.relu(dt)

    def get_primal_variables(self):
        return (
            self.N.trainable_variables + self.phi_.trainable_variables
        )  # + (self.U,) + (self.alpha,)

    @tf.function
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
