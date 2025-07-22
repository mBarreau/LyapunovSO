import tensorflow as tf
import numpy as np
from tqdm import tqdm

from utils import NeuralNetwork


class LyapNN:
    def __init__(
        self, n, layers, hat, inverse_hat, N_phys=50, T=1.0, N_s=10, seed=1234
    ):
        self.N = NeuralNetwork([n**2] + layers, seed=seed)  # 4 is the input dimension
        self.hat = hat
        self.inverse_hat = inverse_hat
        self.optimizer_primal = tf.keras.optimizers.Adam(
            learning_rate=1e-3
        )  # Gradient-descent optimizer
        self.n = n
        self.p = int(n * (n - 1) / 2)
        self.U = tf.Variable(tf.eye(self.p), dtype=self.N.dtype)
        self.N_phys = N_phys  # Number of sampling points
        self.N_s = N_s  # Resampling period
        self.T = T  # Interval for the sampling
        self.resample()

    def resample(self):
        alpha = (
            (np.random.rand(int(2 * self.N_phys * self.T), self.p) - 0.5) * 2 * self.T
        )  # We sample angles uniformly in [-T, T]
        self.x_tf = tf.cast(tf.linalg.expm(self.hat(alpha)), self.N.dtype)

    def __call__(self, x):
        """log = tf.linalg.logm(tf.cast(x, tf.complex64))
        if tf.math.imag(log) > 1e-5:
            warning("Imaginary part of the log is not 0.")
        log = tf.math.real(log)
        return self.N(self.inverse_hat(log))"""
        equilibrium_point = tf.eye(
            self.n, batch_shape=[x.shape[0]]
        )  # Identity and we need a batch column

        def P_vec(x):  # The projection operator to work in R^n
            return tf.reshape(
                x, (-1, self.N.layers[0])
            )  # If you select this option then n^2 should be the input layer

        N0 = self.N(P_vec(equilibrium_point))  # Evaluate N at eq. point
        N = self.N(P_vec(x))  # Evaluate N at desired points

        log = self.inverse_hat(x - equilibrium_point)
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

        return quad + higher_orders  # Take the square norm of N-N0

    @tf.function
    def get_cost(self):
        return self.get_residual()

    @tf.function
    def dt(self, x_tf):
        with tf.GradientTape(watch_accessed_variables=False) as t:
            t.watch(x_tf)
            V = self(x_tf)
        grads = t.gradient(V, x_tf)
        skew = tf.transpose(x_tf, perm=(0, 2, 1)) @ grads
        S = (skew - tf.transpose(skew, perm=(0, 2, 1))) / 2
        omega_hat = -tf.stop_gradient(
            tf.math.real(tf.linalg.logm(tf.cast(x_tf, tf.complex64)))
        )
        # omega_hat = -2 * (x_tf - tf.transpose(x_tf, perm=(0, 2, 1)))
        return tf.reshape(
            tf.reduce_sum(self.inverse_hat(S) * self.inverse_hat(omega_hat), axis=1),
            (-1, 1),
        )

    @tf.function
    def get_residual(self):
        residuals = tf.square(
            tf.nn.relu(self.dt(self.x_tf))
        )  # Square of the constraint
        return tf.reduce_mean(residuals)  # Compute the mse for the Lyapunov condition

    def get_primal_variables(self):
        return self.N.trainable_variables + (self.U,)  # + (self.alpha,)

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
            loss = self.get_residual().numpy()
            pbar.set_description(f"Loss: {loss:.6f}")
            losses.append(loss)
        return losses
