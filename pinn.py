from logging import warning
import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np
from tqdm import tqdm

from utils import NeuralNetwork


class LyapNN:
    def __init__(
        self, layers, hat, inverse_hat, N_phys=50, T=1.0, N_dual=10, seed=1234
    ):
        self.N = NeuralNetwork([4] + layers + [1], seed=seed)
        self.hat = hat
        self.inverse_hat = inverse_hat
        self.optimizer_primal = tf.keras.optimizers.Adam(learning_rate=1e-3)
        self.optimizer_dual = tf.keras.optimizers.Adam(learning_rate=1e-3)
        self.weight = tf.Variable(1, dtype=self.N.dtype)
        self.N_dual = N_dual
        self.N_phys = N_phys
        self.T = T
        self.resample()

    def set_data(self, data, u):
        self.data = data[0], data[1]
        self.u = u

    def resample(self):
        alpha = (np.random.rand(int(2 * self.N_phys * self.T), 1) - 0.5) * 2 * self.T
        zeros = np.zeros((alpha.shape[0], 1))
        alpha_ex = np.concatenate([zeros, alpha, zeros], axis=1)
        L = tfp.math.fill_triangular(alpha_ex, upper=True)
        LT = tf.transpose(L, perm=(0, 2, 1))
        self.x_tf = tf.cast(tf.linalg.expm(L - LT), self.N.dtype)

    def __call__(self, x):
        """log = tf.linalg.logm(tf.cast(x, tf.complex64))
        if tf.math.imag(log) > 1e-5:
            warning("Imaginary part of the log is not 0.")
        log = tf.math.real(log)
        return self.N(self.inverse_hat(log))"""
        N0 = self.N(tf.reshape(tf.eye(2), (-1, self.N.layers[0])))
        return tf.square(self.N(tf.reshape(x, (-1, self.N.layers[0]))) - N0)

    def get_residual(self, x_tf):
        with tf.GradientTape(watch_accessed_variables=False) as t:
            t.watch(x_tf)
            V = self(x_tf)
        grads = t.gradient(V, x_tf)
        skew = tf.transpose(x_tf, perm=(0, 2, 1)) @ grads
        S = (skew - tf.transpose(skew, perm=(0, 2, 1))) / 2
        omega_hat = -tf.stop_gradient(
            tf.math.real(tf.linalg.logm(tf.cast(x_tf, tf.complex64)))
        )
        return self.inverse_hat(S) * self.inverse_hat(omega_hat)

    def get_mse_data(self):
        return 0

    def get_mse_residual(self):
        residuals = tf.square(tf.nn.relu(self.get_residual(self.x_tf)))
        return tf.reduce_mean(residuals)

    @tf.function
    def get_cost(self):
        return 0 * self.get_mse_data() + self.weight * self.get_mse_residual()

    @tf.function
    def primal_update(self):
        with tf.GradientTape(watch_accessed_variables=False) as loss_tape:
            loss_tape.watch(self.N.trainable_variables)
            loss = self.get_cost()
        grads = loss_tape.gradient(loss, self.N.trainable_variables)
        self.optimizer_primal.apply_gradients(zip(grads, self.N.trainable_variables))
        return loss

    @tf.function
    def dual_update(self):
        with tf.GradientTape(watch_accessed_variables=False) as loss_tape:
            loss_tape.watch(self.weight)
            loss = -self.get_cost()
        grads = loss_tape.gradient(loss, [self.weight])
        self.optimizer_dual.apply_gradients(zip(grads, [self.weight]))
        return self.get_cost()

    def train(self, epochs=3000):
        losses = []
        weights = []
        self.resample()
        pbar = tqdm(range(epochs))
        for i in pbar:
            self.primal_update()
            if i % self.N_dual == 0 and i > 0:
                # self.dual_update()
                self.resample()
            loss = self.get_cost().numpy()
            pbar.set_description(f"Loss: {loss:.6f}")
            losses.append(loss)
            weights.append(self.weight.numpy())
        return losses, weights
