import tensorflow as tf
import numpy as np
from tqdm import tqdm

from utils import NeuralNetwork


class LyapNN:
    def __init__(self, layers, hat, inverse_hat, N_phys=50, T=1.0, N_s=10, seed=1234):
        self.N = NeuralNetwork(
            [4] + layers, seed=seed
        )  # 1 is the input dimension, p is the latent space dimension
        self.hat = hat
        self.inverse_hat = inverse_hat
        self.optimizer_primal = tf.keras.optimizers.Adam(
            learning_rate=1e-3
        )  # Gradient-descent optimizer
        self.N_phys = N_phys  # Number of sampling points
        self.N_s = N_s  # Resampling period
        self.T = T  # Interval for the sampling
        self.resample()

    def resample(self):
        alpha = (
            (np.random.rand(int(2 * self.N_phys * self.T), 1) - 0.5) * 2 * self.T
        )  # We sample angles uniformly in [-T, T]
        self.x_tf = tf.cast(self.hat(alpha), self.N.dtype)

    def __call__(self, x):
        """log = tf.linalg.logm(tf.cast(x, tf.complex64))
        if tf.math.imag(log) > 1e-5:
            warning("Imaginary part of the log is not 0.")
        log = tf.math.real(log)
        return self.N(self.inverse_hat(log))"""
        """N0 = self.N(
            tf.reshape(tf.eye(2), (-1, self.N.layers[0]))
        )  # Evaluate N at identify
        N = self.N(
            tf.reshape(x, (-1, self.N.layers[0]))
        )  # Evaluate N at desired points"""
        equilibrium_point = tf.eye(
            2, batch_shape=[x.shape[0]]
        )  # Identity and we need a batch column

        def projection(x):  # The projection operator to work in R^n
            # return self.inverse_hat(x) # If you select this option then [1] should be the input layer
            return tf.reshape(
                x, (-1, self.N.layers[0])
            )  # If you select this option then n^2 should be the input layer

        N0 = self.N(projection(equilibrium_point))  # Evaluate N at eq. point
        N = self.N(projection(x))  # Evaluate N at desired points
        return tf.square(
            tf.norm(N - N0, axis=1, keepdims=True)
        )  # Take the square norm of N-N0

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
        return self.inverse_hat(S) * self.inverse_hat(omega_hat)

    @tf.function
    def get_residual(self):
        residuals = tf.square(
            tf.nn.relu(self.dt(self.x_tf))
        )  # Square of the constraint
        return tf.reduce_mean(residuals)  # Compute the mse for the Lyapunov condition

    @tf.function
    def primal_update(self):
        with tf.GradientTape(watch_accessed_variables=False) as loss_tape:
            loss_tape.watch(self.N.trainable_variables)
            loss = self.get_residual()
        grads = loss_tape.gradient(loss, self.N.trainable_variables)
        self.optimizer_primal.apply_gradients(zip(grads, self.N.trainable_variables))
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
