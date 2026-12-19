import numpy as np
import pandas as pd

from .dataset import BTC_FEATURES


def sequence_rows(rows: pd.DataFrame, lookback: int, names: list[str]) -> np.ndarray:
    steps = []
    for lag in reversed(range(lookback)):
        columns = [f"lag_{lag}_{name}" if lag and name in BTC_FEATURES else name for name in names]
        steps.append(rows[columns].to_numpy(dtype=np.float32))
    return np.stack(steps, axis=1)


class GRUBands:
    def __init__(self, names: list[str], lookback: int, units: int, dropout: float,
                 epochs: int, lower_quantile: float):
        self.names = names
        self.lookback = lookback
        self.units = units
        self.dropout = dropout
        self.epochs = epochs
        self.lower_quantile = lower_quantile

    def _transform(self, rows):
        raw = sequence_rows(rows, self.lookback, self.names)
        return np.nan_to_num((raw - self.center) / self.scale, nan=0.0)

    def fit(self, rows, labels):
        import tensorflow as tf

        tf.keras.utils.set_random_seed(42)
        raw = sequence_rows(rows, self.lookback, self.names)
        self.center = np.nan_to_num(np.nanmean(raw, axis=(0, 1)))
        scale = np.nanstd(raw, axis=(0, 1))
        self.scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
        x = self._transform(rows)
        y = labels.to_numpy(dtype=np.float32)
        model = tf.keras.Sequential([
            tf.keras.Input(shape=x.shape[1:]),
            tf.keras.layers.GRU(self.units, dropout=self.dropout),
            tf.keras.layers.Dense(2),
        ])
        model(tf.zeros((1, *x.shape[1:])))
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.002)
        quantiles = tf.constant([self.lower_quantile, 1 - self.lower_quantile], dtype=tf.float32)

        @tf.function
        def step(batch_x, batch_y):
            with tf.GradientTape() as tape:
                err = batch_y - model(batch_x, training=True)
                loss = tf.reduce_mean(tf.maximum(quantiles * err, (quantiles - 1) * err))
            optimizer.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))

        rng = np.random.default_rng(42)
        for _ in range(self.epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), 256):
                batch = order[start:start + 256]
                step(x[batch], y[batch])
        # Persist only configuration and NumPy weights with joblib.
        self.weights = model.get_weights()
        return self

    def predict(self, rows):
        import tensorflow as tf

        x = self._transform(rows)
        model = tf.keras.Sequential([
            tf.keras.Input(shape=x.shape[1:]),
            tf.keras.layers.GRU(self.units, dropout=self.dropout),
            tf.keras.layers.Dense(2),
        ])
        model.set_weights(self.weights)
        return model(x, training=False).numpy()
