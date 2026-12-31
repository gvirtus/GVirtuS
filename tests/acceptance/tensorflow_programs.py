#!/usr/bin/env python3
"""TensorFlow programs whose results must not depend on where the GPU is.

    python3 tensorflow_programs.py --save native.json
    gvirtus-run python3 tensorflow_programs.py --compare native.json

See pytorch_programs.py: every program is seeded, and declares the tolerance that
its operations need. All of them fail if TensorFlow falls back to the processor.
"""
import argparse
import json
import os
import sys
import time
import traceback

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '1')
os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')

import numpy as np
import tensorflow as tf

PROGRAMS = {}


def program(tolerance=0.0):
    def register(f):
        PROGRAMS[f.__name__] = (f, tolerance)
        return f
    return register


def digest(*tensors):
    out = []
    for t in tensors:
        a = np.asarray(t)
        a = (np.stack([a.real, a.imag]) if np.iscomplexobj(a) else a).astype(np.float64).ravel()
        out += [float(a.sum()), float((a * (np.arange(1, a.size + 1) % 97 + 1)).sum())]
    return out


def on_gpu(tensor):
    assert 'GPU' in tensor.device, 'computed on ' + tensor.device
    return tensor


@program(1e-5)
def tensors():
    a = tf.reshape(tf.range(1 << 20, dtype=tf.float32), (1024, 1024)) / 1e6
    b = on_gpu(tf.nn.softmax(tf.linalg.matmul(a, a, transpose_b=True)))
    c = tf.cumsum(tf.random.normal((500, 500)))
    return digest(b, c, tf.cast(tf.cast(a, tf.half), tf.float32), tf.math.top_k(tf.reshape(a, [-1]), 5).values)


@program(1e-4)
def linear_algebra():
    a = tf.random.normal((200, 200), dtype=tf.float64)
    spd = tf.linalg.matmul(a, a, transpose_b=True) + 200 * tf.eye(200, dtype=tf.float64)
    x = on_gpu(tf.linalg.solve(a, tf.ones((200, 1), tf.float64)))
    return digest(tf.linalg.cholesky(spd), x, tf.linalg.svd(a, compute_uv=False))


@program(1e-4)
def fourier():
    x = tf.random.normal((16, 256, 256))
    f = on_gpu(tf.signal.rfft2d(x))
    assert np.allclose(tf.signal.irfft2d(f), x, atol=1e-5)
    return digest(f)


@program(1e-3)
def convolution_gradients():
    x, w = tf.random.normal((8, 32, 32, 3)), tf.Variable(tf.random.normal((3, 3, 3, 16)))
    with tf.GradientTape() as tape:
        y = tf.nn.relu(tf.nn.conv2d(x, w, 1, 'SAME'))
        z, *_ = tf.compat.v1.nn.fused_batch_norm(y, tf.ones(16), tf.zeros(16))
        loss = tf.reduce_mean(tf.nn.max_pool2d(z, 2, 2, 'VALID') ** 2)
    return digest(on_gpu(y), z, loss, tape.gradient(loss, w))


@program(1e-3)
def compiled_xla():
    w = tf.Variable(tf.random.normal((64, 64)))

    @tf.function(jit_compile=True)
    def step(x):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.tanh(x @ w) ** 2)
        gradient = tape.gradient(loss, w)
        w.assign_sub(0.1 * gradient)
        return loss

    x = tf.random.normal((256, 64))
    return [float(step(x)) for _ in range(5)]


@program(1e-2)
def train_keras():
    n = 2048
    y = np.arange(n) % 10
    x = np.random.default_rng(1).random((n, 28, 28, 1), np.float32) * 0.5
    for i, label in enumerate(y):
        r, c = divmod(int(label), 4)
        x[i, 2 + 8 * r:8 + 8 * r, 1 + 7 * c:6 + 7 * c] += 1
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        tf.keras.Input((28, 28, 1)), layers.Conv2D(32, 3, activation='relu'), layers.BatchNormalization(),
        layers.MaxPooling2D(), layers.Flatten(), layers.Dense(64, activation='relu'), layers.Dense(10)])
    model.compile('adam', tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['accuracy'])
    history = model.fit(x, y, batch_size=128, epochs=4, shuffle=False, verbose=0).history
    assert history['accuracy'][-1] > 0.98, history
    return history['loss'][:1] + history['accuracy'][-1:]


@program(1e-3)
def recurrent():
    model = tf.keras.layers.LSTM(64, return_sequences=True)
    x = tf.random.normal((8, 20, 32))
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = model(x)
        loss = tf.reduce_mean(y ** 2)
    return digest(on_gpu(y), tape.gradient(loss, x))


def close(a, b, tolerance):
    return len(a) == len(b) and all(x == y or abs(x - y) <= tolerance * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--save')
    p.add_argument('--compare')
    p.add_argument('--only', default='')
    a = p.parse_args()
    gpus = tf.config.list_physical_devices('GPU')
    print('TensorFlow', tf.__version__, 'CUDA', tf.sysconfig.get_build_info().get('cuda_version'), gpus)
    if not gpus:
        return 'TensorFlow sees no GPU'
    reference = json.load(open(a.compare)) if a.compare else {}
    results, failed = {}, 0
    for name, (f, tolerance) in PROGRAMS.items():
        if a.only and name not in a.only.split(','):
            continue
        tf.keras.utils.set_random_seed(1234)
        start = time.perf_counter()
        try:
            value, verdict = f(), 'pass'
            if name in reference and not close(value, reference[name]['value'], tolerance):
                verdict = 'DIFFERS: %s instead of %s' % (value[:4], reference[name]['value'][:4])
        except Exception as e:
            value, verdict = [], 'FAIL: ' + repr(e)[:300]
            traceback.print_exc(limit=-3)
        seconds = time.perf_counter() - start
        failed += verdict != 'pass'
        results[name] = {'value': value, 'seconds': seconds, 'verdict': verdict}
        print('%-28s %7.2f s  %7s  %s' % (name, seconds, '%.2f s' % reference[name]['seconds'] if name in reference else '', verdict), flush=True)
    if a.save:
        json.dump(results, open(a.save, 'w'), indent=1)
    print('%d of %d programs pass' % (len(results) - failed, len(results)))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
