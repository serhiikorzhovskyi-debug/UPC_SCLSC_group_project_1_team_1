import cupy as cp
import numpy as np


def make_inputs(n, dtype):
    rng = np.random.default_rng(42)
    a = rng.random(n, dtype=dtype)
    b = rng.random(n, dtype=dtype)
    return a, b


def mean_cpu(a, b):
    return np.mean(np.abs(a - b))


def mean_gpu(a, b):
    return cp.mean(cp.abs(a - b))


def max_cpu(a, b):
    return np.max(np.abs(a - b))


def max_gpu(a, b):
    return cp.max(cp.abs(a - b))


def relative_cpu(a, b):
    return np.sqrt(np.sum((a - b)**2)) / np.sqrt(np.sum(a**2))


def relative_gpu(a, b):
    return cp.sqrt(cp.sum((a - b)**2)) / cp.sqrt(cp.sum(a**2))


if __name__ == "__main__":
    a = np.array([3.0, 4.0])
    b = np.array([3.0, 0.0])
    x = cp.asarray(a)
    y = cp.asarray(b)

    cpu = [mean_cpu(a, b), max_cpu(a, b), relative_cpu(a, b)]
    gpu = [mean_gpu(x, y).get(), max_gpu(x, y).get(), relative_gpu(x, y).get()]
    np.testing.assert_allclose(cpu, [2.0, 4.0, 0.8])
    np.testing.assert_allclose(gpu, cpu)
    print("All three metrics passed.")
