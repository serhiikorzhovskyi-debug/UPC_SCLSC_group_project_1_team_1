import cupy as cp
import numpy as np

import metrics as m
from benchmark import benchmark, sizes


def explicit(a, b):
    diff = a - b
    absolute = cp.abs(diff)
    mean = cp.mean(absolute)
    maximum = cp.max(absolute)
    relative = cp.sqrt(cp.sum(diff**2)) / cp.sqrt(cp.sum(a**2))
    return mean, maximum, relative


def direct(a, b):
    return m.mean_gpu(a, b), m.max_gpu(a, b), m.relative_gpu(a, b)


if __name__ == "__main__":
    print("N explicit_ms direct_ms")
    for n in sizes:
        a, b = m.make_inputs(n, np.float32)
        x = cp.asarray(a)
        y = cp.asarray(b)

        first = explicit(x, y)
        second = direct(x, y)
        for i in range(3):
            np.testing.assert_allclose(first[i].get(), second[i].get(),
                                       rtol=1e-5)

        t_explicit = benchmark(explicit, x, y, gpu=True)
        t_direct = benchmark(direct, x, y, gpu=True)
        print(n, f"{t_explicit * 1000:.5f}", f"{t_direct * 1000:.5f}")
