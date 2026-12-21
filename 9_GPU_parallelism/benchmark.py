
import time
import cupy as cp
import numpy as np

import metrics as m


def benchmark(function, *args, gpu=False, repeats=7):
    """Return the median execution time in seconds."""

    # Warm-up
    function(*args)

    if gpu:
        cp.cuda.Stream.null.synchronize()

    times = []

    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)

        if gpu:
            cp.cuda.Stream.null.synchronize()

        times.append(time.perf_counter() - start)

    return np.median(times)


def with_transfers(operation, a, b):
    x = cp.asarray(a)
    y = cp.asarray(b)
    return cp.asnumpy(operation(x, y))


sizes = [10**2, 10**3, 10**4, 10**5, 10**6, 10**7]


if __name__ == "__main__":
    operations = [
        ("mean", m.mean_cpu, m.mean_gpu),
        ("max", m.max_cpu, m.max_gpu),
        ("relative", m.relative_cpu, m.relative_gpu),
    ]

    print("dtype N metric CPU_ms GPU_ms full_ms GPU_speedup full_speedup")

    for dtype in [np.float32, np.float64]:
        tol = 1e-5 if dtype == np.float32 else 1e-12

        for n in sizes:
            a, b = m.make_inputs(n, dtype)
            x = cp.asarray(a)
            y = cp.asarray(b)

            for name, cpu, gpu in operations:
                expected = cpu(a, b)
                result = cp.asnumpy(gpu(x, y))
                full = with_transfers(gpu, a, b)

                np.testing.assert_allclose(result, expected, rtol=tol)
                np.testing.assert_allclose(full, expected, rtol=tol)

                t_cpu = benchmark(cpu, a, b)
                t_gpu = benchmark(gpu, x, y, gpu=True)
                t_full = benchmark(with_transfers, gpu, a, b, gpu=True)

                print(
                    a.dtype, n, name,
                    f"{t_cpu * 1000:.5f} {t_gpu * 1000:.5f}",
                    f"{t_full * 1000:.5f}",
                    f"{t_cpu / t_gpu:.3f} {t_cpu / t_full:.3f}"
                )
