
import argparse

import lab_starter as lab
import dask
import dask.array as da
import numpy as np


def run(rows, workers):
    n, d = 10_000_000, 20
    w_true = np.linspace(-2.0, 2.0, d)

    with lab.PeakMemoryMonitor(limit_mb=350.0, poll_interval_s=0.005) as mon:
        with dask.config.set(scheduler="threads", num_workers=workers):
            rng_x = da.random.default_rng(42)
            rng_e = da.random.default_rng(99)
            X = rng_x.standard_normal((n, d), chunks=(rows, d))
            noise = 0.05 * rng_e.standard_normal((n,), chunks=(rows,))
            y = X @ w_true + noise

            G, c = dask.compute(X.T @ X, X.T @ y)
            w_hat = np.linalg.solve(G, c)
            mse = ((X @ w_hat - y)**2).mean().compute()

    error = np.max(np.abs(w_hat - w_true))
    memory = "PASS" if mon.passed else "FAIL"
    print(
        f"| {rows} | {workers} | {mon.elapsed_s:.2f} | {mon.peak_mb:.1f} "
        f"| {memory} | {error:.3e} | {mse:.6f} |"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", type=int)
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    run(args.rows, args.workers)
