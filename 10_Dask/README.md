# Dask linear regression

Korzhovskyi Serhii, Rubio Camarero Adrián, Albesa Copete Marc

We use Dask to fit a linear regression model under a 350 MiB memory limit.
Both scripts generate the data locally in blocks. No download is needed.

## Run

Run these commands from the repository root. The two arguments to
`experiment.py` are the number of rows per block and the number of Dask
worker threads.

```bash
python -m pip install -r 10_Dask/requirements.txt
python 10_Dask/lab_starter.py
python 10_Dask/experiment.py 100000 8
```

## Starter

We processed a 2,500,000 × 80 matrix in blocks of 25,000 rows using two
worker threads. Dask computed XᵀX and Xᵀy together in one pass. NumPy then
solved the resulting 80 × 80 system.

The run **passed both checks** in 1.63 s. Peak resident memory (RSS) was
80.8 MiB against a 350 MiB limit, and the relative L2 weight error was
`1.472440e-04`, below the `1e-3` threshold.

## Slide experiment

We used a 10,000,000 × 20 matrix and ran each configuration in a fresh
process. Time includes fitting the model and computing the mean squared
error (MSE). The Memory column shows whether peak RSS stayed at or below
350 MiB. All nine runs had a maximum absolute weight error below 0.0001
and an MSE close to the noise variance of 0.0025.

| Rows per block | Workers | Time (s) | Peak RSS (MiB) | Memory | Max error | MSE |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 1,000 | 1 | 31.10 | 357.5 | FAIL | 3.064e-05 | 0.002501 |
| 1,000 | 2 | 27.52 | 356.5 | FAIL | 3.064e-05 | 0.002501 |
| 1,000 | 8 | 25.01 | 355.8 | FAIL | 3.064e-05 | 0.002501 |
| 100,000 | 1 | 4.05 | 65.0 | PASS | 4.327e-05 | 0.002498 |
| 100,000 | 2 | 2.45 | 80.3 | PASS | 4.327e-05 | 0.002498 |
| 100,000 | 8 | 1.21 | 182.1 | PASS | 4.327e-05 | 0.002498 |
| 2,500,000 | 1 | 3.92 | 1,664.7 | FAIL | 4.317e-05 | 0.002499 |
| 2,500,000 | 2 | 2.29 | 1,680.5 | FAIL | 4.317e-05 | 0.002499 |
| 2,500,000 | 8 | 1.28 | 1,760.9 | FAIL | 4.317e-05 | 0.002499 |

Our fastest passing run used **100,000 rows per block and 8 workers**.
Increasing the worker count from 1 to 8 at this block size cut the time
from 4.05 s to 1.21 s (3.35× faster). Processing more blocks concurrently
raised peak RSS from 65.0 MiB to 182.1 MiB.

Only the 100,000-row blocks met the memory limit. With 1,000 rows per
block, Dask had to schedule work for 10,000 blocks, adding overhead.
At 2,500,000 rows per block, a single block of the input matrix occupied
about 381.5 MiB, already over budget.
