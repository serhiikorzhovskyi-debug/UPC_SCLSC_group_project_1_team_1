# GPU parallelism

We compare the mean absolute, maximum absolute and relative Euclidean
differences of two arrays using NumPy and CuPy.

## Run

Use Python with NumPy and CuPy on an NVIDIA GPU. On Linux or WSL2, run
`nvidia-smi`. For CUDA 12.x install `python -m pip install numpy "cupy-cuda12x[ctk]"`.
For CUDA 13.x use `cupy-cuda13x[ctk]` instead.

From the repository root run

```bash
python 9_GPU_parallelism/metrics.py
python 9_GPU_parallelism/benchmark.py
python 9_GPU_parallelism/intermediate.py
```

The first script checks a small example. For each size and type we use
NumPy seed 42 and copy the same arrays to the GPU. Sizes go from 100 to
10,000,000 in steps of ×10. We check the results, warm up once and report
the median of seven runs in milliseconds. We wait for the GPU after each run.

- `benchmark.py` times each metric separately for float32 and float64.
  GPU time uses inputs already on the GPU. Full time also includes copying
  both inputs to the GPU and one result back. Speedup = CPU time / GPU time
  for each case. Input generation is outside the timer.
- `intermediate.py` times all three metrics together on the GPU in float32.
  It compares reusing the differences with writing each expression directly.
