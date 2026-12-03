from mpi4py import MPI
import numpy as np


def make_test_vectors(comm):
    rank = comm.Get_rank()
    rng = np.random.default_rng(seed=100 + rank)

    n_local = int(rng.integers(50, 200))

    my_n = np.array([n_local], dtype=np.int64)
    offset = np.zeros(1, dtype=np.int64)
    comm.Exscan(my_n, offset, op=MPI.SUM)
    if rank == 0:
        offset[0] = 0

    x = np.arange(offset[0], offset[0] + n_local, dtype=np.float64)
    v1 = np.ones(n_local, dtype=np.float64)
    v2 = 0.5 * v1 + np.sin(0.1 * x)
    v3 = 0.3 * v1 - 0.6 * v2 + np.cos(0.2 * x)
    return v1, v2, v3


def dist_dot(comm, u_loc, v_loc):
    local_sum = np.array([np.dot(u_loc, v_loc)], dtype=np.float64)
    global_sum = np.zeros(1, dtype=np.float64)
    comm.Allreduce(local_sum, global_sum, op=MPI.SUM)
    return float(global_sum[0])


def dist_norm(comm, u_loc):
    return float(np.sqrt(dist_dot(comm, u_loc, u_loc)))


def gather_uneven(comm, local_vec):
    rank, size = comm.Get_rank(), comm.Get_size()

    my_n = np.array([len(local_vec)], dtype=np.int64)
    counts = np.empty(size, dtype=np.int64) if rank == 0 else None
    comm.Gather(my_n, counts, root=0)

    if rank == 0:
        displs = np.zeros(size, dtype=np.int64)
        displs[1:] = np.cumsum(counts[:-1])
        full_vec = np.empty(np.sum(counts), dtype=np.float64)
        recv_box = [full_vec, counts, displs, MPI.DOUBLE]
    else:
        full_vec, recv_box = None, None

    comm.Gatherv(local_vec, recv_box, root=0)
    return full_vec
