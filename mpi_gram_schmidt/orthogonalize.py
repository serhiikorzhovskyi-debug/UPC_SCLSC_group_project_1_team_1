from mpi4py import MPI
import numpy as np

from mpi_helpers import (
    dist_dot, dist_norm, gather_uneven, make_test_vectors,
)


def orthonormalize_three(comm, v1, v2, v3):

    w1, w2, w3 = v1.copy(), v2.copy(), v3.copy()

    q1 = w1 / dist_norm(comm, w1)

    local_p = np.array([np.dot(q1, w2), np.dot(q1, w3)], dtype=np.float64)
    global_p = np.zeros(2, dtype=np.float64)
    comm.Allreduce(local_p, global_p, op=MPI.SUM)
    w2 -= global_p[0] * q1
    w3 -= global_p[1] * q1

    q2 = w2 / dist_norm(comm, w2)

    w3 -= dist_dot(comm, q2, w3) * q2

    q3 = w3 / dist_norm(comm, w3)

    return q1, q2, q3


def check_basis(comm, q1, q2, q3):
    rank = comm.Get_rank()

    n1, n2, n3 = (
        dist_norm(comm, q1), dist_norm(comm, q2), dist_norm(comm, q3)
    )

    d12 = dist_dot(comm, q1, q2)
    d13 = dist_dot(comm, q1, q3)
    d23 = dist_dot(comm, q2, q3)
    if rank == 0:
        print(f"Norms (want 1.0): {n1:.6f}, {n2:.6f}, {n3:.6f}")
        print(f"Dots (want 0.0): {d12:.2e}, {d13:.2e}, {d23:.2e}")


def orthonormalize_vectors(comm, vectors):
    work = [vector.copy() for vector in vectors]
    basis = []
    for i, vector in enumerate(work):
        length = dist_norm(comm, vector)
        if length == 0.0:
            raise ValueError("The vectors must be linearly independent.")
        q = vector / length
        basis.append(q)
        for j in range(i + 1, len(work)):
            work[j] -= dist_dot(comm, q, work[j]) * q
    return basis


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    v1, v2, v3 = make_test_vectors(comm)

    q1, q2, q3 = orthonormalize_three(comm, v1, v2, v3)

    check_basis(comm, q1, q2, q3)

    q1_full = gather_uneven(comm, q1)
    if rank == 0:
        print(
            "Successfully built orthonormal basis of global length "
            f"N = {len(q1_full)}!"
        )


if __name__ == "__main__":
    main()
