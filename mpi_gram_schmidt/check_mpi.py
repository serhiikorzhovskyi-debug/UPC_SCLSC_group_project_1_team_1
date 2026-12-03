import numpy as np
from mpi4py import MPI

from mpi_helpers import (
    dist_dot,
    dist_norm,
    gather_uneven,
    make_test_vectors,
)
from orthogonalize import orthonormalize_three, orthonormalize_vectors


def require(comm, condition, message):

    if not comm.allreduce(bool(condition), op=MPI.LAND):
        raise AssertionError(message)


def check_helpers(comm):
    rank, size = comm.Get_rank(), comm.Get_size()
    local = np.full(rank + 1, rank + 1, dtype=np.float64)
    ones = np.ones_like(local)
    expected_dot = size * (size + 1) * (2 * size + 1) / 6
    expected_norm = size * (size + 1) / 2
    require(comm, np.isclose(dist_dot(comm, local, ones), expected_dot),
            "Distributed dot product is wrong")
    require(comm, np.isclose(dist_norm(comm, local), expected_norm),
            "Distributed norm is wrong")
    full = gather_uneven(comm, local)
    correct = full is None
    if rank == 0:
        expected = np.concatenate([
            np.full(k, k, dtype=np.float64) for k in range(1, size + 1)
        ])
        correct = np.array_equal(full, expected)
    require(comm, correct, "Uneven gathering changed values or order")


def check_case(comm, vectors, use_list=False):
    original = [v.copy() for v in vectors]
    if use_list:
        basis = orthonormalize_vectors(comm, vectors)
    else:
        basis = orthonormalize_three(comm, *vectors)
    require(comm, len(basis) == len(original), "Wrong number of vectors")
    require(comm, all(q.shape == v.shape for q, v in zip(basis, original)),
            "Local vector sizes changed")
    require(comm, all(np.array_equal(a, b) for a, b in zip(vectors, original)),
            "Input vectors changed")

    q_local = np.column_stack(basis)
    v_local = np.column_stack(original)
    gram = np.zeros((len(basis), len(basis)), dtype=np.float64)
    comm.Allreduce(q_local.T @ q_local, gram, op=MPI.SUM)
    require(comm, np.allclose(gram, np.eye(len(basis)), rtol=0, atol=1e-10),
            "Norms are not 1 or cross dot products are not 0")

    coefficients = np.zeros_like(gram)
    comm.Allreduce(q_local.T @ v_local, coefficients, op=MPI.SUM)
    require(
        comm,
        np.allclose(q_local @ coefficients, v_local,
                    rtol=1e-10, atol=1e-10),
        "The basis does not span the original vectors",
    )

    pieces = comm.gather(basis[0], root=0)
    full = gather_uneven(comm, basis[0])
    correct = full is None
    if comm.Get_rank() == 0:
        correct = np.array_equal(full, np.concatenate(pieces))
    require(comm, correct, "Gathered basis is wrong")


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    check_helpers(comm)
    vectors = make_test_vectors(comm)
    check_case(comm, vectors)

    if size > 1:

        empty_on_rank_zero = [v[:0] if rank == 0 else v for v in vectors]
        check_case(comm, empty_on_rank_zero)

    rng = np.random.default_rng(900 + rank)
    fourth = rng.standard_normal(len(vectors[0]))
    check_case(comm, [*vectors, fourth], use_list=True)
    if rank == 0:
        print(f"PASS: MPI tests with {size} process(es)")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
