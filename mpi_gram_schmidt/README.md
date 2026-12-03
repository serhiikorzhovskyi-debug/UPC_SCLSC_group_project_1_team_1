\# MPI Gram-Schmidt



\*\*Students:\*\* Korzhovskyi Serhii, Rubio Camarero Adrián, Albesa Copete Marc.



We use MPI to turn three distributed vectors into an orthonormal basis.

Each process starts with its own local length. `Exscan` finds its offset,

and `Allreduce` combines the local dot products and norms. The vectors

stay distributed during Gram-Schmidt.



\## Run



Install an MPI (https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi).

Then run these commands from the root:



```powershell

python -m pip install -r mpi\_gram\_schmidt/requirements.txt

mpiexec -n 1 python mpi\_gram\_schmidt/orthogonalize.py

mpiexec -n 3 python mpi\_gram\_schmidt/orthogonalize.py

mpiexec -n 5 python mpi\_gram\_schmidt/orthogonalize.py

```



The norms should be close to 1 and the cross dot products close to 0.

The input length can change with the number of processes.



\## Tests



```powershell

mpiexec -n 1 python mpi\_gram\_schmidt/check\_mpi.py

mpiexec -n 3 python mpi\_gram\_schmidt/check\_mpi.py

mpiexec -n 5 python mpi\_gram\_schmidt/check\_mpi.py

```



The tests check dot products, norms, orthogonality, the original vector space, local sizes, unchanged inputs,

uneven gathering, an empty piece on rank 0 when there are several ranks,

and the four-vector challenge. The given algorithm expects linearly

independent vectors.



