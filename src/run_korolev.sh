#!/bin/bash
#SBATCH --job-name=lab03-gemm
#SBATCH --ntasks=32
#SBATCH --time=00:50:00
#SBATCH --partition=batch
#SBATCH -o lab03-%j.out

# Batch submission script for the "Sergey Korolev" cluster.
#
#   sbatch src/run_korolev.sh
#
# Expects a work directory ~/lab03 containing the compiled binary, the input
# matrices in data/ and an out/ directory for the result files.
#
# The MPI implementation is the Intel MPI 5.1.3 module: the openmpi module on
# this cluster points at /usr/lib64/openmpi/bin, which contains no mpicxx.
# Launcher bootstrap is switched to SLURM so Hydra uses the allocation instead of
# trying to ssh between nodes.

set -u

module load intel/mpi5
export I_MPI_HYDRA_BOOTSTRAP=slurm

cd "$HOME/lab03" || exit 1

CSV="lab03_results.csv"
SIZES="${SIZES:-200 400 800 1200 1600 2000}"
RANKS="${RANKS:-1 2 4 8 16 32}"

mkdir -p out

echo "host: $(hostname)  allocation: $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')"
echo "tasks allocated: ${SLURM_NTASKS:-?}"

echo "n,ranks,compute_ms,comm_ms,time_ms,gflops" > "$CSV"

for n in $SIZES; do
  for p in $RANKS; do
    printf "=== N=%s P=%s\n" "$n" "$p"
    mpirun -np "$p" ./matmul "data/A_$n.txt" "data/B_$n.txt" \
        "out/C_${n}_${p}.txt" "$CSV" || echo "  run failed"
  done
done

echo "done"
cat "$CSV"
