# mpi-neural-network

C neural-network coursework that trains a feed-forward classifier on 32×32 handwritten digits and splits the training loop across MPI ranks.

## English summary

The program reads a configuration file, builds a multilayer network (default 1024–135–10), trains with backpropagation on the UCI Optical Recognition of Handwritten Digits bitmaps, and reports how many test digits were classified correctly. MPI is used to divide the shuffled training patterns among ranks. A reduction or average of weights across ranks is not implemented, so each rank currently keeps its own independently trained network. After training, rank 0 runs the test pass on its local weights.

This repository is UAB high-performance computing coursework. Source files keep the original teaching-code attribution in their headers.

## Requirements

- OpenMPI (`mpicc`, `mpirun`)
- `make` and a C compiler
- `curl` or `wget`, plus `gzip` or `uncompress`
- Python 3 (used by the dataset conversion script)

## Dataset

The training and test files are not stored in git. From the repository root:

```bash
make dataset
```

That downloads `optdigits-orig.tra.Z` and `optdigits-orig.cv.Z` from the UCI Machine Learning Repository, strips the NIST header, and writes:

- `coursework/datasets/optdigits.tra` (1934 training patterns)
- `coursework/datasets/optdigits.cv` (946 test patterns)

Each pattern is 32 lines of 32 characters (`0`/`1`) followed by a label line. Dataset citation: Alpaydin, E. and Kaynak, C. (1998), Optical Recognition of Handwritten Digits, UCI Machine Learning Repository.

## Build and run

```bash
make
make dataset
cd coursework
mpirun -np 4 ./main
```

Or from the root: `make run` (override the rank count with `make run NP=1`).

`coursework/configuration/configfile.txt` holds the default hyperparameters and dataset paths. Run `./main` from `coursework/` so those relative paths resolve. Pass another config path as the first argument if needed.

`coursework/exec.sh` is a historical Slurm script for an OpenMPI cluster. `coursework/seq.sub` is an older sequential Slurm script; the current sources include MPI and should be built with `mpicc`.

## Status

Working:

- The project builds with OpenMPI and `make`.
- With the converted UCI files in place, training and testing run.
- When the number of training patterns is not divisible by the MPI rank count, the last rank now receives the leftover samples. The previous bound compared `rank == size`, which never held, so those samples were skipped.

Unfinished:

- Ranks do not reduce or average weights or gradients after local updates. Training with more than one rank therefore produces separate networks, and only rank 0 is tested.
- No accuracy, timing, or speedup figures are published in this repository.

## Layout

```
coursework/           C sources, default config, Slurm scripts
coursework/datasets/  Dataset notes; bitmap files appear after `make dataset`
scripts/              Dataset download and conversion
Makefile              Root build, dataset, and run targets
```
