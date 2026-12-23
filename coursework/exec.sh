#!/bin/bash
#SBATCH --partition new-nodo.q

# Esto asume que tienes cargado el modulo openmpi
module load openmpi/4.1.1
mpicc common/*.c layer/*.c training/*.c configuration/*.c initialize/*.c randomizer/*.c main.c -o main -lm

# -np deberia cambiar segun el numero de clusters
mpirun -np 4 main
