#!/bin/bash
#SBATCH --partition new-nodo.q

# Esto asume que tienes cargado el modulo openmpi
module load openmpi/4.1.1
mpicc -lm common/*.h layer/*.h main.h training/*.h configuration/*.h initialize/*.h randomizer/*.h common/*.c layer/*.c training/*.c configuration/*.c initialize/*.c randomizer/*.c main.c -o main

# -np deberia cambiar segun el numero de clusters
mpirun -np 4 main
