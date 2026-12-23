# Build and run the MPI neural-network coursework from the repository root.

.PHONY: all dataset run clean

all:
	$(MAKE) -C coursework

dataset:
	./scripts/download_datasets.sh

run: all
	@test -f coursework/datasets/optdigits.tra -a -f coursework/datasets/optdigits.cv || $(MAKE) dataset
	cd coursework && mpirun -np $${NP:-4} ./main

clean:
	$(MAKE) -C coursework clean
