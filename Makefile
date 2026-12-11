PYTHON ?= python3
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
.PHONY: check demo bench
check:
	$(PYTHON) -m compileall -q contrastive tests benchmarks
	$(PYTHON) -m unittest discover -s tests -v
demo:
	$(PYTHON) -m contrastive --pairs 17 --workers 3 --batch 11 --steps 2
bench:
	$(PYTHON) benchmarks/run.py
