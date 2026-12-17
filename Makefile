# Reproduction entry points for LearnedShockCapturing.jl.
#
# Layout: the Julia package sits at the repository root (src, test, elixirs); the rest is
# data, training, reference, experiments, figures and docs.
#
# Override tools on the command line, e.g. `make figures PYTHON=python`.
JULIA   ?= julia
PYTHON  ?= python3
PROJECT ?= .

# Data and split locations used by the training target.
DIM     ?= 1
DATA    ?= data/generated/ensemble_$(DIM)d.h5
SPLITS  ?= data/splits/split_v1.json

# Randomised-ensemble generation settings.
NRUNS   ?= 80
DEGREES ?= 3,5
SEED    ?= 20260831

JLPROJ  = $(JULIA) --project=$(PROJECT)

# Figure scripts that run from files in the repository. The others need the raw per-run
# output of experiments/run_matrix.jl (see README) and are run with `make figures-raw`.
FIG_OFFLINE = fig01_schematic fig05_vortex_convergence fig11_pareto fig12_confusion
FIG_RAW     = fig02_sod fig03_shu_osher fig04_alpha_xt fig06_sedov_contours \
              fig07_riemann2d_schlieren fig09_kelvin_helmholtz fig10_entropy fig13_sedov1d

.PHONY: help data cpp test smoke baselines matrix ablations train figures figures-raw clean

help:
	@echo "make cpp            build and ctest the C++ reference (reference/cpp)"
	@echo "make test           run the Julia package tests"
	@echo "make data           generate the ensemble, label it, write split manifests (CPU, slow)"
	@echo "make smoke          run_matrix.jl --phase smoke"
	@echo "make baselines      run_matrix.jl --phase baselines"
	@echo "make matrix         run_matrix.jl --phase matrix (hundreds of CPU-hours)"
	@echo "make ablations      run_matrix.jl --phase ablations"
	@echo "make train          train Model A and Model B on DATA and SPLITS (GPU or CPU)"
	@echo "make figures        figures that run from files in the repository"
	@echo "make figures-raw    figures that need raw run output (set LSC_RAW_DIR)"
	@echo "Variables: JULIA PYTHON PROJECT DIM DATA SPLITS NRUNS DEGREES SEED"

# --- C++ reference ---------------------------------------------------------
cpp:
	cmake -S reference/cpp -B reference/cpp/build -DCMAKE_BUILD_TYPE=Release
	cmake --build reference/cpp/build
	ctest --test-dir reference/cpp/build --output-on-failure

# --- Julia package tests ---------------------------------------------------
# The Trixi integration tier runs only when LSC_HAS_TRIXI_ENV=1.
test:
	LSC_HAS_TRIXI_ENV=1 $(JLPROJ) -e 'using Pkg; Pkg.instantiate(); Pkg.test()'

# --- data pipeline ---------------------------------------------------------
data:
	$(JLPROJ) data/generate_ensemble.jl --dim $(DIM) --nruns $(NRUNS) --degrees $(DEGREES) --seed $(SEED)
	$(JLPROJ) data/labelling.jl --h5 $(DATA) --dim $(DIM)
	$(JLPROJ) data/split.jl --h5 $(DATA) --dim $(DIM) --seed $(SEED) --train-degrees $(DEGREES)

# --- experiment matrix phases ----------------------------------------------
smoke:
	$(JLPROJ) experiments/run_matrix.jl --phase smoke
baselines:
	$(JLPROJ) experiments/run_matrix.jl --phase baselines
matrix:
	$(JLPROJ) experiments/run_matrix.jl --phase matrix
ablations:
	$(JLPROJ) experiments/run_matrix.jl --phase ablations

# --- training --------------------------------------------------------------
train:
	$(PYTHON) training/train.py --model A --data $(DATA) --splits $(SPLITS)
	$(PYTHON) training/train.py --model B --data $(DATA) --splits $(SPLITS)

# --- figures ---------------------------------------------------------------
figures:
	@for f in $(FIG_OFFLINE); do echo ">> $$f"; $(PYTHON) figures/scripts/$$f.py || exit 1; done
	$(PYTHON) figures/scripts/check_clip.py

figures-raw:
	@for f in $(FIG_RAW); do echo ">> $$f"; $(PYTHON) figures/scripts/$$f.py || exit 1; done
	$(PYTHON) figures/scripts/check_clip.py

clean:
	rm -rf reference/cpp/build
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
