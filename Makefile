.PHONY: all install test run clean

SEED ?= 20260727

all: install test run

install:
	pip install -e ".[dev]"

test:
	pytest -q

run:
	python -m lts.cli run-all --seed $(SEED)

clean:
	rm -rf results/*.csv results/RESULTS.md results/PAPER_NUMBERS.md figures/*.pdf figures/*.png
