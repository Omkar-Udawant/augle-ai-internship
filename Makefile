# Augle AI internship - Makefile shortcuts
# Windows users: run the commands directly in PowerShell/CMD (make may not be installed).

.PHONY: install scrape annotate train audit demo test clean

PYTHON ?= python

install:
	$(PYTHON) -m venv .venv
	.venv/Scripts/activate  # Windows
	# source .venv/bin/activate  # Linux/macOS
	$(PYTHON) -m pip install -r requirements.txt
	playwright install chromium

scrape:
	$(PYTHON) collect_and_annotate.py scrape --out data/raw --target 240

annotate:
	$(PYTHON) collect_and_annotate.py annotate --raw data/raw --out data/coco

train:
	$(PYTHON) train.py --annotations data/coco/annotations.json --images data/raw/images --epochs 40 --lr 5e-4 --patience 10

audit:
	$(PYTHON) llm_auditor.py build
	$(PYTHON) llm_auditor.py demo

demo: audit

test:
	$(PYTHON) -m pytest -q tests

clean:
	rm -rf data runs artifacts .venv __pycache__ augle/__pycache__ tests/__pycache__ scripts/__pycache__
