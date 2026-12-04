.PHONY: install scrape annotate validate train audit demo test lint

install:
	python -m pip install -r requirements.txt
	playwright install chromium

scrape:
	python collect_and_annotate.py scrape --out data/raw --target 240

annotate:
	python collect_and_annotate.py annotate --raw data/raw --out data/coco

validate:
	python collect_and_annotate.py validate --annotations data/coco/annotations.json

train:
	python train.py --annotations data/coco/annotations.json --images data/raw/images --epochs 40 --lr 5e-4 --patience 10

audit:
	python llm_auditor.py build

demo:
	python llm_auditor.py demo

test:
	python -m pytest -q tests

lint:
	ruff check augle collect_and_annotate.py dataset.py train.py llm_auditor.py tests
	ruff format --check augle collect_and_annotate.py dataset.py train.py llm_auditor.py tests
