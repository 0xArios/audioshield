.PHONY: install install-gpu test lint smoke data-dev data-test
install:
	pip install -e ".[dev]"
install-gpu:
	pip install -e ".[dev,torch,quality]"
test:
	pytest -q
lint:
	ruff check src tests scripts
smoke:  # first thing to run on Kaggle/Colab: real models + tiny PGD
	python scripts/smoke_models.py

data-dev:   # LibriSpeech dev-clean -> data/LibriSpeech/dev-clean
	bash scripts/get_librispeech.sh dev-clean data
data-test:
	bash scripts/get_librispeech.sh test-clean data
