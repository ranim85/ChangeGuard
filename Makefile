.PHONY: install data train-jit train-logs train figures test lint api demo docker

install:            ## install package + dev tools
	pip install -e ".[dev,demo]"

data:               ## download ApacheJIT, HDFS sessions and commit messages
	bash scripts/download_data.sh

train-jit:          ## benchmark all change-risk models (~10 min on CPU)
	python -m changeguard.training.train_jit --config configs/jit.yaml

train-logs:         ## train GRU / LSTM log anomaly detectors (~5 min on CPU)
	python -m changeguard.training.train_logs --config configs/logs.yaml

train: train-jit train-logs

figures:            ## regenerate README figures + reports/results.md
	python scripts/make_figures.py

test:
	pytest -q

lint:
	ruff check src tests app scripts

api:                ## REST API on http://localhost:8000/docs
	uvicorn changeguard.api:app --host 0.0.0.0 --port 8000

demo:               ## Gradio UI on http://localhost:7860
	python app/demo.py

docker:
	docker build -t changeguard:latest .
