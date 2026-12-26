NVM_BIN := $(shell ls -d $$HOME/.nvm/versions/node/*/bin 2>/dev/null | sort -V | tail -n 1)
ifneq ($(NVM_BIN),)
export PATH := $(NVM_BIN):$(PATH)
endif

.PHONY: install format lint test export-fp32 validate-onnx benchmark quality-gate mlflow-ui copy-model web-install web-dev web-build pipeline clean

install:
	python -m pip install --upgrade pip
	pip install -e ".[dev]"

format:
	ruff check --fix src tests
	ruff format src tests

lint:
	ruff check src tests
	ruff format --check src tests

test:
	pytest -v

export-fp32:
	python -m cv_mlops.export --precision fp32

validate-onnx:
	python -m cv_mlops.validate_onnx --model models/yolo26n_fp32.onnx --runs 10

benchmark:
	python -m cv_mlops.benchmark_mlflow --tracking-uri sqlite:///mlflow.db --runs 10

quality-gate:
	python -m cv_mlops.quality_gate

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

copy-model:
	mkdir -p web/public/models
	cp models/yolo26n_fp32.onnx web/public/models/yolo26n_fp32.onnx

web-install:
	cd web && npm install

web-dev:
	cd web && npm run dev

web-build:
	cd web && npm run build

pipeline:
	bash scripts/run_pipeline.sh

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache web/dist