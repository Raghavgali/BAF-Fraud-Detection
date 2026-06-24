# Makefile — shortcuts: up / down / train / test / lint / format / build
.PHONY: up down train test lint format build

up:            ## Start the core stack (postgres, minio, mlflow)
	docker compose up -d

down:          ## Stop the stack
	docker compose down

train:         ## Run the reproducible training pipeline
	poetry run python -m fraud_detection.train

test:          ## Run the test suite
	poetry run pytest

lint:          ## Lint + format check (no changes)
	poetry run ruff check .
	poetry run ruff format --check .

format:        ## Auto-format
	poetry run ruff format .

build:         ## Build the serving image
	docker build -t fraud-detection-api:local .