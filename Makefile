# Makefile — MLOps Batch Pipeline convenience targets

PYTHON     := python
IMAGE_NAME := mlops-task
INPUT      := data.csv
CONFIG     := config.yaml
OUTPUT     := metrics.json
LOG        := run.log

.PHONY: all install generate run docker-build docker-run clean help

## Default target
all: run

## Install Python dependencies
install:
	$(PYTHON) -m pip install -r requirements.txt

## Generate deterministic data.csv (only needed if running from scratch)
generate:
	$(PYTHON) generate_data.py

## Run the pipeline locally
run:
	$(PYTHON) run.py \
		--input    $(INPUT)  \
		--config   $(CONFIG) \
		--output   $(OUTPUT) \
		--log-file $(LOG)

## Build Docker image
docker-build:
	docker build -t $(IMAGE_NAME) .

## Run Docker container
docker-run:
	docker run --rm $(IMAGE_NAME)

## Remove generated outputs
clean:
	del /f $(OUTPUT) $(LOG) 2>nul || true

## Show available targets
help:
	@echo "make install       — install dependencies"
	@echo "make generate      — create data.csv"
	@echo "make run           — run pipeline locally"
	@echo "make docker-build  — build Docker image"
	@echo "make docker-run    — run Docker container"
	@echo "make clean         — remove metrics.json and run.log"
