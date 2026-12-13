PYTHON ?= /home/maverick/miniconda3/bin/python
CONFIG ?= configs/default.yaml
PLACE ?= Pune, India
SENSOR ?= liss3

.PHONY: help eda preprocess baselines train train-wald eval onnx infer viz all city city-prompt test clean

help:
	@echo "LUMEN Pipeline Targets (via main.py):"
	@echo "  make eda         - Inspect raw VIIRS and optical rasters"
	@echo "  make preprocess  - Align VIIRS to 384m UTM grid (16x of 24m ISRO LISS-3) and build tiles"
	@echo "  make baselines   - Benchmark Bicubic & Optical-Index Disaggregation"
	@echo "  make train       - Train 24m ISRO Physics-Guided Dual-Branch U-Net"
	@echo "  make train-wald  - Train Wald's Protocol (1.536km -> 384m) model"
	@echo "  make eval        - Run 4-pillar quantitative evaluation"
	@echo "  make onnx        - Export FP32/INT8 ONNX and benchmark CPU latency"
	@echo "  make infer       - Run tiled full-scene GeoTIFF inference"
	@echo "  make viz         - Generate comparison & diagnostic figures"
	@echo "  make city        - Run any Indian city via ISRO Bhoonidhi using .env (PLACE='...' SENSOR=liss3)"
	@echo "  make city-prompt - Run any Indian city via ISRO Bhoonidhi with interactive password prompt"
	@echo "  make all         - Execute full end-to-end pipeline"
	@echo "  make test        - Run pytest unit and artifact verification suite"

eda:
	$(PYTHON) main.py eda --config $(CONFIG)

preprocess:
	$(PYTHON) main.py preprocess --config $(CONFIG)

baselines:
	$(PYTHON) main.py baselines --config $(CONFIG)

train:
	$(PYTHON) main.py train --config $(CONFIG)

train-wald:
	$(PYTHON) main.py train_wald --config $(CONFIG)

eval:
	$(PYTHON) main.py eval --config $(CONFIG)

onnx:
	$(PYTHON) main.py onnx --config $(CONFIG)

infer:
	$(PYTHON) main.py infer --config $(CONFIG)

viz:
	$(PYTHON) main.py viz --config $(CONFIG)

city:
	$(PYTHON) main.py city --place "$(PLACE)" --source bhoonidhi --sensor $(SENSOR) --config $(CONFIG)

city-prompt:
	$(PYTHON) main.py city --place "$(PLACE)" --source bhoonidhi --sensor $(SENSOR) --bhoonidhi-prompt --config $(CONFIG)

all:
	$(PYTHON) main.py all --config $(CONFIG)

test:
	$(PYTHON) -m pytest

clean:
	rm -rf .pytest_cache src/__pycache__ tests/__pycache__
