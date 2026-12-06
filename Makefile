IMAGE ?= yubi-p1-bond-pricing
VENV  ?= .venv

.PHONY: run test local local-test freeze-check
# ONE COMMAND: build the container and run the full end-to-end demo (~1 min).
run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

# Run the whole automated suite (unit, edge-case, property-based invariants, QuantLib oracle) in Docker.
test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) pytest

# Same thing without Docker (needs Python 3.12).
local:
	python3 -m venv $(VENV) && $(VENV)/bin/pip install -q -r requirements-dev.txt
	PYTHONPATH=src $(VENV)/bin/python -m bondengine.demo

local-test:
	python3 -m venv $(VENV) && $(VENV)/bin/pip install -q -r requirements-dev.txt
	$(VENV)/bin/pytest
