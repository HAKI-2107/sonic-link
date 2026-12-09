VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: setup loopback tx rx clean

setup:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

loopback:
	$(PYTHON) -m src.cli loopback --snr 12 "SONIC-LINK://HELLO_LINUX_CLUB_2026"

tx:
	$(PYTHON) -m src.cli tx "Hello over acoustic air-gap!"

rx:
	$(PYTHON) -m src.cli rx --duration 8

clean:
	rm -rf $(VENV) __pycache__ src/__pycache__ *.wav
