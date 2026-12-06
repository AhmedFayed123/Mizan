
.PHONY: help test install clean

help:
	@echo "Mizan available commands:"
	@echo "  make install  - Install project dependencies"
	@echo "  make test     - Run tests"
	@echo "  make clean    - Remove Python cache files"

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest -v

clean:
	python -c "import shutil; from pathlib import Path; [shutil.rmtree(p) for p in Path('.').rglob('__pycache__') if p.is_dir()]"
