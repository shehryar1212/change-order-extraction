.PHONY: install extract test lint

install:
	python -m pip install -e '.[dev]'

# Usage: make extract FILE=samples/input/sample_change_order.txt
extract:
	@test -n "$(FILE)" || (echo "Usage: make extract FILE=<path>" >&2; exit 2)
	@python -m change_order_pipeline extract "FILE=$(FILE)"

test:
	pytest -q

lint:
	ruff check src tests
