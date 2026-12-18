.PHONY: install test spec-check serve docker-build docker-up

install:
	pip install -e ".[web]"

test:
	python -m unittest discover -s tests -v

spec-check:
	python -m spatial_imc.cli check-specs

serve:
	python -m spatial_imc.cli serve --host 127.0.0.1 --port 8000

docker-build:
	docker build -t spatial-imc-studio:latest .

docker-up:
	docker compose up --build
