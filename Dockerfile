FROM python:3.12.7-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data
RUN mkdir -p results

# Default: end-to-end demo on the bundled sample data (prices, parity, benchmarks, elasticity).
CMD ["python", "-m", "bondengine.demo"]
