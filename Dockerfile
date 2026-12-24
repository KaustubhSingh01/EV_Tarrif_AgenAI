# The read-only tariff API. The same image can run the daily job.
#
#   docker build --tag ev-tariff-remastered .
#   docker run --publish 8000:8000 --volume ./artifacts:/app/artifacts:ro ev-tariff-remastered
#
# Data, models and reports are never copied into the image. They are mounted.

FROM python:3.12-slim AS build
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
RUN pip install --no-cache-dir uv==0.14.0
WORKDIR /app
# Packages first: this layer is rebuilt only when the lockfile changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev

FROM python:3.12-slim
# LightGBM needs the OpenMP runtime, which the slim image leaves out.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --no-create-home ev
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY src ./src
COPY configs ./configs
COPY scripts/run_daily_job.py ./scripts/
RUN mkdir data artifacts logs && chown ev data artifacts logs
ENV PATH=/app/.venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER ev
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["uvicorn", "ev_tariff.serving.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
