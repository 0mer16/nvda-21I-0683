FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
COPY pytest.ini ./

# Development dataset baked in from the DVC store (data-v2, md5 checked) so the image is self-contained on hosts
# without the repo checkout (e.g. Render). Compose still mounts ./data over /data read-only.
COPY dvc-storage/files/md5/42/b763422347afac23e5491c4f9b03a7 /data/nvda.csv
RUN echo "42b763422347afac23e5491c4f9b03a7  /data/nvda.csv" | md5sum -c -

# Non-root runtime user; /evidence is the persistent named volume.
RUN useradd -m -u 10001 app && mkdir -p /evidence && chown -R app /evidence /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"
CMD ["uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]
