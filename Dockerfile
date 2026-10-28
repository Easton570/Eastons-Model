FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app
RUN useradd --create-home --uid 1000 appuser && chown appuser:appuser /app
COPY requirements*.txt ./
RUN pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-web.txt
COPY --chown=appuser:appuser . .
USER appuser
RUN python download_model.py

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=4)"
CMD ["python", "serve.py", "--host", "0.0.0.0", "--port", "7860", "--device", "cpu", "--offline"]
