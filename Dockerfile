FROM python:3.11-slim

WORKDIR /app

# System deps for PyMuPDF / Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libmupdf-dev && \
    rm -rf /var/lib/apt/lists/*

COPY requirements-full.txt .
RUN pip install --no-cache-dir -r requirements-full.txt

COPY . .

ENV HOST=0.0.0.0
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)" || exit 1

CMD ["gunicorn", "app.main:app", "-k", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000", "--workers", "2", "--timeout", "120"]
