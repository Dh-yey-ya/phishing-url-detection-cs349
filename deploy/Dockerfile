# Container for AWS App Runner, ECS/Fargate, or any Docker host.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /srv

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Only what inference needs: the feature code, the serving code and the bundle.
COPY src/__init__.py src/features.py src/serving.py ./src/
COPY app ./app
COPY models/serving.npz models/serving_meta.json ./models/

# Run as a non-root user.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser /srv
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=4s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz',timeout=3).status==200 else 1)"

# 2 workers keeps memory small; the model is loaded lazily per worker.
CMD ["gunicorn","--bind","0.0.0.0:8080","--workers","2","--threads","4",\
     "--timeout","30","--access-logfile","-","app.app:app"]
