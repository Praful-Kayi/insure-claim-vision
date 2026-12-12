# InsureClaim Vision — inference service image.
#
# NOTE ON THE BASE IMAGE
# PyTorch publishes no musl (Alpine) wheels, and building torch from source in
# the image is a multi-hour, multi-GB operation. This service image therefore
# uses the official Debian-based python image and is intended for self-hosting
# (docker compose up) — it is NOT the image AppJet builds for the web dashboard,
# which is a separate Alpine Node image at the repository root. Keeping them
# separate is deliberate: the dashboard must not carry 2 GB of CUDA-adjacent
# libraries it never uses.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/opt/torch \
    PORT=8000

# OS packages refreshed at build time; no curl/wget needed at runtime.
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libpq5 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU wheels only: the service runs on CPU in production for cost reasons.
COPY ml/requirements.txt ./ml/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r ml/requirements.txt \
    && pip install --no-cache-dir fastapi==0.115.5 uvicorn[standard]==0.32.1 psycopg[binary]==3.2.3 psycopg-pool==3.2.3

COPY ml ./ml
COPY shared ./shared

# Model checkpoints are mounted or copied in at deploy time (they are large and
# git-ignored); the service reports them as "missing" until then.
RUN mkdir -p /app/ml/artifacts && chown -R 10001:10001 /app /opt/torch

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

CMD ["uvicorn", "ml.service.main:app", "--host", "0.0.0.0", "--port", "8000"]
