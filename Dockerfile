FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --disable-pip-version-check -r requirements.txt && python -m pip check
CMD ["python", "scripts/transcribe_local.py", "--help"]

FROM base AS gpu
RUN python -m pip install --no-cache-dir --disable-pip-version-check nvidia-cublas-cu12==12.6.4.1 nvidia-cudnn-cu12==9.5.1.17
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
COPY scripts/ scripts/
COPY tests/ tests/
RUN python -m unittest discover -s tests

FROM base AS cpu
COPY scripts/ scripts/
COPY tests/ tests/
RUN python -m unittest discover -s tests
