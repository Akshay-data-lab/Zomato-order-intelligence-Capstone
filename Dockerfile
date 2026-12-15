# Part E task 2 — container image for the FastAPI service.
#
# Slim Python base, requirements copied and installed before the code
# so the dependency layer is cached and only rebuilt when
# requirements.txt changes. The PyTorch CPU wheel comes from the
# extra index (also declared at the top of requirements.txt): a
# pinned torch from the default PyPI index on Linux would pull in
# the CUDA libraries and make a multi-gigabyte image. Current
# XGBoost Linux wheels already bundle the OpenMP runtime, so no
# apt-get install -y libgomp1 is needed.
#
# Note: chroma_store/ is git-ignored and absent from the build
# context, and the embedding / cross-encoder models are downloaded
# on first use, so inside the container /support/ask returns the
# refusal string with refused=true until the index is rebuilt with
# scripts/partD_build_index.py and the models are available. The
# prediction endpoints need only models/, which is copied in.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
