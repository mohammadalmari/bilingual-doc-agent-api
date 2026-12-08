# The API's image, for compose.yaml. Production settings: nothing here turns
# FASTAPI_DEBUG on.

# --- build: the virtual environment ---------------------------------------
FROM python:3.14.4-slim AS build

# The uv CI uses.
COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app
COPY pyproject.toml uv.lock ./

# The lock's torch on Linux brings the CUDA libraries, gigabytes no container
# here uses: the models in it run on CPU (ADR 7), and on Linux with a GPU it
# is Ollama that uses the GPU. So torch comes from PyTorch's CPU-only index,
# and everything else exactly as locked, without the packages only CUDA
# torch needs (triton, nvidia-*, cuda-*).
#
# Every file is checked against a hash, as `uv sync` would: the lock's for
# the rest, and these for the two CPU wheels, from that index's listing. They
# are tied to the lock's torch version: the build stops when the lock moves
# on, and these move with it.
ARG TORCH_VERSION=2.15.0
ARG TORCH_CPU_SHA256_AARCH64=01bdc7d291e3f6b5c03cf72d8a1718a5012d9fad5f380e67b563b0a76592055a
ARG TORCH_CPU_SHA256_X86_64=f089c94912c955269a20e5fee6b6a371209b610849c9ece26e908a748d87a723
RUN uv export --frozen --no-dev --no-hashes --no-emit-project --no-header \
        --no-annotate --output-file names.txt \
    && grep -q -x "torch==${TORCH_VERSION}" names.txt \
        || { echo "uv.lock's torch is not ${TORCH_VERSION}: update the Dockerfile's pins" >&2; exit 1; } \
    && cuda_only=$(grep -o -E '^(torch|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+)==' names.txt \
        | sed 's/==$//; s/^/--no-emit-package /') \
    && uv export --frozen --no-dev --no-emit-project --no-header --no-annotate \
        $cuda_only --output-file requirements.txt \
    && printf 'torch==%s+cpu --hash=sha256:%s --hash=sha256:%s\n' "$TORCH_VERSION" \
        "$TORCH_CPU_SHA256_AARCH64" "$TORCH_CPU_SHA256_X86_64" > torch.txt \
    && uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-deps --require-hashes \
        --index-url https://download.pytorch.org/whl/cpu -r torch.txt \
    && uv pip install --python /app/.venv/bin/python --no-deps --require-hashes \
        -r requirements.txt

# --- run -------------------------------------------------------------------
FROM python:3.14.4-slim

RUN useradd --create-home --uid 1000 app

WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY alembic.ini pyproject.toml ./
COPY migrations ./migrations
COPY app ./app
# What each chat model costs, for the tracing profile's cost per question.
COPY evals/prices.toml ./evals/prices.toml
# Production writes error.log and security.log here.
RUN mkdir logs && chown app:app logs

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    # The models are mounted read-only from the host's Hugging Face cache,
    # and nothing is ever fetched from the hub.
    HF_HOME=/models/huggingface \
    HF_HUB_OFFLINE=1

USER app
EXPOSE 8000

# Behind the proxy in compose.yaml, which shares this container's network:
# listening on 127.0.0.1 makes the proxy the only way in, and uvicorn trusts
# X-Forwarded-Proto from 127.0.0.1 alone by default.
CMD ["fastapi", "run", "--host", "127.0.0.1", "--port", "8000", "--proxy-headers"]
