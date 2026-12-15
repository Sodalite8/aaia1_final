# Set by build.args in docker-compose.yml
#   CPU : ubuntu:24.04
#   CUDA: nvidia/cuda:<version>-base-ubuntu24.04
ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

# Install curl and CA certificates
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Install uv, pinned to the same version as the local uv
#   - Download and run separately so that a failed download stops the build
#   - UV_UNMANAGED_INSTALL: install only into the given directory,
#     without editing shell configuration
RUN curl -LsSf https://astral.sh/uv/0.13.8/install.sh -o /tmp/uv-install.sh \
 && env UV_UNMANAGED_INSTALL=/usr/local/bin sh /tmp/uv-install.sh \
 && rm /tmp/uv-install.sh

# Keep the virtual environment outside the mounted workspace/, and activate it.
# Register virtual environment path to environment variables
# Add venv directory to PATH
ENV UV_PROJECT_ENVIRONMENT=/home/ubuntu/.local/.venv \
    VIRTUAL_ENV=/home/ubuntu/.local/.venv \
    PATH=/home/ubuntu/.local/.venv/bin:${PATH}

# The ubuntu user (UID 1000) already exists in both base images
USER ubuntu

# Activate the virtual environment in interactive shells once it exists
# (it is created by uv sync after the container starts)
RUN echo '[ -f "$VIRTUAL_ENV/bin/activate" ] && . "$VIRTUAL_ENV/bin/activate"' \
    >> /home/ubuntu/.bashrc
