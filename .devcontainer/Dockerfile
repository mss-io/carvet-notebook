FROM mcr.microsoft.com/devcontainers/python:3.14-trixie

# uv: copied from the official image instead of using a devcontainer feature.
# Pin a specific version (e.g. :0.x.y) for reproducible builds.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# The uv cache lives in a named volume (see compose.yaml), which is a different
# filesystem from the workspace, so hardlinks won't work. Copy instead.
ENV UV_LINK_MODE=copy \
    UV_CACHE_DIR=/home/vscode/.cache/uv

# Pre-create mount targets owned by vscode so Docker doesn't create them as root.
RUN mkdir -p /home/vscode/.cache/uv /home/vscode/.jupyter \
    && chown -R vscode:vscode /home/vscode/.cache /home/vscode/.jupyter
