#!/usr/bin/env bash
# Starts JupyterLab detached so it survives postStartCommand exiting.
set -euo pipefail

nohup bash -c "uv run --no-sync jupyter lab \
  --ip=0.0.0.0 \
  --port=8888 \
  --ServerApp.port_retries=0 \
  --no-browser \
  > /tmp/jupyter.log 2>&1 < /dev/null &" > /dev/null 2>&1
