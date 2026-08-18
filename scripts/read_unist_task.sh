#!/bin/bash
set -euo pipefail

source /repos/workspace/jobs/env.sh
cd /repos/third_party/anydataset
PYTHON_BIN="${WORKSPACE_PYTHON:-/share5_video/users/yin.zhu/envs/py312-cu129-torch/conda/bin/python}"
exec "$PYTHON_BIN" /repos/third_party/anydataset/scripts/read_unist_task.py
