#!/bin/bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
anydataset_root="$(cd -- "${script_dir}/.." && pwd)"
repos_root="$(cd -- "${anydataset_root}/../.." && pwd)"

source "${repos_root}/workspace/jobs/env.sh"
cd "$anydataset_root"
exec "${WORKSPACE_PYTHON:?workspace/jobs/env.sh did not export WORKSPACE_PYTHON}" \
  "${script_dir}/read_unist_task.py"
