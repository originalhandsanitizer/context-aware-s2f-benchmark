#!/bin/bash
# Point every script at this copy of the repository.
# The scripts, SLURM headers and task lists contain the placeholder __BENCH_ROOT__.
# Run this once after cloning:   bash configure.sh            (uses the folder of this file)
#                           or:  bash configure.sh /some/path
# Data, weights and Python environments are expected under the same root (see README.md).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$HERE}
grep -rlI "__BENCH_ROOT__" --exclude-dir=.git --exclude=configure.sh --exclude=README.md "$HERE" | while read -r f; do
  sed -i "s#__BENCH_ROOT__#${ROOT}#g" "$f"
done
echo "root set to $ROOT"
