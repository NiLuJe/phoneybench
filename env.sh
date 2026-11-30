#!/bin/bash

SCRIPT_NAME="${BASH_SOURCE[0]-${(%):-%x}}"
SCRIPT_BASE_DIR="$(readlink -f "${SCRIPT_NAME%/*}")"

# NOTE: We could *probably* convince at least uv to add them as local sources,
#       if only they shipped w/ a pyproject.toml descriptor ;/.
# NOTE: We also need the subfolders from zipa, because everything is terrible...
# NOTE: Only used by the initial PoC archived in references/inference_test
export PYTHONPATH="${SCRIPT_BASE_DIR}/third-party/zipa:${PYTHONPATH}"

# Points to the HF cache
# NOTE: Only used by the initial PoC archived in references/inference_test
export ZIPA_CR_LARGE_DIR="/data/shared/cache/huggingface/hub/models--anyspeech--zipa-large-crctc-500k/snapshots/11062858ff289381bfae43cca48cef5784bd9cdb"
export ZIPA_CR_NS_LARGE_DIR="/data/shared/cache/huggingface/hub/models--anyspeech--zipa-large-crctc-ns-800k/snapshots/9e07a3ead066ac0f792f8df425e92d23577cb760"
