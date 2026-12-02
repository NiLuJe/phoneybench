# SPDX-License-Identifier: BSD-3-Clause
#################################################################################
# GLOBALS                                                                       #
#################################################################################

# We expect basic necessities to actually work...
SHELL := /bin/bash

PROJECT_NAME = NLP-Bazaar
PYTHON_VERSION = 3.14
PYTHON_INTERPRETER = python$(PYTHON_VERSION)

PROJECT_DIR := $(dir $(realpath $(lastword $(MAKEFILE_LIST))))

S3_BUCKET := tal-m2-internship

ZIPA_MODELS := small large ns-small ns-large

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
HOSTNAME := $(shell uname -n)
SITE_PACKAGE := $(shell $(PYTHON_INTERPRETER) -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')

.PHONY: requirements
requirements:
	# Setup third-party dependencies
	git submodule update --init --recursive

	# Setup Python env
	uv sync --python=$(PYTHON_VERSION) --compile-bytecode

	# Download models
	uv tool install hf

	hf download anyspeech/zipa-small-crctc-500k
	hf download anyspeech/zipa-small-crctc-ns-700k
	hf download anyspeech/zipa-large-crctc-500k
	hf download anyspeech/zipa-large-crctc-ns-800k

.PHONY: update-deps
update-deps:
	uv sync --python=$(PYTHON_VERSION) -U --compile-bytecode


## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete



## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	uv run --python=$(PYTHON_VERSION) ruff format --check
	uv run --python=$(PYTHON_VERSION) ruff check

## Format source code with ruff
.PHONY: format
format:
	uv run --python=$(PYTHON_VERSION) ruff check --fix
	uv run --python=$(PYTHON_VERSION) ruff format



## Download Data from storage system
.PHONY: sync_data_down
sync_data_down:
	aws s3 sync s3://$(S3_BUCKET)/data/ \
		data/


## Upload Data to storage system
.PHONY: sync_data_up
sync_data_up:
	aws s3 sync data/ \
		s3://$(S3_BUCKET)/data


## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	uv venv --python $(PYTHON_VERSION) --system-site-packages
	@echo ">>> New uv virtual environment created. Activate with:"
	@echo ">>> Windows: .\\\\.venv\\\\Scripts\\\\activate"
	@echo ">>> Unix/macOS: source ./.venv/bin/activate"




#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

# Eval all zipa variants
.PHONY: eval
eval:
	for model in $(ZIPA_MODELS) ; do \
		uv run --python=$(PYTHON_VERSION) $(PROJECT_DIR)/phoneybench/modeling/predict.py $${model} ; \
	done

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
