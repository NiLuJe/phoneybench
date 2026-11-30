# SPDX-License-Identifier: BSD-3-Clause
from functools import partial
import os
from pathlib import Path
import warnings

from dotenv import load_dotenv
from loguru import logger
from tqdm import TqdmExperimentalWarning

# Load environment variables from .env file if it exists
load_dotenv()

from .utils import resolve_hf_ref

# Ignore tqdm.rich warnings
warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)

# Always enable color in loguru
logger = logger.opt(colors=True)
logger.opt = partial(logger.opt, colors=True)

# Paths
PROJ_ROOT = Path(__file__).resolve().parents[1]
logger.info(f"PROJ_ROOT path is: <magenta>{PROJ_ROOT}</magenta>")

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

THIRD_PARTY_DIR = PROJ_ROOT / "third-party"
REPORTS_DIR = PROJ_ROOT / "reports"

# Subprojects
ZIPA_DIR = THIRD_PARTY_DIR / "zipa" / "zipa"
ICEFALL_DIR = THIRD_PARTY_DIR / "icefall"

# Datasets
## VoxAngeles
# Upstream
VOXANGELES_DIR = THIRD_PARTY_DIR / "voxangeles" / "data" / "audited_aligned"
# Imports by the ZIPA team
VOXANGELES_REMOTE = "hf://datasets/anyspeech/ucla_test/data/train-*.parquet"
# NOTE: There's also https://huggingface.co/datasets/anyspeech/ucla_phonetic_corpus,
#       which is in f32 and not f64, but with one split per lang...
VOXANGELES_LOCAL = EXTERNAL_DATA_DIR / "voxangeles.parquet"
# NOTE: Both of these have... weird transcriptions with some glyph substitutions,
#       as well as tone markers that I don't actually see in the raw upstream repo...
# From PRISM
# changelinglab/voxangeles-pr
# NOTE: It's not decoded audio, though, but raw WAV bytes -_-"
#       On the upside, the annotations do appear to match upstream!
VOXANGELES_PRISM = "hf://datasets/changelinglab/voxangeles-pr/data/test-00000-of-00001.parquet"
# We decode a local copy
VOXANGELES_PRISM_LOCAL = EXTERNAL_DATA_DIR / "voxangeles-pr.parquet"

## DoReCo

## WikIPA
WIKIPA_DS_HF = "pierluigic/WikIPA"
WIKIPA_LOCAL = EXTERNAL_DATA_DIR / "wikipa.parquet"

## OuiquiAPI
# Assuming a WikiPhoneScrape setup alongside us,
# ln -s ../../../wikiphonescrape/data/processed/fra.parquet data/external/ouiqouiapi_fra.parquet
# ln -s ../../../wikiphonescrape/data/processed/bre.parquet data/external/ouiqouiapi_bre.parquet
OUIQUIAPI_FRA = EXTERNAL_DATA_DIR / "ouiqouiapi_fra.parquet"
OUIQUIAPI_BRE = EXTERNAL_DATA_DIR / "ouiqouiapi_bre.parquet"

# Models
ZIPA_CR_SMALL_DIR = resolve_hf_ref("models--anyspeech--zipa-small-crctc-500k")
ZIPA_CR_LARGE_DIR = resolve_hf_ref("models--anyspeech--zipa-large-crctc-500k")
ZIPA_CR_NS_SMALL_DIR = resolve_hf_ref("models--anyspeech--zipa-small-crctc-ns-700k")
ZIPA_CR_NS_LARGE_DIR = resolve_hf_ref("models--anyspeech--zipa-large-crctc-ns-800k")


SEED = 42

# If tqdm is installed, configure loguru with tqdm.write
# https://github.com/Delgan/loguru/issues/135
try:
	from tqdm.rich import tqdm

	logger.remove(0)
	# NOTE: Disable debug logging unless requested
	logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True, level=os.environ.get("LOGURU_LEVEL", "INFO"))
except ModuleNotFoundError:
	pass
