#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause

from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from enum import StrEnum, auto
from functools import singledispatchmethod
from itertools import batched
from pathlib import Path
import statistics
from typing import Annotated, Literal

import meteorjson as orjson
import panphon.distance
import polars as pl
import torch
from tqdm.rich import tqdm
import typer
from whipa.code.scripts.metrics import STIPA_METRICS
from zipa.zipa_ctc_inference import ZIPA_CTC
from zipa.zipa_ctc_inference import large_params as ZIPA_PARAMS_LARGE
from zipa.zipa_ctc_inference import small_params as ZIPA_PARAMS_SMALL

from phoneybench.config import (
	OUIQUIAPI_BRE,
	OUIQUIAPI_FRA,
	REPORTS_DIR,
	VOXANGELES_LOCAL,
	VOXANGELES_PRISM_LOCAL,
	WIKIPA_LOCAL,
	ZIPA_CR_LARGE_DIR,
	ZIPA_CR_NS_LARGE_DIR,
	ZIPA_CR_NS_SMALL_DIR,
	ZIPA_CR_SMALL_DIR,
	ZIPA_DIR,
	logger,
)

# NOTE: Sensible batch size for 24GB GPUs
BATCH_SIZE: int = 64

app = typer.Typer(pretty_exceptions_show_locals=True)


def load_voxangeles() -> pl.DataFrame:
	logger.info("Loading VoxAngeles Corpus")

	df = pl.read_parquet(VOXANGELES_LOCAL)

	# Let's normalize the schema to avoid code duplication down the line...
	logger.info("Normalizing schema")

	# Unnest the audio struct, and downcast the samples to f32,
	# as that dataset is mysteriously encoded in double precision...
	# Also, drop unneeded columns & rename columns as expected
	df = (
		df.unnest("audio")
		.cast({"array": pl.List(pl.Float32)})
		.drop("sampling_rate")
		.rename({"filename": "id", "phones": "reference", "array": "audio"})
	)

	# Add a lang column based on the ids to make our life easier
	df = df.with_columns(lang=pl.col("id").str.slice(0, 3))

	# Only return the necessary columns
	return df.select(["id", "lang", "reference", "audio"])


def load_voxangeles_pr() -> pl.DataFrame:
	logger.info("Loading VoxAngeles Corpus (PRiSM)")

	df = pl.read_parquet(VOXANGELES_PRISM_LOCAL)

	# Let's normalize the schema to avoid code duplication down the line...
	logger.info("Normalizing schema")

	# Add a lang column based on the ids to make our life easier
	df = df.with_columns(lang=pl.col("id").str.slice(0, 3))

	# Rename columns as expected
	df = df.rename({"transcript": "reference"})

	# Only return the necessary columns
	return df.select(["id", "lang", "reference", "audio"])


def load_wikipa() -> pl.DataFrame:
	logger.info("Loading WikIPA corpus")

	df = pl.read_parquet(WIKIPA_LOCAL)

	# Let's normalize the schema to avoid code duplication down the line...
	logger.info("Normalizing schema")

	# NOTE: A lot of entries in the dataset provide multiple variants,
	#       The WikIPA paper just takes the first entry as ground truth...
	#       c.f., https://github.com/pierluigic/wikipa/blob/7a464cb6002bbe3284fdcab6de8607dbb98672c3/evaluate.py#L66-L68
	#       I... take issue with that approach, especially given that,
	#       unfortunately sitting at the head of the table is a french example: "petit",
	#       and the first entry in the list is a *very* regional variant,
	#       while the standard pronunciation follows later, drowned between contractions:
	#       [piti], [pti], [pəti], [ti]...
	#                       ^^^^
	#       The actual recorded utterance is perfectly standard, so this is in fact the only valid gold...
	#       Sooo, instead, we'll keep the list as is, and compare our prediction against *every* variant,
	#       keeping the best match (the gold closest to our prediction, i.e., the best pfer score).
	# NOTE: One reason there are so many variants, is that WikiPron *always* queries en.wiktionary.org,
	#       instead of localized variants...
	#       e.g., compare https://en.wiktionary.org/wiki/jamais to https://fr.wiktionary.org/wiki/jamais
	#       The French wiktionary has far fewer variations (in this case, none),
	#       only surfacing the "standard" pronunciation.
	# We also only look at broad transcriptions (as that's what ZIPA is trained on),
	# TL;DR: We keep this as a list, and we'll have to deal with that in our eval code...
	# df = df.with_columns(reference=pl.col("IPA_transcription_broad").list.first())

	# Rename columns as expected
	df = df.rename({"lexical_item": "id", "language": "lang", "IPA_transcription_broad": "reference"})

	# Strip spaces in the transcriptions
	# NOTE: This is also handled by whipa's STIPA_METRICS.normalize method (among other things),
	#       but it's helpful for the other approaches if we do it now ourselves.
	df = df.with_columns(reference=pl.col("reference").list.agg(pl.element().str.replace_all(r"\s+", "")))

	# Only keep languages w/ at least 50 samples (matching the WikIPA paper)
	# c.f., https://github.com/pierluigic/wikipa/blob/7a464cb6002bbe3284fdcab6de8607dbb98672c3/evaluate.py#L85-L86
	df = df.filter(pl.len().over("lang") >= 50)

	# Only return the necessary columns, and drop rows with no broad transcriptions
	# (as some languages only provide narrow transcriptions in this dataset).
	return df.select(["id", "lang", "reference", "audio"]).drop_nulls(subset="reference")


def load_ouiquiapi() -> pl.DataFrame:
	logger.info("Loading OuiquiAPI corpus")

	fra = pl.scan_parquet(OUIQUIAPI_FRA).with_columns(lang=pl.lit("fra"))
	bre = pl.scan_parquet(OUIQUIAPI_BRE).with_columns(lang=pl.lit("bre"))

	lf = pl.concat([fra, bre])

	# Prefer the actual audio's transcription if it exists,
	# otherwise the usual transcription,
	# otherwise the broad transcription.
	lf = lf.with_columns(
		reference=pl.when(pl.col.ipa.is_not_null())
		.then(pl.list("ipa"))
		.when(pl.col.usual_ipa.list.len() > 0)
		.then(pl.col.usual_ipa)
		.otherwise(pl.col.broad_ipa)
	)

	# Rename columns as expected
	# NOTE: This isn't going to be unique, we can have multiple audio for a given title, so id is very much a misnomer here.
	lf = lf.rename({"title": "id"})

	# Only return the necessary columns
	lf = lf.select(["id", "lang", "reference", "audio"])

	# And only return a sample
	return lf.collect().sample(n=10000, shuffle=True, seed=42)


class EvalTarget(StrEnum):
	"""Track what we measured when encountering a *list* of references"""

	HEAD = "head"
	BEST = "best"
	WORST = "worst"
	ALL = "all"  # i.e., keep the scores against *each* reference individually
	SINGLE = "single"  # i.e., input was not a list ;).
	UNKNOWN = auto()


@dataclass
class ASREval:
	reference: str
	prediction: str
	raw_pfer: float
	per: float
	normalized_per: float
	pfer: float
	normalized_pfer: float
	target: EvalTarget

	def copy(self) -> ASREval:
		"""Return a shallow copy of self"""
		return ASREval(**{field.name: getattr(self, field.name) for field in fields(self)})


@dataclass
class EvalInfo:
	id: str
	index: int


class InferenceContext:
	def __init__(self, model_path: Path, bpe_model_path: Path, model_name: str) -> None:
		self.model_path = model_path
		self.bpe_model_path = bpe_model_path
		self.model_name = model_name

		# Automagic device selection
		self.device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
		logger.info(f"Using device <red>{self.device}</red>")

		self.panphon_dst = panphon.distance.Distance()
		# NOTE: Unlike the WikIPA paper, we'll remove tones here, as ZIPA won't really ever generate them,
		#       while the data is full of them (especially for Sinitic languages).
		self.whipa_metrics = STIPA_METRICS(rm_tones=True)

	def load_model(self) -> None:
		# c.f., zipa.zipa_ctc_inference.initialize_model
		if "small" in self.model_path.name:
			params = ZIPA_PARAMS_SMALL
		elif "large" in self.model_path.name:
			params = ZIPA_PARAMS_LARGE
		else:
			raise ValueError("model_name must contain 'small' or 'large'")

		logger.info(f"Loading ZIPA <blue>{self.model_name}</blue> from <magenta>{self.model_path}</magenta>")

		params.model_path = self.model_path
		params.bpe_model = str(self.bpe_model_path)
		params.device = self.device

		self.model = ZIPA_CTC(params)

	def inference(self, audio_samples: list[torch.Tensor]) -> list[str]:
		logger.info("Running inference...")

		# NOTE: The sample rate is hardcoded at 16kHz throughout the ZIPA code,
		#       so the onus is on us to make sure our input matches that.
		outputs = self.model.inference(audio_samples)

		logger.debug(f"Predicted transcripts: <cyan>{outputs}</cyan>")

		# Flatten the outputed list of lists into a single list of strings
		return [tr for batch in outputs for tr in batch]

	# Deal with the fact that datasets may provide multiple references for a single utterance
	# (c.f., NOTE about WikIPA in load_wikipa above...)
	@singledispatchmethod
	def compute_pfer(self, reference, prediction: str):
		raise TypeError(f"Unsupported reference data type: {type(reference)}")

	@compute_pfer.register
	def _(self, reference: str, prediction: str) -> list[ASREval]:
		# NOTE: This matches the ZIPA methodology
		# NOTE: *NOT* a percentage value!
		raw_pfer = self.panphon_dst.feature_edit_distance(
			reference.replace("g", "ɡ"), prediction.strip("͡").replace("g", "ɡ")
		)

		# And this matches the WikIPA methodology
		# NOTE: These are *all* percentage values!
		res = self.whipa_metrics.compute_all(pred=prediction, gold=reference)

		return [
			ASREval(
				reference=res.get("gold"),
				prediction=res.get("pred"),
				raw_pfer=raw_pfer,
				per=res.get("per"),
				normalized_per=res.get("per_norm"),
				pfer=res.get("pfer"),
				normalized_pfer=res.get("pfer_norm"),
				target=EvalTarget.SINGLE,
			)
		]

	# NOTE: zip'ing a pl.Series(list[str]) yields a pl.Series(str), *not* a list[str]!
	@compute_pfer.register
	def _(self, references: pl.Series, prediction: str) -> list[ASREval]:
		# If this is a series of one, simply unpack that single element
		if len(references) == 1:
			return self.compute_pfer(references[0], prediction)

		# Compute pfer for each potential reference against the same prediciton
		evals = [self.compute_pfer(ref, prediction)[0] for ref in references]
		for e in evals:
			e.target = EvalTarget.ALL

		# NOTE: When we encounter a list, deal with it a few different ways,
		#       to compare how selecting a reference affects results...
		#       In addition to keeping *every* reference individually:

		# Pick the best (i.e., lowest normalized pfer) ASREval tuple
		best_eval = min(evals, key=lambda e: e.normalized_pfer).copy()
		best_eval.target = EvalTarget.BEST
		evals.append(best_eval)

		# Pick the worst
		worst_eval = max(evals, key=lambda e: e.normalized_pfer).copy()
		worst_eval.target = EvalTarget.WORST
		evals.append(worst_eval)

		# Pick the first reference (àla WikIPA)
		head_eval = evals[0].copy()
		head_eval.target = EvalTarget.HEAD
		evals.append(head_eval)

		return evals

	def eval_asr(
		self, audio_samples: list[torch.Tensor], references: Iterable[str | list[str]], ids: Iterable[str]
	) -> tuple[list[ASREval], list[EvalInfo]]:
		# Process a single batch
		transcriptions = self.inference(audio_samples)

		# Print the comparison out for eyeballin' sake
		logger.info("<green>reference</green> vs. <cyan>prediction</cyan>")
		results = []
		infos = []
		for index, (ref, pred, id) in enumerate(zip(references, transcriptions, ids)):
			evals = self.compute_pfer(ref, pred)
			results.extend(evals)
			# NOTE: Keep track of the batch id in a separate dataclass,
			#       as looking this up after the fact gets muddied by the fact that we *may* now return multiple evals for a given input
			#       (whenever said input is a list of *multiple* references).
			#       This means that for a given EvalInfo, we may get *multiple* ASREval results (i.e., duplicate ids will appear in the results for these).
			# NOTE: Right now, index is the index inside *this* batch. Our caller will correct this to account for the batch offset.
			infos.extend(
				[EvalInfo(id=id, index=index)] * len(evals)
			)  # We need as many copies of this as the amount of results compute_pfer returned.

			for i, e in enumerate(evals, start=1):
				if e.target is EvalTarget.SINGLE:
					logger.info(
						f"{{<red>{e.target}</red>}} [<green>{e.reference}</green>] vs. [<cyan>{e.prediction}</cyan>] (PFER: <red>{e.pfer:.2f}</red>%)"
					)
				else:
					logger.info(
						f"{{<red>{e.target}</red> <blue>{i}</blue>/<blue>{len(evals)}</blue>}} [<green>{e.reference}</green>] vs. [<cyan>{e.prediction}</cyan>] (PFER: <red>{e.pfer:.2f}</red>%)"
					)

		# Make sure we properly injected one EvalInfo per ASREval we got...
		assert len(results) == len(infos), "Count mismatch between ASREval & EvalInfo!"
		return results, infos

	def eval_corpus(self, df: pl.DataFrame, display_name: str, report_name: str) -> None:
		"""Eval on a given corpus that follows our schema: (id, lang, reference, audio)"""

		# Dump results to disk, as JSONL to make diff'ing meaningful
		fname = REPORTS_DIR / f"{report_name}_{self.model_name}_eval.jsonl"
		# Do it the old fashioned way just to avoid the nesting level of a context manager
		fd = fname.open("wb")

		# Get the list of languages (sorted, for stable diffs)
		langs = sorted(df.get_column("lang").unique())

		for lang in tqdm(langs, desc="Inference"):
			logger.info(f"Eval on <blue>{display_name}</blue> w/ lang <yellow>{lang}</yellow>")

			# Extract the ref & the audio arrays for our language
			data = df.filter(pl.col("lang") == lang).select(["id", "reference", "audio"]).to_dict(as_series=True)

			# Bundle audio in a list of tensors as that's what the inference method expects
			audio_samples = [array.to_torch() for array in data["audio"]]
			references = data["reference"]
			ids = data["id"]

			# Transcribe & eval that in batches
			# NOTE: We batch a zip instead of zipping batches for clarity,
			#       as the performance difference between the two approaches is likely insignificant here,
			#       despite the extra unzip that occurs inside the loop.
			for batch_num, batch in enumerate(batched(zip(audio_samples, references, ids), BATCH_SIZE)):
				# Unzip back into separate tuples
				batch_samples, batch_references, batch_ids = zip(*batch)
				# The backend insists on lists ;'(
				batch_samples = list(batch_samples)

				evals, infos = self.eval_asr(batch_samples, batch_references, batch_ids)

				# Interleave the results to make human examination easier than just // lists
				# (Also makes it easier to consume as a dataframe).
				batch_offset = batch_num * BATCH_SIZE
				for eval, info in zip(evals, infos):
					# Fixup index given the current batch, as we want this index to match the row index in the source data!
					info.index += batch_offset
					fd.write(orjson.dumps({**asdict(info), "lang": lang, **asdict(eval)}))
					fd.write(b"\n")

			mean_pfer = statistics.mean([e.pfer for e in evals])
			logger.info(f"Mean PFER: <green>{mean_pfer:.2f}</green>%")

		fd.close()
		logger.info(f"Eval results written to <magenta>{fname}</magenta>")

	def eval_va(self) -> None:
		display_name = "VoxAngeles"
		report_name = "voxangeles"
		df = load_voxangeles()

		self.eval_corpus(df, display_name, report_name)

	def eval_va_pr(self) -> None:
		display_name = "VoxAngeles (PRiSM)"
		report_name = "voxangeles-pr"
		df = load_voxangeles_pr()

		self.eval_corpus(df, display_name, report_name)

	def eval_wikipa(self) -> None:
		display_name = "WikIPA"
		report_name = "wikipa"
		df = load_wikipa()

		self.eval_corpus(df, display_name, report_name)

	def eval_ouiquiapi(self) -> None:
		display_name = "OuiquiAPI"
		report_name = "ouiquiapi"
		df = load_ouiquiapi()

		self.eval_corpus(df, display_name, report_name)

	def pipeline(self) -> None:
		self.load_model()

		self.eval_va()
		self.eval_va_pr()
		self.eval_wikipa()
		self.eval_ouiquiapi()


@app.command()
def main(
	model: Annotated[Literal["small", "large", "ns-small", "ns-large"], typer.Argument(help="ZIPA variant to use")],
	batch_size: Annotated[int, typer.Option(help="Batch size")] = 64,
) -> None:
	"""Main CLI entry-point"""

	match model:
		case "small":
			hf_cached_dir = ZIPA_CR_SMALL_DIR
			model_path = hf_cached_dir / "zipa_small_crctc_500000_avg10.pth"
		case "large":
			hf_cached_dir = ZIPA_CR_LARGE_DIR
			model_path = hf_cached_dir / "zipa_large_crctc_500000_avg10.pth"
		case "ns-small":
			hf_cached_dir = ZIPA_CR_NS_SMALL_DIR
			model_path = hf_cached_dir / "zipa_small_crctc_extended_0.5_scale_700000_avg10.pth"
		case "ns-large":
			hf_cached_dir = ZIPA_CR_NS_LARGE_DIR
			model_path = hf_cached_dir / "zipa_large_crctc_0.5_scale_800000_avg10.pth"

	bpe_path = ZIPA_DIR / "ipa_simplified/unigram_127.model"

	ctx = InferenceContext(model_path, bpe_path, model)
	ctx.pipeline()


if __name__ == "__main__":
	app()
