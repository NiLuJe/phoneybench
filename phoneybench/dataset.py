#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause

import io

from datasets import Dataset, load_dataset
import librosa
import numpy as np
import polars as pl
import torch
from torchcodec.decoders import AudioDecoder
import typer

from phoneybench.config import VOXANGELES_PRISM, VOXANGELES_PRISM_LOCAL, WIKIPA_DS_HF, WIKIPA_LOCAL, logger

app = typer.Typer(pretty_exceptions_show_locals=True)


# VoxAngeles PRiSM
def process_audio_file(data: bytes, sr=16_000) -> np.ndarray:
	# NOTE: This will resample as needed (set sr to None for no resampling).
	audio, sr = librosa.load(io.BytesIO(data), sr=sr)

	return audio


def decode_audio_batch(batch: pl.Series) -> pl.Series:
	return pl.Series((process_audio_file(item) for item in batch), dtype=pl.List(pl.Float32))


def decode_va() -> None:
	logger.info("Loading audio corpus")
	lf = pl.scan_parquet(VOXANGELES_PRISM)

	# Unnest the audio column and drop the blank path
	lf = lf.unnest().drop("path")

	# Batched audio decoding
	lf = lf.with_columns(audio=pl.col("bytes").map_batches(decode_audio_batch, return_dtype=pl.List(pl.Float32))).drop(
		"bytes"
	)

	logger.info(f"Writing decoded corpus to <magenta>{VOXANGELES_PRISM_LOCAL}</magenta>")
	lf.sink_parquet(VOXANGELES_PRISM_LOCAL)


# WikIPA
def process_audio_file_tc(data: bytes, sr=16_000) -> torch.Tensor:
	# NOTE: Let's try with torchcodec, for funsies.
	#       (Note that Librosa handles OGG perfectly fine).
	decoder = AudioDecoder(data, sample_rate=sr)
	samples = decoder.get_all_samples()

	return samples.data


def decode_wikipa() -> None:
	logger.info("Loading audio corpus")
	ds = load_dataset(WIKIPA_DS_HF)
	df = Dataset.to_polars(ds["test"])

	# Switch to a LazyFrame
	lf = df.lazy()

	# Unnest the audio column and drop the blank path
	lf = lf.unnest().drop("path")

	# Batched audio decoding (still w/ Librosa).
	lf = lf.with_columns(audio=pl.col("bytes").map_batches(decode_audio_batch, return_dtype=pl.List(pl.Float32))).drop(
		"bytes"
	)

	logger.info(f"Writing decoded corpus to <magenta>{WIKIPA_LOCAL}</magenta>")
	lf.sink_parquet(WIKIPA_LOCAL)


@app.command()
def va() -> None:
	"""Decode the PRiSM VoxAngeles corpus and dump a decoded copy to disk"""

	decode_va()


@app.command()
def wikipa() -> None:
	"""Dump the WikIPA dataset's test split as a local Polars copy to disk"""

	decode_wikipa()


if __name__ == "__main__":
	app()
