# SPDX-License-Identifier: BSD-3-Clause
import os
from pathlib import Path

import polars as pl

HF_CACHE_DIR = Path(os.getenv("HF_HUB_CACHE", "~/.cache/huggingface/hub")).expanduser()


def resolve_hf_ref(model_name: str, ref: str = "main") -> Path:
	"""Returns the absolute path to the given ref for a given cached model"""

	model_dir = HF_CACHE_DIR / model_name
	main_fname = model_dir / "refs" / ref
	main_hash = main_fname.read_text()

	return model_dir / "snapshots" / main_hash


def print_df(df: pl.DataFrame) -> None:
	with pl.Config(
		tbl_hide_dataframe_shape=True,
		tbl_hide_column_data_types=True,
		tbl_rows=-1,
		tbl_cols=-1,
		tbl_width_chars=-1,
		fmt_table_cell_list_len=4,
		fmt_str_lengths=256,
	):
		print(df)
