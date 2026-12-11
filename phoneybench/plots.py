#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause

import polars as pl
import typer

from phoneybench.config import REPORTS_DIR, logger
from phoneybench.utils import print_df

app = typer.Typer(pretty_exceptions_show_locals=True)


def recap_pfers() -> None:
	"""Recap the mean PFERs for each result"""

	logger.info("Recapping mean PFER for every experiment")

	results = []
	for report in sorted(REPORTS_DIR.rglob("*.jsonl")):
		corpus, model, *_ = report.stem.split("_")

		df = pl.read_ndjson(report)

		for target, data in df.group_by("target"):
			mean_pfer = data.select("raw_pfer").mean().item()
			mean_pferp = data.select("normalized_pfer").mean().item()

			# NOTE: The ZIPA paper rounds to 2 decimals, do the same
			results.append(
				{
					"corpus": corpus,
					"model": model,
					"eval_target": target[0],
					"pfer": round(mean_pfer, 2),
					"pfer%": f"{mean_pferp:>5.2f}%",
				}
			)

	df = pl.DataFrame(results)
	print_df(df)

	# Do the same, but lang by lang, for ouiqouiapi
	results = []
	for report in sorted(REPORTS_DIR.rglob("*.jsonl")):
		corpus, model, *_ = report.stem.split("_")

		if corpus not in ("ouiquiapi", "wikipa"):
			continue

		df = pl.read_ndjson(report)

		df = (
			# NOTE: Keep using the best eval in case of multiple references for this specific recap
			df.filter(pl.col("target").is_in(["single", "best"]))
			.group_by("lang")
			.agg(pl.col("normalized_pfer").mean())
			.with_columns(model=pl.lit(model), corpus=pl.lit(corpus))
			.with_columns(pl.format("{:>5.2f}%", "normalized_pfer").alias("pfer%"))
			.drop("normalized_pfer")
			.filter(pl.col("lang").is_in(["fra", "bre"]))
		)

		# NOTE: The ZIPA paper rounds to 2 decimals, do the same
		results.append(df)

	df = pl.concat(results)
	print_df(df)


@app.command()
def stats() -> None:
	"""Bunch'o stats"""

	recap_pfers()


if __name__ == "__main__":
	app()
