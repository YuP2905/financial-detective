# Financial Detective

[Paper (LaTeX source)](paper/main.tex)

Financial Detective is an individual project for a recommender systems course.
It explores whether a handful of financial ratios can identify a listed company
in South Korea.

You can see three of the ten ratios in an anonymous annual report. You get to
pick two more, one at a time. **Which two would help you identify the company
behind the report?**

The program compares the visible ratios with each company's past reports.
It tests random selection, a fixed order, a greedy policy and fitted Q-iteration
(FQI). You can also vary how many past reports to use and how far back to look.

## Dataset

The course dataset contains 5,493 financial statement CSV files for 500 South
Korean companies, 250 each from KOSPI and KOSDAQ. The data comes from [DART](https://dart.fss.or.kr/),
South Korea's electronic disclosure system.

The course dataset is not included in this repository. To request access, please
contact the project author. Sharing the dataset requires prior approval from
the course professor.

## Getting started

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Place the dataset under
`data/financial_csv_500_companies/` with `financial_csv_columns.csv` and the
`companies/` directory side by side. From the project root, run:

```sh
uv sync --locked --extra cpu
uv run --no-sync python main.py
```

By default, the program uses each company's most recent valid annual report
before the query year. Use `--history` to set the number of reports and `--pool`
to choose how to weight them.

```sh
# Give the three most recent reports equal weight
uv run --no-sync python main.py --history 3 --pool mean

# Use all past reports, giving more weight to recent ones
uv run --no-sync python main.py --history 0 --pool recency

# Show all options
uv run --no-sync python main.py --help
```

## Results

Each configuration has its own directory under `results/paper/`. The default
run writes to `results/paper/mean-1/`.

| File | Contents |
| --- | --- |
| `val_metrics.csv` | Recall@1, Recall@5 and mean reciprocal rank (MRR) for each policy |
| `val_companies.csv` | Results for each company |
| `val_trajectories.csv` | Ratios chosen and rank changes at each step for the fixed order and learned policies |

## Testing

The unit tests run without the course dataset.

```sh
uv run --no-sync python -m unittest discover -s tests
```

## License

The [MIT License](LICENSE) covers the code, tests and software documentation.
It does not cover the dataset, the original filings, the paper or its figures and tables.
