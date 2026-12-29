# Leaderboard website

One static page. The table is read from `leaderboard.json`, which is built
from the result files, so there is no server, login or database.

| File | What it is |
|---|---|
| `index.html` | The page (HTML, CSS and JavaScript in one file) |
| `leaderboard.json` | The leaderboard, written by `leaderboard_lib.py` |
| `fig_recall_vs_length.png`, `fig_miss_positions.png` | The two figures, written by `analysis_lib.py` |

## Rebuild

From the project directory, after any change in `saved_results/`:

```bash
python leaderboard_lib.py --results saved_results/*.jsonl --out website/leaderboard.json
python analysis_lib.py saved_results/e1_bare.jsonl saved_results/e1_docparams.jsonl saved_results/e1_docparams_5k.jsonl --plot recall_vs_length --png website/fig_recall_vs_length.png --title "Claude Haiku 5.5: recall against document length"
python analysis_lib.py saved_results/e1_bare.jsonl saved_results/e1_docparams.jsonl --plot miss_positions --L 40000 --png website/fig_miss_positions.png --title "Where the misses are (40,000 lines)"
```

## View it

The page loads `leaderboard.json` with `fetch`, which browsers block for files
opened from disk, so serve the folder:

```bash
python3 -m http.server -d website 8000
```

Then open http://localhost:8000.

## How the table is built

- Two tracks, 5,000 and 40,000 lines, each the same 20 documents as the
  claude-haiku-5-5 rows of E1. Other documents don't count.
- A model is shown in a track only when it has answered all 20 documents.
- Ranked by F1: 2 * hits / (2 * hits + misses + false positives) per document,
  then the mean over the 20 documents.
- Names, providers and list prices come from `leaderboard_models.json`. Add an
  entry there for a new model. The date is the last commit date of the model's
  result files, unless the entry sets `date`.
