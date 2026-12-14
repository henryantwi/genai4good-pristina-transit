# User guide

This guide shows how to set up the system, answer the challenge questions, build a `Submission.md`, and re-run or check selected questions. For the design and the module list, see the [README](README.md).

## 1. What you need

| Item | Notes |
|---|---|
| Python 3.11 or newer | `pip install -r requirements.txt` |
| [Ollama](https://ollama.com) | serves the single generative model on `http://127.0.0.1:11434` |
| The model | `ollama pull qwen3.5:2b-q4_K_M` (4-bit, 2B parameters) |
| Challenge data | from the Zindi competition page; not included in this repository |
| A GPU (optional) | a full Test run (600 questions) took about 3 hours on a Kaggle T4; on a laptop CPU a question takes 1–5 minutes |

## 2. Set up the data

Put the challenge files in the repository root:

```
Train.csv
Test.csv
SourceManifest.csv
SampleSubmission.md
sources/            <- unzipped SourceMaterials, with the paths listed in SourceManifest.csv
```

Keep the GTFS feeds as `.zip` files under the names in `SourceManifest.csv`; the transit tools read them as zip archives.

These files, and everything the runs write (`outputs/`, `cache/`, `Submission*.md`), are listed in `.gitignore` and stay out of git.

## 3. Answer the questions

Start Ollama first (`ollama serve`, or the desktop app), then run from the repository root.

**Test set (the submission questions):**

```
QA_MODE=plan python qa/pipeline.py test
```

On Windows PowerShell set the variable first: `$env:QA_MODE = "plan"; python qa/pipeline.py test`.

- Answers are appended to `outputs/test_preds.jsonl`, one JSON record per question: `ID`, `answer`, `evidence`, `calls`, `gen_tokens`, plus a `route` and `trace` showing which tools ran.
- The run is **resumable**: questions already in the file are skipped. Stop it at any time and start it again to continue.
- Each question prints one progress line: time, model calls, generated tokens and the start of the answer.

**Train set (to measure quality against the reference answers):**

```
QA_MODE=plan python qa/pipeline.py train
python qa/compare.py outputs/train_preds.jsonl
```

`compare.py` prints each prediction next to its reference answer.

`QA_MODE=plan` is the tools-first route described in the README and the one we submitted with. Without it, the pipeline falls back to plain retrieval plus one model call.

## 4. Build the submission

```
python qa/pipeline.py submit
```

This reads `outputs/test_preds.jsonl` and writes `Submission.md` in the format of `SampleSubmission.md`: one `## <ID>` section per Test question, the answer, then `### Evidence` lines of the form `SOURCE_ID | locator | claim`.

On the way it applies the submit-time checks: answer polishing, arithmetic and unit checks, evidence filling and widening, and the 17 rules in `qa/submit_fixes2.py`. Every rule is deterministic and generic. Evidence claims are always verbatim text from the sources or from the tools' own output.

The command stops with an error if the IDs are not exactly the Test IDs in order. A question with no answer gets the placeholder `Not answered.`. The summary line tells you how many there were.

To build from another predictions file, or to write somewhere else:

```
QA_PREDS=outputs/other_preds.jsonl QA_SUBOUT=outputs/Submission_candidate.md python qa/pipeline.py submit
```

## 5. Re-answer selected questions

Put the question IDs in a JSON list (for example `ids.json`) and run:

```
python qa/rerun.py ids.json
```

The new answers replace the old ones in `outputs/test_preds.jsonl`. A copy of the previous file is kept as `outputs/test_preds_before_rerun.jsonl`. Then run `submit` again.

**Sampled re-runs.** Answers are greedy (temperature 0, fixed seed) by default. To get a different answer for weak questions, sample the writer instead:

```
QA_TEMP=0.4 QA_SEED=202 python qa/rerun.py ids.json
```

Sampled answers are usually worse overall. Compare them question by question with the previous answers and keep only the clear improvements. The same settings can be shipped with the code in `qa/run_config.json`, for example `{"QA_TEMP": 0.4, "QA_SEED": 404}`; environment variables take precedence over the file.

## 6. Run on Kaggle (GPU)

1. Create two private Kaggle datasets:
   - **sources**: the unzipped `SourceMaterials` files.
   - **code**: a zip of this repository plus `SourceManifest.csv`, `Test.csv` and `Train.csv` in its root.
2. Generate a notebook and import it into Kaggle (File > Import Notebook):
   - `python kaggle/make_run_notebook.py` writes `kaggle/zindi_test_run.ipynb` (Train check plus the full Test run).
   - `python kaggle/make_run_notebook.py --rerun` writes `kaggle/zindi_rerun.ipynb` (answers only the Test questions missing from the shipped `outputs/test_preds.jsonl`).
3. Attach both datasets, choose GPU T4 x2 and turn internet on. The setup cell installs Ollama and pulls the model.
4. Run with **Save Version > Save & Run All (Commit)**, so the run continues after you close the browser.
5. Download `test_preds.jsonl` and `Submission.md` from the version's Output tab.

**Partial re-runs on Kaggle:** put the answers you want to keep in `outputs/test_preds.jsonl` inside the code zip and leave out the IDs to re-answer. The pipeline resumes and answers only the missing ones.

**After changing the code:** upload a new version of the code dataset, then use "Check for updates" on the notebook's input before saving a new version.

## 7. Settings

Every setting is an environment variable. The defaults are what we submitted with.

| Variable | Default | Effect |
|---|---|---|
| `QA_MODE` | unset | `plan` = tools-first route (recommended); `code` = experimental code-writing route; unset = plain retrieval |
| `QA_TEMP`, `QA_SEED` | `0`, `42` | sample the answer writer at this temperature and seed (also read from `qa/run_config.json`) |
| `QA_VOTE`, `QA_VOTE_TEMP` | `0`, `0.5` | self-consistency voting over N sampled answers (off by default) |
| `QA_PAPERTOOLS` | `on` | document facts from `qa/doctools.py` |
| `QA_FIELDDEFS` | `off` | field-definition facts from `qa/fielddefs.py` (tested and judged worse) |
| `QA_YESNO` | `on` | explicit "Yes." / "No." opening for yes/no questions |
| `QA_THINK`, `QA_THINK_PLAN` | `off` | model "thinking" mode for writing and planning (slower, did not score better) |
| `QA_POLISH`, `QA_TIGHTEN` | `on` | submit-time answer clean-up and unit/arithmetic checks |
| `QA_EVFIX`, `QA_WIDEN`, `QA_EVADD` | `on` | submit-time evidence filling, widening and added verbatim lines |
| `QA_FIX_RULES` | all | comma list (for example `C1,C3`) to run only some rules in `qa/submit_fixes.py` |
| `QA_PREDS`, `QA_SUBOUT` | `outputs/test_preds.jsonl`, `Submission.md` | input and output paths of `submit` |
| `QA_NUM_CTX`, `QA_PLAN_CTX`, `QA_CONTEXT_CHARS` | `6144`, `8192`, `7000` | model context sizes and excerpt budget |

## 8. Challenge limits

The pipeline enforces the competition rules for every question: one generative model of 3B parameters or fewer, at most 15 model calls, and at most 12,000 generated tokens. Each record's `calls` and `gen_tokens` show what a question used; our final answers used at most 9 calls and 6,599 tokens. Voting is skipped when its extra calls could break a limit, and it keeps room for the yes/no call.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` on port 11434 | Ollama is not running: start `ollama serve` |
| `model not found` | run `ollama pull qwen3.5:2b-q4_K_M` |
| `ModuleNotFoundError: rank_bm25` | install the requirements into the Python you run with |
| A question prints `SKIPPED` | the model call failed; run the same command again and it retries only the missing questions |
| `ID order/count mismatch` from `submit` | `Test.csv` is not the original challenge file |
| Kaggle: `ollama: not found` | the installer needs `zstd`; the generated setup cell installs it and falls back to Python `zstandard` |
| Kaggle: transit questions answered without data | Kaggle unpacks uploaded `.zip` files into folders; the generated setup cell re-zips them under their manifest names |
