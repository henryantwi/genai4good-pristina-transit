# GenAI for Good: Cities Edition — evidence-grounded city data assistant

Open-source question-answering system built for the **GenAI for Good Challenge: Cities Edition** (IEEE Humanitarian Technologies × UNDP), Phase 1 technical assessment on Zindi, and the basis of our proposal for the **Pristina transit route review** use case.

It answers city-planning questions over heterogeneous municipal data — transit timetables (GTFS), spreadsheets, CSV/JSON registers, GIS layers, rasters, 3D building models, PDF reports and scanned maps — and returns a short answer with a citation for every claim.

## Design: tools first, model second

A single small open model (**Qwen 3.5, 2B parameters, 4-bit**, served locally with [Ollama](https://ollama.com)) never does arithmetic or data lookups itself:

1. **Plan** — the model reads the question and chooses which deterministic tools to run.
2. **Compute** — tools read the source files and compute exact facts (filters, joins, totals, timetable routing, spatial measures), each tied to the file and row it came from.
3. **Write** — the model writes a 1–4 sentence answer only from those verified facts.
4. **Check** — rule-based post-checks correct percentage bases, comparisons, units and contradicted claims before the answer is returned; at submit time a further set of generic rules (`qa/submit_fixes*.py`, `qa/fixes25/`, `qa/fixes28/`) checks arithmetic chains, units, self-contradictions and that every evidence claim is a complete verbatim source sentence.

Challenge limits respected: one generative model ≤ 3B parameters, ≤ 15 model calls and ≤ 12,000 generated tokens per question (our runs use at most 9 calls).

## Repository layout

| Path | Contents |
|---|---|
| `qa/pipeline.py` | entry point: retrieval, model calls, evidence formatting, `train` / `test` / `submit` commands |
| `qa/planner.py` | tool planning, answer writing and answer checks |
| `qa/readers.py`, `qa/docreader.py`, `qa/imagetext.py` | file readers and chunking (PDF, Office, HTML, images) |
| `qa/dataengine.py` | table query engine used by the planner |
| `qa/gtfs.py`, `qa/gtfsstation.py`, `qa/netex.py` | public-transport tools: earliest-journey routing with transfers, calendars, pathways, minimum transfer times |
| `qa/doctools.py` | key figures, derived values, definitions and page maps for PDF/document questions |
| `qa/submit_fixes.py`, `qa/submit_fixes2.py`, `qa/evidence_fix.py`, `qa/fixes25/`, `qa/fixes28/` | submit-time answer and evidence rules (run by `pipeline.py submit`) |
| `qa/vote.py` | optional sampled re-runs (`QA_TEMP`, `QA_SEED`) used to re-answer the weakest questions |
| `qa/*.py` (others) | domain tools for spreadsheets, registers, geodata, rasters, LiDAR headers, IFC and CityJSON building models |
| `kaggle/` | notebook generator and notebooks used for reproducible GPU runs on Kaggle (T4) |
| `docs/` | architecture diagram of the proposed Pristina assistant on the GENIE.AI framework (PNG/SVG, editable `.drawio`, and the YAML spec it is built from) |

## Running it

1. Install Python 3.11+ and `pip install -r requirements.txt`.
2. Install Ollama and pull the model: `ollama pull qwen3.5:2b-q4_K_M`.
3. Download the challenge data from Zindi and place `Train.csv`, `Test.csv`, `SourceManifest.csv`, `SampleSubmission.md` in the repository root and the unzipped source files in `sources/` (paths as listed in `SourceManifest.csv`). The data is not redistributed here; each source keeps its own licence.
4. Run:
   ```
   QA_MODE=plan python qa/pipeline.py test     # writes outputs/test_preds.jsonl (resumable)
   python qa/pipeline.py submit                # writes Submission.md
   ```
   On Kaggle, generate the notebook with `python kaggle/make_run_notebook.py` and run it with a GPU.

Runs use temperature 0 and a fixed seed by default. Setting `QA_TEMP` / `QA_SEED` (or `qa/run_config.json`) samples the writer instead; we used this only to re-answer our weakest questions and kept a new answer only when two independent blind judges both rated it better. `QA_PREDS` and `QA_SUBOUT` override the input and output paths of `submit`.

## Licence

Apache License 2.0 — see `LICENSE`. Third-party datasets, packages and model weights keep their own licences.

## Architecture

![Architecture](docs/architecture_pristina.svg)

Editable source: [`docs/architecture_pristina.drawio`](docs/architecture_pristina.drawio).
