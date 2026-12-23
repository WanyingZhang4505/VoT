# VoT · DeepSeek historical correction

## December 22, 2026 · Test 5

Does one retrieved historical note improve a forecast? We compared DeepSeek Flash with and without one note, holding the forecast inputs and each baseline prediction fixed during revision.

| DeepSeek on the same 84 development cases | Better | Tied | Worse | Better or tied |
|---|---:|---:|---:|---:|
| First transfer from the proxy | 53 (63.10%) | 7 | 24 | 60 (71.43%) |
| Reviewed round 03 | **73 (86.90%)** | 3 | 8 | **76 (90.48%)** |

The notes were revised using repeated feedback from these 84 cases. The percentages describe development results. A new time window is needed to measure generalization.

**[Test 5 methods, results and reproduction guide](HIC/test5/README.md)** · [Training bank](HIC/test5/memory.py) · [Round evidence](HIC/test5/data/development.json) · [Graph experiment](HIC/test5/train.py)

From the repository root, run the offline verification with Python 3.10+ and NumPy. It needs no API key or database.

```sh
python HIC/test5/check.py
```

The portable training bank contains 1,440 historical memories. Of these, 754 have availability dates and 750 have sufficient information for the graph experiment. In a separate 385-case training-period replay, refreshing temporal neighbors brought GraphSAGE close to the current-window baseline. A consistent advantage remains unproven.

## Earlier workflows

See the [earlier DeepSeek HIC guide](DEEPSEEK_HIC_README.md) for the 718-point Qdrant snapshot, Test 3 and the one-case API runner. The original VoT example below uses a separate 384-dimensional embedding model. Test 5 uses 1,024-dimensional BGE-M3 vectors.

## Original VoT project

## Quickstart

### Installation

Given a python environment (**note**: this project is fully tested under python 3.10), install the dependencies with the following command:

```
conda create -n vot python==3.10
pip install -r config/requirements.txt
```
And you need to download the required language model in the `language_model` directory and set the corresponding `--llm_dim` parameter in `run_vot.py`

### Original one-case demo with local BGE retrieval

Set `DEEPSEEK_API_KEY=...` in the local `config/api.env` file (ignored by Git).
DeepSeek Flash generates case summaries, forecasts, and correction notes.
Historical-case retrieval is local: `BAAI/bge-small-en-v1.5` encodes each case
summary into a normalized 384-dimensional vector, and HIC selects the closest
stored summary by cosine similarity. Retrieval does not call DeepSeek or require
an embedding API key.

Create `config/api.env` in the repository root and add your own key:

```text
DEEPSEEK_API_KEY=your_key_here
```

Do not commit or share this file. Each user must provide their own DeepSeek API
key; the repository does not contain a usable key.

The query summary receives BGE's recommended retrieval instruction; stored case
summaries do not. Summary serialization puts temporal and external-event signals
before static dataset metadata. Inputs are capped at 512 tokens; longer inputs
are truncated with a warning. Embeddings are stored with each knowledge-base
entry and tagged with the model ID so vectors from another model are not mixed.
Legacy entries without BGE vectors are embedded when retrieval needs them.

On Windows, recreate the tested local HIC environment from the repository root
with Python 3.12 and a CPU-only PyTorch installation:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install transformers==4.52.4 PyYAML python-dotenv
```

The first HIC run downloads `BAAI/bge-small-en-v1.5` (about 133 MB) into the
user's Hugging Face cache, outside this repository; internet access is required
for this download and for DeepSeek API requests. To smoke-test only the local
embedding and retrieval path without making DeepSeek requests, run:

```powershell
.\.venv\Scripts\python.exe scripts/test_local_bge.py
```

Run the available one-train/one-test example with the same virtual-environment
interpreter:

```powershell
.\.venv\Scripts\python.exe LLM\hic.py
```

With the template cached, the current one-train/one-test run makes five main
DeepSeek Flash chat requests (training summary, initial forecast, correction,
test summary, and final forecast); automatic retries can increase the count and
API usage charges. Local BGE handles retrieval separately. Output is written to
`LLM/vot_hic_output.json`, and the knowledge base (including vectors) to
`LLM/knowledge_base/kb_socialgoods_deepseek.json`. This legacy example has
only one training case and one test case; this verifies the workflow, not
retrieval quality or forecast accuracy. A single candidate is selected by
definition, so meaningful retrieval evaluation requires more historical cases.
The demo treats `train_samples` in `LLM/hic.py` as the complete authoritative
training corpus and rebuilds the knowledge base from it on each run. Add the full
historical corpus there before running; previously generated KB entries are not
incrementally retained, which also prevents duplicate entries on repeated runs.

### Train and evaluate model

We provide the experiment scripts for all benchmarks under the folder `./scripts/vot.sh`. You can reproduce an experiment result as the following:

```shell
bash scripts/vot.sh
```
