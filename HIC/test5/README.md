# Test 5 · Does a retrieved correction improve a forecast?

On the same 84 development cases, DeepSeek improved on **53 cases at the first transfer** from the proxy model and **73 after three rounds of revisions**. The final candidate tied on three cases and did worse on eight. This is a measure of what iterative editing achieved on those cases. How to select a revision for a new case remains an open question.

## Run the checks

Start at the repository root. The offline checks need Python 3.10 or newer and NumPy. The graph model also uses PyTorch. No credentials, network calls, Qdrant instance, language model, or raw target files are needed to run the checks.

```sh
python -m pip install numpy
python HIC/test5/check.py
```

The check verifies file digests, tests retrieval, recounts wins and ties from paired MAEs, reconstructs the time-filtered graph and recalculates the eleven policy-selection errors. To refit the models on CPU, install a compatible PyTorch build and run the following commands.

```sh
python -m pip install torch
python -m unittest discover -s HIC/test5 -p "test_*.py"
python HIC/test5/train.py --all --refresh
```

The default training command without flags fits four principal comparisons. `--all` runs all eleven registered learning modes. `--refresh` adds the exploratory changes to neighborhood timing for concatenation and GraphSAGE. The reference run used NumPy 2.5.4 and PyTorch 2.6.0+cpu. Training checks each selected policy against the frozen choices. Numerical differences across builds can cause a replay discrepancy. [Reference metrics](data/graph_results.json) include the two extra history-only controls and block intervals from the original analysis.

## How the historical information changed

For each case we compared the mean absolute error (MAE) across its forecast horizon. Every case counted once. **A** used the forecast-time information alone. **B** received the same information plus one historical correction.

1. Retrieve the highest-cosine eligible memory using a local BGE-M3 summary embedding. The source target period must have ended and its outcome must have been available strictly before the query. Keep the source fixed when rewriting its advice.
2. Freeze the full candidate before scoring. Keep improved cases fixed. For ties and losses, revise the note's applicability conditions, exclusions or reasoning using information observable at prediction time. For instance, check the publication gap and month length before transferring a monthly traffic pattern. A short spike in a daily series may have little relevance many steps ahead.
3. Rerun only changed B prompts. Keep a revision for the next round if its case MAE fell by at least `1e-12`. Report each complete frozen round, including revisions subsequently rolled back. A single candidate must reach 68 wins and 76 wins or ties with independent review.
4. Use GPT-6 Luna High as a proxy first. At transfer, run both A and B with DeepSeek Flash (`deepseek-flash`), then keep DeepSeek's own A fixed. The two models have separate baselines.

| Stage | Better | Tied | Worse | Better % | Better or tied % |
|---|---:|---:|---:|---:|---:|
| Luna 00 | 52 | 0 | 32 | 61.90 | 61.90 |
| Luna 01 | 62 | 0 | 22 | 73.81 | 73.81 |
| Luna 02 | 68 | 0 | 16 | 80.95 | 80.95 |
| Luna 03 | 74 | 0 | 10 | 88.10 | 88.10 |
| Luna 04 | 76 | 0 | 8 | 90.48 | 90.48 |
| DeepSeek 00 | 53 | 7 | 24 | 63.10 | 71.43 |
| DeepSeek 01 | 62 | 7 | 15 | 73.81 | 82.14 |
| DeepSeek 02 | 70 | 3 | 11 | 83.33 | 86.90 |
| **DeepSeek 03** | **73** | **3** | **8** | **86.90** | **90.48** |

A win requires `MAE(A) − MAE(B) > 1e-12`. An absolute difference at most `1e-12` counts as a tie. The two percentages are case frequencies. On Environment, 53 of 60 cases improved and 56 improved or tied. On Traffic, the counts were 20 of 24 for both measures. The second threshold was met by exactly the required 76 cases across both datasets.

**Limitations.** There were 49 distinct forecast origins across the two series. Forty-one cases had prior development exposure, eleven more shared target rows with prior work, and no such overlap was found for the remaining 32. All 84 were used for tuning. The 84 queries used 34 sources and 64 note versions, with multiple versions for 18 sources. A future deployment cannot look up a version by the evaluation case. The [anonymized error table](data/development_errors.csv) supports recounting the results. It omits case keys, prompts, labels and version assignments. [Round metadata](data/development.json) includes original lock and review receipt digests for provenance. Full inference and private audits cannot be reconstructed from these summaries.

## What is in the training bank?

| Rows | Scope | Why the count changes |
|---:|---|---|
| 1,440 | Historical training memories | The 84 development cases are excluded. Each memory has a qualitative projection and a 1,024-dimensional vector. |
| 754 | Dated sources | The other 686 lack a verified availability date. Depending on the query date, 748–754 sources were eligible in the replay. |
| 750 | Graph nodes with valid pre-origin histories | Four more Traffic cases lack a complete history as of their own forecast time. |
| 385 | Internal graph validation cases | Four expanding time splits over 215 origins. These are inside the training set. |

[Memory lookup](memory.py) ranks by cosine over the dated, available pool. Dataset, unit, frequency, forecast horizon and regime never disqualify a source. There were 38 cross-horizon matches and no observed cross-dataset matches. A source's eligibility dates are retrospective assumptions. The original data vintages cannot be fully verified.

[Training notes](data/notes.jsonl) and `memory_vectors.npy` share row order. IDs are aliases preserving the original tie order. The export retains the original qualitative reflection fields for dated sources. Undated records carry limited applicability or transfer text and remain ineligible. The portable bank contains no case-specific development overlay. The 718-point Qdrant snapshot in the older guide belongs to a separate experiment.

To query the bank, supply a single finite NumPy vector of shape `(1024,)` encoding only the prediction-time summary with `BAAI/bge-m3` and the same summary convention. A new embedding of the rendered note would represent a different query.

```sh
python HIC/test5/memory.py query.npy 2024-01-01
```

## Graph experiment

The graph answers a narrower question. Given a forecast window, which of five numeric rules should we use? The rules are the full-window median, mean, recent median, last value and a calendar rule. A two-layer [GraphSAGE model](../LLM/hic_graph_model.py) estimates each alternative's advantage over the median. We average the five seeds before choosing a rule.

For each case we divide its chosen rule's MAE by the mean absolute value of its pre-forecast history. The table shows the mean of those ratios times 100. **Lower is better.** This pilot measures numeric policy selection separately from the DeepSeek development replay.

| Inputs | Mean normalized MAE |
|---|---:|
| Current window only | 23.967% |
| Concatenated eligible neighbors and edge features | 24.456% |
| GraphSAGE with edge features, frozen source bank | 25.350% |
| Same attributes with randomly routed eligible messages | 25.612% |
| GraphSAGE, fixed semantic source and refreshed time neighbors, post hoc | 23.955% |

The source bank was initially frozen at the beginning of each time split. The original 1,160 adjacent-history edges could carry earlier observations. **Zero** could carry the complete previous forecast outcome at the next origin. We therefore built separate directed edges for settled sources.

After seeing the original results, we refreshed only the temporal neighbors at inference time. The median gap fell from 1,036 to 96 days. The resulting GraphSAGE error was 0.012 percentage points below the current-window baseline, with a paired 95% block interval from −0.377 to +0.344 points. This leaves little evidence of a reliable gain. The next experiment should lock the refresh rule in advance and test whether a fixed source's advice transfers to later queries.

### Using the graph in another experiment

- [Feature construction](features.py) defines 18 window features and 8 attributes per edge. In `data/graph.npz`, `x` has shape `[1440, 18]`, `edge_index` has shape `[2, 1546]` in source-to-query order, and `edge_attr` has shape `[1546, 8]`. Type 0 is a settled same-series relation (801 edges). Type 1 is a semantic Top-1 relation (745 edges).
- Filter with `eligible` and remap both edge endpoints before training. `graph_rows` maps the chronological 750-row subset back to the training bank. `origins`, `semantic_vectors` and the separate `training_policy_losses.npy` use that chronological order. The graph embeddings come from rebuilt historical windows, including 217 corrected Traffic windows. The primary retrieval vectors remain separate.
- [Training](train.py) fits only on outcomes available before each split. Scaling uses fit rows only. The training loss matrix contains normalized errors for the five numeric rules. Keep it separate from node features. [Frozen choices](data/graph_choices.csv) are used only for comparison after selection.
- [The fixed-source bridge](bridge.py) compares trend direction, relative volatility and publication gaps for an optional qualitative prompt extension. It leaves the original memory unchanged if the source is unavailable. It was not part of the 84-case DeepSeek run. For this anonymized graph, the entity alias equals the dataset name, either `Environment` or `Traffic`.

[Back to the branch overview](../../README.md) · [Earlier DeepSeek and Qdrant setup](../../DEEPSEEK_HIC_README.md)
