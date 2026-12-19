# Evaluation report and regression guide

[Project home](../README.md) · [Architecture](architecture.md) · [Operations](operations.md) · [API](api.md)

## What the evidence supports

The historical 30-case run found every labeled source location for the 23 questions with expected locations. It also returned many locations outside the labeled set. Generated answers covered an estimated 78.8% of required facts on the 22 cases scored for coverage. Retrieving the right section and conveying everything it says are separate tasks.

**Scope.** These figures come from local chat run `20261218T055821Z-chat` on 18 December 2026. This run predates the routing changes in `9234da5`. It used synthetic regression questions inspected during development. It cannot establish current performance on unseen company questions. No overall answer accuracy was measured.

### Selected metrics

| Metric | Mean | Cases | Interpretation |
|---|---:|---:|---|
| Retrieval recall | 100.0% | 23 | Fraction of expected document–location pairs retrieved |
| Citation recall | 100.0% | 22 | Fraction of expected pairs cited |
| Citation precision | 90.1% | 22 | Fraction of cited pairs matching labeled locations |
| Semantic fact coverage | 78.8% | 22 | Estimated coverage of required facts by answer sentences |
| Claim support | 77.0% | 22 | Automated support check against cited text |
| Fact coverage proxy | 68.9% | 22 | Earlier conservative check retained for comparison |
| Expected abstention | 100.0% | 8 | Expected refusals, including a blocked user injection |

Each mean uses only applicable cases. For the full metric set, [run the evaluation](#run-a-comparison) and open the generated `summary.json`. The evaluator compares distinct source locations, so extra passages can reduce precision even when they provide useful context. Automated entailment may reject valid paraphrases and miss contradictions. See the [scoring code](../cedo/scoring.py) and [fixture definitions](../evaluation/README.md).

| Outcome | Count |
|---|---:|
| Answered | 20 |
| Partial answer | 2 |
| Insufficient evidence | 7 |
| Blocked | 1 |

The run completed 30 cases with **25.98 seconds median latency** and **72.51 seconds p95**. These are local end-to-end timings. Model loading, CPU load, context length and the number of model calls can all affect subsequent runs.

### Where to investigate first

- **PDF evidence.** The six PDF cases averaged 63.9% semantic fact coverage and 43.3% claim support. Inspect page boundaries, extracted text and the passage supplied to the writer.
- **Multiple sources.** The five multi-document cases averaged 86.7% semantic fact coverage and 66.7% claim support. Review which citation supports each claim and whether every condition survived synthesis.
- **Routing.** Add unseen pairs of general and company-dependent requests. Include a topic change after a policy turn. Review the chosen scope independently of the generated prose.

Categories overlap and sample sizes are small. Treat these observations as review priorities.

## Run a comparison

From the repository root, use the configured local environment and an active index. Start Ollama for chat runs. Run commands sequentially.

```powershell
$cedoPython = (Resolve-Path '.\.venv\Scripts\python.exe').Path
git rev-parse HEAD
ollama list
& $cedoPython -B -m cedo status
& $cedoPython -B -m unittest discover -s tests
& $cedoPython -B -m cedo.evaluate --split all --retrieval-only
& $cedoPython -B -m cedo.evaluate --split all
& $cedoPython -B -m cedo.evaluate --split fresh
& $cedoPython -B -m cedo.evaluate --split validation
```

| Split | Size | How to use it |
|---|---:|---|
| [dev](../evaluation/dev.json) | 18 | Inspect failures and iterate |
| [test](../evaluation/test.json) | 12 | Fixed regression checks |
| `all` | 30 | Combines dev and test only |
| [fresh](../evaluation/fresh.json) | 5 | Additional regression questions |
| [validation](../evaluation/validation.json) | 4 | Focused evidence checks |

The three chat commands cover 39 distinct fixture entries. Retrieval-only mode bypasses conversation planning and generation. Use its results to isolate search behavior. Unit tests check contracts and regressions. A passing suite alone does not establish answer quality.

### Read and resume a run

The [runner](../cedo/evaluate.py) prints a directory under `reports/evaluation/`. Check `run.json` for the configuration fingerprint, `summary.json` for machine-readable scores and `report.md` for case-level review. Generated files can include text and passages. Keep them local.

To resume an interrupted run, repeat the original flags and append `--resume RUN_NAME` using the directory name printed by the runner. Add `--report-only` to score existing checkpoints without generating missing responses. A different fingerprint requires a new run. Check completed versus planned counts before reporting results.

### Review a prompt or retrieval change

1. Record the commit, model tag and digest, hardware, effective corpus, search flags, prompt versions and case IDs. Save the baseline report locally.
2. Change one component. For example, compare `CEDO_HYBRID` off and on using the same active index. Keep expected answers outside prompts.
3. Compare per-case results. Inspect new refusals, missed conditions, contradicted values, citations, blocked requests and latency outliers.
4. For a quality claim on new data, freeze the implementation and labels before testing on unseen questions. Have a reviewer grade correctness, completeness and support separately. Report failures and denominators alongside averages.
