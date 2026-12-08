# Reproducibility guide

## Inference

The local example uses the released `ratio_teacher_plus400` adapter and
`Qwen/Qwen3-32B`. The base model uses the Qwen chat template with thinking
disabled. The example uses greedy generation and a formulation-focused
prompt. It shows how to use the adapter for a new input. Replaying the
published judge scores uses the archived tables described below.

The [training-stage record](../configs/nlma_training_stage.json) gives the
final DPO settings available for this checkpoint. It was saved at step
400. The last stage used 1,243 training pairs and 144 validation pairs.
The checkpoint inherits earlier adaptation. For both the training samples
and the model, record the Hugging Face revision you used.

## Evaluation replay

Run `python -m evidop replay ./data` from the repository root. The command
reads the four Supporting Information tables listed below from `data/` and
writes a separate JSON summary when `--output` is supplied.

| Section | Required file | What the command checks |
| --- | --- | --- |
| `nlma30` | `NLMA30_task_scores.csv` | Means across 30 matched tasks and the mean of the paired differences. The input contains the scores already averaged across judges. |
| `qa71` | `QA71_item_results.csv` | Checks the four models' item-level flags against their choices and the answer key. |
| `ranking72` | `Ranking72_paired_scores.csv` | Computes the AB/BA averages, applies 0.8 numerical / 0.2 language weighting, and checks the agreement flags for all three conditions. |
| `jacs30` | `JACS_display180_outputs.csv` | Checks 30 starts with attempts 1–6, verifies consistent starting distances and exact-match flags, and counts valid outputs, first-attempt changes, exact matches, and threshold crossings from the recorded flags and distances. |

For ranking, higher scores receive higher priority. A score difference of
at most `1e-12` is counted as a tie. The input file supplies the reference
direction and the model labels. The replay reports those labels as supplied
and recomputes the numerical comparisons. For the 0.015 threshold in the
JACS display set, a start counts once if it begins at or beyond the threshold
and at least one valid output falls below it.

The original experiments also used separate reports, ranking and judging
services, and a ratio-revision checkpoint. These utilities cover local
inference with the NLMA adapter and arithmetic checks on the supplied
evaluation records. The Supporting Information gives the experimental and
evaluation protocols, confidence intervals, and other controls.

## Formulation examples

Each JSON input gives a nominal `m_site` mapping. The two composition
examples use APP0001 and the tested ratio revision 06869. Zero entries
are omitted. The anchor check compares the Mn coefficient and the
set of nonzero elements. It treats Fe like the other coefficients
when checking the sum. Phase stability, valence, site occupancy and
electrochemical performance require separate evidence.
