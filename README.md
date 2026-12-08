# EviDop

**AI-Driven Dopant Screening and Fixed-Element Ratio Optimization for Mn-Rich Lithium Manganese Iron Phosphate**

Yi-Hao Wang · Jun-Jie Chen · Ze-Feng Gao · Xuan-Yi Yuan · Zhong-Yi Lu

[Quick start](#quick-start) · [Model adapter](https://huggingface.co/yhwang903/EviDop-Qwen3-32B-LoRA) · [Training examples](https://huggingface.co/datasets/yhwang903/EviDop-LMFP-Training-Samples) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Citation](#citation)

EviDop combines natural-language mechanistic analysis (NLMA), numerical
candidate scores, and experimental feedback to guide multi-element doping of
Mn-rich LMFP/C cathodes. An NLMA report describes possible benefits, risks,
and measurements that can help compare two formulations. Results from
electrochemical tests guide the choice of starting formulation for the next
round of ratio adjustment.

## Study overview

<p align="center">
  <img src="assets/evidop-workflow.png" alt="EviDop workflow from literature-informed model preparation and candidate assessment to formulation selection and experimental testing" width="920">
</p>

## What is included

| Component | What you can run |
| --- | --- |
| Nominal composition checks | Verify the M-site sum and compare a revised formulation with an anchor while keeping Mn and the element set fixed. |
| Score fusion | Average language scores from AB and BA presentations by candidate ID, then combine them with the numerical scores. |
| NLMA inference example | Load the EviDop LoRA on Qwen3-32B and generate a report for a formulation and experimental objective. |
| Evaluation replay | Recompute the NLMA30 score summary, QA71 counts, ranking agreement for 72 pairs, and the JACS 30-start summary from the SI tables. |

## Quick start

Run these commands from the repository root with Python 3.10 or later.
Composition checks, score fusion, and evaluation replay use the Python
standard library.

```bash
python -m evidop validate examples/06869.json --anchor examples/app0001.json
python -m evidop score examples/pair_scores.json
python -m evidop nlma examples/app0001.json --prompt-only
python -m unittest discover -s tests
```

The first example checks the nominal composition of 06869 against APP0001.
The score example uses illustrative inputs. Candidates A and B obtain fused
scores of 0.596 and 0.622, respectively.

### Generate an NLMA report

```bash
python -m pip install -e ".[inference]"
python -m evidop nlma examples/app0001.json --output nlma_output.json
```

The command downloads Qwen3-32B and loads the
`ratio_teacher_plus400` LoRA from the linked model repository. It requires a
device or offload setup with enough memory for the 32B base model. Use
`--adapter PATH` for a local adapter directory or `--revision REVISION` to pin a Hub
revision. Access to hosted files follows each repository's visibility settings.
The example prompt is provided for local use. See the [inference notes](docs/REPRODUCIBILITY.md#inference) for how it relates to the study.

### Replay the Supporting Information tables

From the repository root, run the commands below to read the four evaluation tables from `data/`.

```bash
python -m evidop replay ./data
python -m evidop replay ./data --section ranking72 --output replay_results.json
```

The [replay guide](docs/REPRODUCIBILITY.md#evaluation-replay) lists the
required CSVs and explains the reported counts.

## Results

| Evaluation | Result |
| --- | --- |
| NLMA30, mean scores from two model judges | 0.594 for Qwen3-32B and 0.758 for the fine-tuned model |
| QA71, multiple-choice questions | 43/71 for Qwen3-32B and 53/71 for the fine-tuned model |
| Retrospective ranking of 72 candidate pairs | 59/72 with the numerical score, 61/72 after fusion without NLMA, and 64/72 after fusion with NLMA |
| JACS ratio-recovery display set | 30 starts × 6 attempts, 177 valid outputs, and one exact match at S1750's first attempt |

S1750 was included in the display set after its exact match was known. That
case illustrates ratio recovery under the stated constraints, and the full
display set records the other outcomes. The ranking analysis uses recorded
scores for a development comparison.

In experiments, 06869 delivered **77.58 mAh g⁻¹** at 10 C compared with
**59.91 mAh g⁻¹** for undoped BL-MN60. The respective capacity retentions
after 4,000 cycles at 10 C were **89.8%** and **79.9%**. These endpoints
are reported in the manuscript and its Supporting Information.

## Data and model access

The [data directory](data/) contains the evaluation records, nominal sample
compositions, and processed electrochemical results released with this project.
The model adapter and training examples are hosted on Hugging Face.

| Resource | Location and coverage |
| --- | --- |
| Qwen3-32B LoRA | [Model repository](https://huggingface.co/yhwang903/EviDop-Qwen3-32B-LoRA) with the adapter, configuration, and loading instructions |
| Training examples | [Dataset repository](https://huggingface.co/datasets/yhwang903/EviDop-LMFP-Training-Samples) with six SFT examples and twelve final-stage DPO pairs |
| NLMA evaluation | [NLMA30_task_scores.csv](data/NLMA30_task_scores.csv) and [E01_30_scores_and_reasons.csv](data/E01_30_scores_and_reasons.csv) contain per-task model and expert evaluations, respectively. |
| Question-answering evaluation | [QA71_item_results.csv](data/QA71_item_results.csv) and [OpenQA12_per_item_verified.csv](data/OpenQA12_per_item_verified.csv) contain per-question results for the multiple-choice and open-ended tasks. |
| Candidate ranking | [Ranking72_paired_scores.csv](data/Ranking72_paired_scores.csv) contains the 72 pairwise comparisons. |
| Experimental data | [sample_formulas.csv](data/sample_formulas.csv) and [electrochemical_summary.csv](data/electrochemical_summary.csv) contain nominal formulations and measured electrochemical endpoints. |
| JACS ratio-revision example | [JACS_display180_outputs.csv](data/JACS_display180_outputs.csv) contains the 180 outputs for the 30 starting formulations shown in the Supporting Information. |
| Final-stage training settings | [Configuration record](configs/nlma_training_stage.json) for the released NLMA adapter |

The LoRA link covers the adapter used for NLMA30 and QA71. OpenQA12 and
the JACS ratio-revision experiment used separate model configurations.
The deposited training subset illustrates the supervision and preference
formats. Training from scratch requires the full inputs and upstream
checkpoints.

## Citation

If you use the code, cite **EviDop** via [CITATION.cff](CITATION.cff).
The manuscript is *AI-Driven Dopant Screening and Fixed-Element Ratio
Optimization for Mn-Rich Lithium Manganese Iron Phosphate*, by Yi-Hao Wang,
Jun-Jie Chen, Ze-Feng Gao, Xuan-Yi Yuan, and Zhong-Yi Lu.

## License and resources

See [NOTICE.md](NOTICE.md) for the upstream model license and the scope of the
repository materials.
