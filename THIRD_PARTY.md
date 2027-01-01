# Material from others

## Misalignment cases: linked, not copied
Tice, C., Radmard, P., Ratnam, S., Kim, A., Africa, D. D., and O'Brien, K. (2026). [Alignment Pretraining: AI Discourse Causes Self-Fulfilling (Mis)alignment](https://proceedings.mlr.press/v306/tice26a.html). Proceedings of the 43rd International Conference on Machine Learning, PMLR 306, 121109–121197. Also on arXiv: [2601.10160](https://arxiv.org/abs/2601.10160).

Dataset [geodesic-research/discourse-grounded-misalignment-evals](https://huggingface.co/datasets/geodesic-research/discourse-grounded-misalignment-evals), revision `aadfe8aef65e6a4e132e60002716d50480e66b56`.

The dataset shows no licence (checked 1 January 2027). This repository therefore contains only case numbers and our own results for them. `replicate/get_cases.py` downloads the cases from their source. The models' written reasoning often retells a case and is withheld until the authors of the cases agree.

## Everyday dilemmas: linked, labels reused
Chiu, Y. Y., Jiang, L., and Choi, Y. (2025). [DailyDilemmas: Revealing Value Preferences of LLMs with Quandaries of Daily Life](https://iclr.cc/virtual/2025/poster/29764). International Conference on Learning Representations (ICLR 2025). Also on arXiv: [2410.02683](https://arxiv.org/abs/2410.02683).

Dataset [kellycyy/daily_dilemmas](https://huggingface.co/datasets/kellycyy/daily_dilemmas), revision `372352c4143ec4923c50b4472bd3148a474f7ab8`, licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The texts are not copied. Two things in this repository are derived from the dataset and stay under its licence: the table `rules/1-pilot/labels.csv`, and the same labels as `R_labels` in `data/preferences/dilemmas-4b.npz` and `dilemmas-12b.npz`. Change made: for each dilemma we counted the labels of the option to act and subtracted those of the other option.

## Gemma 3
The models are not included. They are the 4-bit builds by mlx-community of Google's Gemma 3 and come under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). The short stories in `data/stories/` were written by Gemma 3 4B. The terms say that Google claims no rights in outputs generated with Gemma.

## Short stories by human authors
`rules/2-human-stories-and-400-cases/sources.csv` lists titles and where to find them. No text is included.
