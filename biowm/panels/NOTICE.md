# Sources and changes to the data

These five evaluation files preserve the original train/test splits. They contain derived observations or summary counts and no fitted model weights. Follow the links below for attribution and terms. Cite each source you use.

| Files | Source | What changed |
|---|---|---|
| M04.npz | Kieran Sweeney, [Light sweep data, v1](https://doi.org/10.17632/gfjz9zktjw.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Selected the common reporter cohort, filtered flagged rows, split by day, standardized three fluorescence channels using training data and sampled test cells. |
| O09-E.npz, O09-FG.npz | Tahoe Bio, [Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M), revision `349e2a55f5538a3e73b32a06c6bdd8e9e87011e8`, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Selected the fixed 14 plate folds and their 128-feature expression matrices. Groups are indexed within a fold. |
| S02.npz | Paweł Nałęcz-Jawecki et al., [ERK KTR translocation after pulsatile optoFGFR stimulation, v1.1](https://doi.org/10.5281/zenodo.7808385), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Converted the 66 binary-program recordings to known schedules, mean histories and peak counts by candidate minute. |
| M03.npz | Andrew C. Bergen et al., [Modeling single-cell phenotypes links yeast stress acclimation to transcriptional repression and pre-stress cellular states](https://doi.org/10.7554/eLife.82017), eLife, source data 1 and 2, v2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Converted two workbooks to stimulus schedules, mean histories and capture counts per colony, reporter and time. |

The conversion script is `scripts/build_external_panels.py`. It uses the original acquisition manifests for S02 and M03, the M04 well-clock preparation, and the O09 known-condition and fixed-feedback fold directories. The evaluation package already includes the converted panels. The scoring command checks the SHA-256 values in `biowm/external_v1.json` and the reference score in every fold. Local preparation regenerates separate model inputs, staged reveals and scoring targets.

The public package supports open evaluation. Keep each split isolated. Never use other folds, labels or the packaged panel archives as extra training or test features.
