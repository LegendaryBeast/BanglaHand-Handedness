# BanglaHand: handedness recognition from Bangla handwriting

Code and saved results for the study of writer-independent handedness identification on **BanglaHand**, a balanced dataset of handwritten Bangla paragraphs from 42 writers (21 left-handed, 21 right-handed).

- **Dataset:** BanglaHand, Mendeley Data, V2, doi:[10.17632/n4sjstdzfy.2](https://doi.org/10.17632/n4sjstdzfy.2) (CC BY 4.0; the data file is identical to V1). It is described in the data article *BanglaHand: A Dataset of Handwritten Paragraphs for Writer-Independent Handedness Recognition* (Data in Brief, under review).
- **Research article:** *Handedness recognition from Bangla handwriting: A writer-independent study with shortcut controls* (under review).

The images are **not** stored in this repository. Download them from Mendeley Data, unzip, and rename the folder to `dataset/` in the repository root.

## Repository layout

```
├── README.md, REPRODUCIBILITY.md, requirements.txt, LICENSE, CITATION.cff
├── scripts/                     analysis pipeline (see REPRODUCIBILITY.md)
│   └── dataset_build/           record of how the released images were prepared from the camera originals
├── tests/                       regression tests (pytest)
├── notebooks/                   Kaggle notebooks: dataset check, full pipeline on a T4 GPU
├── data_article/                measures and acquisition audit of the data article
├── audit/                       dataset validation: SIFT-RANSAC duplicate screen, integrity table, fix log
└── results/
    ├── final42_2026-10-19/      primary run on the whole photographs: features, predictions, permutation nulls, summaries
    ├── ijdar_dev_2026-11-12/    line-free main analysis, printed-border audit, MATRA-INK, published baselines
    └── csafe_ijdar_2026-11-12/  English CSAFE cohort: protocol, features, results
```

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
```

The saved results in `results/` contain every number reported in the papers. To regenerate them from the images, follow `REPRODUCIBILITY.md`. It lists every command with its outputs and run time; the full pipeline takes about 4–5 hours on an 8-core laptop.

## Main components

- **Evaluation protocol:** writer-independent, stratified five-fold cross-validation over writers (20 repetitions), whole-writer permutation tests, writer-bootstrap intervals, acquisition controls and adjustments.
- **Representations:** HC-183 ink-gradient descriptor; STROKE, 208 writing-only stroke features from binary, size-normalised outlines; MATRA-INK, ink along and across the Bangla headstroke; five re-implemented published descriptors; frozen ResNet-18, EfficientNet-B0 and ViT-B/16; fine-tuned ResNet-18.
- **Main analysis:** line-free text blocks (printed border lines removed, page outside the text block set to paper), and the same protocol applied to the English CSAFE cohort.
- **Diagnostics:** mirror test, capture-time analysis, pseudo-pressure measures, leakage pitfalls (writer identification, image-level splits).

## Citation

Please cite the dataset and the articles; see `CITATION.cff`.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, distributed through Mendeley Data.

## Authors

Tanzim Hasan Prappo (corresponding, tanzimh46@gmail.com), Sayeed Hassan, Sayem Ali, Sukhendra Nath Dhar, M. Shahidur Rahman. Department of Computer Science and Engineering, Shahjalal University of Science and Technology, Sylhet, Bangladesh.
