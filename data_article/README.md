# Code of the BanglaHand data article

| File | Content |
|---|---|
| `code/banglahand_measures.py` | Ink fraction, stroke width and slant (Figure 2), text block and printed border lines, grey-level and framing measures |
| `code/audit_acquisition.py` | Acquisition audit: predicts the hand from features that contain no handwriting shape, with all images of the test writers held out |
| `metadata/acquisition_features.csv` | Input of the audit, one row per photograph (`release_set`: main or flagged) |

```bash
python data_article/code/audit_acquisition.py                      # balanced accuracies, a few seconds
python data_article/code/audit_acquisition.py --permutations 999   # with p-values, a few minutes
```

Expected: 66.4% (grey levels of the whole photograph, p = 0.025), 61.5% (paper pixels only, p = 0.095) and 72.7% (printed lines and text-block position, p = 0.005).

The scripts for curation and validation are in `scripts/dataset_build/` and `scripts/validate_dataset.py`. The photographs are on Mendeley Data (see the main README).
