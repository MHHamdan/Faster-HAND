# hand-read2016-mixed-page-s0

One model that reads **one, two or three** READ 2016 pages placed side by side and decides from
the image where the document ends. Part of **Faster-HAND**
([github.com/MHHamdan/Faster-HAND](https://github.com/MHHamdan/Faster-HAND)); training and
evaluation code for this model: [github.com/MHHamdan/HAND-Hierarchical](https://github.com/MHHamdan/HAND-Hierarchical).

- **Architecture:** the Faster-HAND page architecture, unchanged: fully convolutional encoder,
  eight-layer transformer decoder, one output stream of characters and layout tokens (page, page
  number, section, annotation, body). 7,033,700 parameters. No draft heads.
- **Training:** initialised from `hand-read2016-page`; 60 epochs over the 350 single-, 169
  double- and 116 triple-page READ 2016 training images together with synthetic documents of
  one to three pages; checkpoint with the lowest CER on the 90-image mixed validation set.
  This file is **seed 0**, selected at epoch 35 (22,860 samples seen; validation CER 4.30 %).
- **Input:** an RGB image of 1–3 pages concatenated horizontally, resampled to 150 dpi.
- **Decoding limits** (in `config.json`): 9,000 symbols, 1,000 lines, 150 symbols per line.

## Results (READ 2016 test, greedy decoding, batch size 1, mixed precision)

This seed. CER and WER in percent; pages = images whose output has the correct number of opening
and closing page tokens.

| Scale | Images | CER | WER | LOER ↓ | mAP-CER ↑ | Pages |
|---|---:|---:|---:|---:|---:|---:|
| Single page | 50 | 3.55 | 13.21 | 0.0517 | 0.9414 | 50 of 50 |
| Double page | 24 | 3.58 | 13.27 | 0.0463 | 0.9414 | 24 of 24 |
| Triple page | 16 | 3.79 | 13.46 | 0.0483 | 0.9149 | 16 of 16 |

Three seeds (mean ± sample standard deviation over seeds, computed from the per-image test records). Every seed reads all
90 test images with the correct page count.

| Scale | CER | WER | LOER | mAP-CER |
|---|---:|---:|---:|---:|
| Single page | 3.44 ± 0.18 | 13.05 ± 0.41 | 0.0435 | 0.940 |
| Double page | 3.63 ± 0.06 | 13.29 ± 0.17 | 0.0404 | 0.938 |
| Triple page | 3.67 ± 0.11 | 13.40 ± 0.17 | 0.0503 | 0.917 |

## Scope and limitations

- Reads one to three pages. It does **not** extrapolate: on four-page images it reads the first
  three pages and stops.
- The double- and triple-page test sets are small (24 and 16 images) and are built from the same
  50 test scans as the single-page set.
- Trained and evaluated on historical German (READ 2016, Ratsprotokolle, 1470–1805) only.

Verified before release: decoding READ 2016 test images (two per scale) with these weights
reproduces, token for token, the predictions on which the reported results were computed.

```python
import sys; sys.path.insert(0, "release")
from hand_release.inference import HANDRecognizer
model = HANDRecognizer.from_pretrained("weights/hand-read2016-mixed-page-s0", kv_cache=True)
doc = model.read("pages.jpg", source_dpi=300)   # one, two or three pages side by side
print(doc.text)
```

## Licence and attribution

These weights are released under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). They are Adapted Material of:

- **Pretrained Document Attention Network for Handwritten Text Recognition**, Denis Coquenet,
  Zenodo, DOI 10.5281/zenodo.7244382, CC BY 4.0, file `fcn_read_2016_line_syn.pt`
  (sha256 557d6c349131b113c1e316effdb028eff9b37bf39a48d0689125a3783b86a7c3). Its encoder weights
  initialised the page model from which this model was trained. The model was trained on
  READ 2016 (Sánchez et al., Zenodo 10.5281/zenodo.1297399, CC BY 4.0).

The weights are provided as-is, without warranty. The code that loads them is MIT-licensed, with
DAN-derived files under CeCILL-C; see `release/NOTICE.md` in https://github.com/MHHamdan/Faster-HAND.

## Citation

Please cite the software: https://github.com/MHHamdan/Faster-HAND (see `CITATION.cff`).
