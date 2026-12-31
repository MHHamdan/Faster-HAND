# Faster-HAND

**Fast and memory-efficient recognition of text and layout in variable-page handwritten documents**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MHHamdan/Faster-HAND/blob/main/demo/FasterHAND_demo.ipynb)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-Hugging%20Face-yellow)](https://huggingface.co/collections/MHamdan/hand-decoding-6ac083dab73470ecf7f95551)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Weights: CC BY 4.0](https://img.shields.io/badge/weights-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Faster-HAND reads a handwritten document image, one page or several side by side, and emits its
transcription and its layout as **one autoregressive sequence** of characters and layout tokens
(page, page number, section, annotation, body) in reading order. There is no segmentation stage.
This repository holds the model, the training and evaluation code, the run records behind every
reported number, seven released READ 2016 models and a Gradio demo.

Code and models accompany the manuscript *Faster-HAND: Fast and Memory-Efficient Recognition of
Text and Layout in Variable-Page Handwritten Documents* (Hamdan, Rahiche, Cheriet), which is
under review. No dataset is redistributed.

<p align="center">
  <img src="docs/gallery/triple_page_decoding.gif" width="720"
       alt="Animation of the triple-page FasterHAND model's output on READ 2016 triple-page test image 5. Three concatenated page scans are shown with their reference regions and reading-order path; the page whose text is being revealed is outlined and later pages are dimmed. Beneath the image, the decoded text appears two lines at a time, with page, page-number, section, annotation and body tokens shown as colored tags." />
</p>

## What is in it

Faster-HAND keeps the architecture of DAN (fully convolutional encoder, eight-layer transformer
decoder, 7.0 M parameters) and changes how the interleaved stream is decoded, stored and trained:

| | What it does | Result on READ 2016 |
|---|---|---|
| **Speculative decoding** | Four light draft heads on the frozen decoder propose the next symbols, characters and layout tokens alike; one decoder pass verifies them; an exact rollback of the decoder-state cache makes the output identical to greedy decoding | **2.73–2.95× lower latency**, same output (50/50 pages in fp32) |
| **Shared visual key/value projection and cache** | One key/value projection of the visual memory serves all eight decoder layers, so the keys and values are computed and stored once per image | **−13.1 % parameters** at unchanged validation CER; visual cache **8× smaller**; decoding-phase peak memory **−9 to −20 %** (1–3 pages) |
| **Variable-page reading** | One model trained on a mixture of single, double and triple pages decides from the image where the document ends | correct page count on **all 90 test images, for each of 3 seeds**; CER 3.4–3.7 % |

Against the public DAN weights, under an identical architecture, training budget and protocol, the
page model differs by +0.138 pp CER on the 50 test pages (95 % CI [−0.188, +0.493], *p* = 0.42):
statistically indistinguishable.

## Quick start

```bash
git clone https://github.com/MHHamdan/Faster-HAND && cd Faster-HAND
pip install -r requirements.txt huggingface_hub
```

```python
import sys; sys.path.insert(0, "release")
from hand_release.inference import HANDRecognizer

# a single page, with speculative decoding (same output as greedy, ~2.7x faster)
model = HANDRecognizer.from_pretrained("MHamdan/hand-read2016-page", kv_cache=True, speculative=True)
page = model.read("page.jpg", source_dpi=300)     # 300 for a raw READ 2016 scan, 150 if resampled
print(page.text)                                   # plain transcription
print(page.raw)                                    # the stream with layout tokens inline
for region in page.regions:                        # parsed layout
    print(region.cls, region.text[:60])

# one to three pages side by side, with one model
model = HANDRecognizer.from_pretrained("MHamdan/hand-read2016-mixed-page", kv_cache=True)
doc = model.read("two_pages.jpg", source_dpi=300)
print(doc.raw.count("ⓟ"), "pages read")
```

Weights are downloaded from Hugging Face on first use. To verify an exact file instead, use the
checksum-pinned GitHub release: `cd release && python -m hand_release.hub --list`.

## Released models

All models are trained on READ 2016 (Early Modern German, 1470–1805) and released under
**CC BY 4.0**. Each was checked before release to reproduce its stored test predictions token for
token.

| Model | Reads | READ 2016 test result | Hugging Face | GitHub release |
|---|---|---|---|---|
| `hand-read2016-page` | 1 page | CER 3.55 %, WER 13.31 %; with draft heads | [MHamdan/hand-read2016-page](https://huggingface.co/MHamdan/hand-read2016-page) | [v1.1.0](https://github.com/MHHamdan/Faster-HAND/releases/tag/v1.1.0) |
| `hand-read2016-page-compact` | 1 page | CER 4.00 %, WER 15.74 % (shared K/V, 500k samples); with draft heads | [MHamdan/hand-read2016-page-compact](https://huggingface.co/MHamdan/hand-read2016-page-compact) | [v1.1.0](https://github.com/MHHamdan/Faster-HAND/releases/tag/v1.1.0) |
| `hand-read2016-double-page` | 2 pages | CER 3.60 %, WER 13.27 %; with draft heads | [MHamdan/hand-read2016-double-page](https://huggingface.co/MHamdan/hand-read2016-double-page) | [v1.1.0](https://github.com/MHHamdan/Faster-HAND/releases/tag/v1.1.0) |
| `hand-read2016-triple-page` | 3 pages | CER 3.48 %, WER 13.41 % | [MHamdan/hand-read2016-triple-page](https://huggingface.co/MHamdan/hand-read2016-triple-page) | [v1.1.0](https://github.com/MHHamdan/Faster-HAND/releases/tag/v1.1.0) |
| **`hand-read2016-mixed-page`** | **1, 2 or 3 pages** | CER 3.44 / 3.63 / 3.67 % (mean of 3 seeds); page count correct on 90/90 | [MHamdan/hand-read2016-mixed-page](https://huggingface.co/MHamdan/hand-read2016-mixed-page) (branches `seed-0`, `seed-1`, `seed-2`) | [v1.2.0](https://github.com/MHHamdan/Faster-HAND/releases/tag/v1.2.0) |

Which one to use: the **mixed-page** model when the number of pages is not known in advance; the
**page** model with speculative decoding for the fastest single-page reading. The fixed-scale
models read exactly the page count they were trained on. No model reads more than three pages:
on four-page images the mixed-page model reads three and stops. The IAM and KHATT models are not
released, because those corpora are licensed for registered research use.

## Architecture

<p align="center">
  <img src="docs/assets/hand_architecture.png" width="440"
       alt="FasterHAND architecture. (1) A fully convolutional encoder with six convolutional and four depth-wise separable blocks maps the document image to a 256-channel feature grid of size H/32 by W/8; a two-dimensional positional encoding is added and the grid is flattened into the visual memory. (2) An eight-layer transformer decoder with causal self-attention banded to 100 symbols, cross-attention to the visual memory and a feed-forward network emits (3) one interleaved stream of characters and circled layout tokens. Two dashed optional mechanisms: A, one shared key/value projection for all eight cross-attentions; B, speculative decoding that drafts symbols with m minus 1 heads, verifies them in one decoder pass and keeps the longest agreeing prefix." />
</p>

The model is `FCN_Encoder` + `GlobalHTADecoder` in [`hand/models/baseline/`](hand/models/baseline/);
`--share-memory-kv` enables the shared projection and cache
([`attention.py`](hand/models/baseline/attention.py)), and the draft heads are in
[`spec_heads.py`](hand/models/baseline/spec_heads.py).

## Results

Greedy decoding, batch size 1, cached visual keys and values, mixed precision, READ 2016 test
split. CER and WER in percent.

**Single pages (50 test pages)**

| Method | CER | WER | LOER ↓ | mAP-CER ↑ |
|---|---:|---:|---:|---:|
| DAN, public weights, our evaluation | **3.41** | 13.05 | 0.0517 | 0.9326 |
| Faster-HAND, our evaluation | 3.55 | 13.31 | 0.0529 | 0.9264 |
| Faster-DAN, published | 3.95 | 14.06 | 0.0382 | 0.9420 |
| DANCER, published | 3.36 | 13.73 | 0.0337 | 0.9473 |
| DANIEL, published | 4.03 | 15.63 | 0.0337 | 0.9266 |

**Inference efficiency (50 test pages).** Each speed-up is the ratio of two latencies measured in
the same session, page by page; error rates are comparable only within a training budget.

| Configuration | Training samples | Parameters | Speed-up | CER | Identical to greedy |
|---|---:|---:|---:|---:|:-:|
| Faster-HAND + speculative (*m* = 5) | 1,258,600 | 7,399,668 | 2.73× | 3.55 | 50 of 50 |
| Faster-HAND + shared K/V | 500,000 | 6,112,612 | 1.01× | 4.00 | – |
| + speculative, mixed precision | 500,000 | 6,478,580 | 2.89× | 4.00 | 48 of 50 |
| + speculative, single precision | 500,000 | 6,478,580 | 2.95× | 4.00 | 50 of 50 |

Under mixed precision the two compact-model pages that differ change by one tie-broken symbol
(≤ 0.01 pp CER, LOER unchanged); in single precision every page is identical.

**Shared visual cache (compact model, same weights, one session).** Memory is peak allocated GPU
memory in MiB, measured after the encoder.

| Scale | Visual cache, per layer → shared | Decoding-phase peak | Outputs identical |
|---|---:|---:|:-:|
| Single page | 64.1 → 8.0 | 655 → 593 (−9.4 %) | 50 of 50 |
| Double page | 128.2 → 16.0 | 763 → 643 (−15.6 %) | 24 of 24 |
| Triple page | 192.1 → 24.0 | 871 → 696 (−20.1 %) | 16 of 16 |

At batch size 1 the peak of the whole read is set by the encoder and does not change (1,133 /
1,730 / 2,329 MiB). Latency is unchanged (0.99–1.01×).

**One to three pages.** Peak memory is the mean peak allocated GPU memory over images, in MiB.
Latencies are comparable only within a block (separate sessions).

| Model | Scale | *n* | CER | WER | LOER ↓ | Pages read | Latency (s) | Peak mem. (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Page model | Single page | 50 | 3.55 | 13.28 | 0.0529 | 1.0 | 2.12 | 1,201 |
| Page model | Double page | 24 | 54.4 | 58.8 | 0.4425 | 1.0 | 2.12 | 1,863 |
| Page model | Triple page | 16 | 68.7 | 72.3 | 0.6019 | 1.0 | 2.43 | 2,525 |
| Double-page adapted | Double page | 24 | 3.60 | 13.27 | 0.0474 | 2.0 | 4.70 | 1,863 |
| Triple-page adapted | Triple page | 16 | 3.48 | 13.41 | 0.0470 | 3.0 | 6.84 | 2,525 |
| **Mixed-page, 3 seeds** | Single page | 50 | **3.44 ± 0.18** | 13.05 ± 0.41 | 0.0435 | 1.0 | 2.13 | 1,201 |
| **Mixed-page, 3 seeds** | Double page | 24 | **3.63 ± 0.06** | 13.29 ± 0.17 | 0.0404 | 2.0 | 4.15 | 1,863 |
| **Mixed-page, 3 seeds** | Triple page | 16 | **3.67 ± 0.11** | 13.40 ± 0.17 | 0.0503 | 3.0 | 6.67 | 2,525 |
| DAN, published, double-page trained | Double page | 24 | 3.70 | 14.15 | 0.0498 | – | – | – |

± is the sample standard deviation over three seeds. The page model reads the first page of a
wider image and stops, and forcing it past that point does not recover the next page; each
adapted model reads the page count it was adapted to. Training on a mixture of page counts gives
one model that reads all three. On triple pages the mixed-page model is 0.19 pp above the
triple-page model on average (paired per-image 95 % CI [−0.11, +0.51] pp): no detectable
difference, but not shown to be equivalent. The double- and triple-page test sets are small and
built from the same 50 scans. Per-image records: [`experiments/multipage/`](experiments/multipage/);
mixed-page training and evaluation: [HAND-Hierarchical](https://github.com/MHHamdan/HAND-Hierarchical).

<p align="center">
  <img src="docs/assets/qualitative_double_page.png" width="640"
       alt="Double-page READ 2016 test image 23 read by the double-page adapted FasterHAND model. Top: both page scans with the reference line boxes colored by region class, the numbered reading-order path and the transition from the left page to the right page. Below: for each page, the reference token stream and the prediction side by side, with layout tokens rendered as tags and character errors in red." />
</p>

**Other scripts and languages.** Separate models, same architecture and procedure, output
vocabulary set to the corpus character set; text only (no layout annotation).

| Dataset | Val. CER | Test CER | Test WER |
|---|---:|---:|---:|
| READ 2016 (historical German, page level) | 3.95 | 3.55 | 13.31 |
| IAM (modern English, page level) | 4.92 | 6.34 | 17.62 |
| KHATT (modern Arabic, paragraph level) | 16.62 | 21.89 | 30.87 |

The rows are not a cross-corpus ranking. KHATT elicits one fixed passage from many writers
(89.2 % of its test character 20-grams occur in the training text), so that row measures transfer
across script and writers, not recognition of unseen text.

Ablations and negative results: [`docs/ablations.md`](docs/ablations.md).

## How it decodes

**Greedy decoding**, seen through the decoder's last-layer cross-attention (blue: attention so
far; red: the current symbol). The decoder follows the reading order of the label scheme without
any explicit line detection.

<p align="center">
  <img src="docs/assets/hand_decoding_test_11.gif" width="560"
       alt="Animation of FasterHAND decoding READ 2016 test page 11 symbol by symbol. The page image accumulates the decoder's last-layer cross-attention for the symbols decoded so far in blue, with the current symbol's attention outlined in red, while the interleaved text and layout token stream grows beneath." />
</p>

**Speculative decoding** on the same page: drafted symbols, then the check — accepted (green), the
first rejected draft replaced by the base model's symbol (red), discarded drafts (grey), and the
extra symbol after a fully accepted draft (blue). 156 passes for 486 symbols; the output is
identical to greedy decoding.

<p align="center">
  <img src="docs/gallery/speculative_decoding.gif" width="560"
       alt="Animation of speculative decoding with four draft heads on READ 2016 test page 11. For each verification pass, four drafted symbols are checked against the base model: accepted drafts turn green, the first rejected draft turns red with the base model's symbol beneath it, the remaining drafts turn grey, and after a fully accepted draft a fifth symbol appears in blue." />
</p>

Every animation and figure is rendered from stored predictions, never decoded or edited for
display. More examples, including failure cases: [`docs/gallery/`](docs/gallery/README.md).

## Demo

A Gradio app reads an uploaded image with any released model and shows the output stream with
layout tokens as colored tags, the plain transcription and the parsed regions.

```bash
pip install -r demo/requirements.txt
python demo/app.py            # http://127.0.0.1:7860   (--share for a temporary public link)
```

Or open the [Colab notebook](https://colab.research.google.com/github/MHHamdan/Faster-HAND/blob/main/demo/FasterHAND_demo.ipynb)
and run all cells. See [`demo/README.md`](demo/README.md).

## Installation for training and evaluation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-pinned.txt     # the environment every number was measured in
pip install -e .
python tools/validate_install_cpu.py       # CPU only; no GPU, dataset or network needed
python -m pytest tests -q                  # CPU test suite
```

`requirements-pinned.txt` is the reference environment (Python 3.11.14, PyTorch 2.9.1+cu128, CUDA
12.8); `requirements.txt` holds loose ranges and `environment.yml` the conda equivalent. Do not
install TensorFlow alongside: a build against NumPy 1.x aborts `import torch.utils.tensorboard`.

**Data.** [`data/README.md`](data/README.md) gives, per corpus, the official source, the split
used, the preparation command and the licence. READ 2016 is CC BY 4.0; IAM and KHATT require
registration with their providers.

```bash
export HAND_EXTERNAL_DATA=/path/to/your/corpora
bash scripts/setup_dataset_links.sh          # data/ symlinks
bash scripts/setup_dan_fonts.sh              # the 41 synthetic-curriculum fonts
python scripts/verify_dan_fonts.py
```

Training from scratch initialises from the public READ 2016 line checkpoint of DAN (Zenodo
[10.5281/zenodo.7244382](https://doi.org/10.5281/zenodo.7244382), CC BY 4.0); place it at
`weights/dan/fcn_read_2016_line_syn.pt`.

## Evaluation

```bash
# a released model on the READ 2016 test split
python release/tools/evaluate_release.py --model weights/hand-read2016-page --split test --device cuda

# efficiency, speculative decoding, and the greedy-identity check
python tools/efficiency_bench.py --n-pages 50 --split test --out <out>.json
python tools/spec_decode.py --m 5 --split test --out <out>.json
python tools/verify_exact_decoding.py

# shared visual cache: per-layer vs shared, memory and output identity
python tools/kv_memory_bench.py --export-dir weights/hand-read2016-page-compact --formatted formatted --out <out>.json

# multi-page evaluation (without and with adaptation); between-seed spread and paired bootstraps
python tools/multipage_eval.py --help
python tools/seed_variance_analysis.py
```

Every reported number uses evaluation batch size 1.

## Reproducing the paper

Training needs a GPU and READ 2016; the page model is a two-phase run of about 89 GPU-hours via
`tools/train.py`. The mixed-page models are trained with
[HAND-Hierarchical](https://github.com/MHHamdan/HAND-Hierarchical) from the page model (4.5–8.8
GPU-hours per seed).

| Document | Contents |
|---|---|
| [`docs/reproducibility.md`](docs/reproducibility.md) | environment, inputs, commands and expected output |
| [`docs/REPRODUCIBILITY_ARTIFACTS.md`](docs/REPRODUCIBILITY_ARTIFACTS.md) | every published artefact, its configuration and the result it supports |
| [`docs/ablations.md`](docs/ablations.md) | ablations and negative results |
| [`docs/model_card.md`](docs/model_card.md) | intended use, limitations, licence chain |
| [`experiments/`](experiments/) | run records and profiling measurements |
| [`release/MANIFEST.md`](release/MANIFEST.md) | SHA-256 of every published file |

## Repository layout

| Path | Contents |
|---|---|
| `hand/` | the library: model (`models/baseline/` is the evaluated system), dataset formatters (including the double- and triple-page builder), trainers, layout metrics |
| `hand/models/experimental/` | components documented in the supplementary but used by no reported model |
| `tools/` | command-line entry points: training, evaluation, efficiency, multi-page study, figures |
| `release/` | inference package (`hand_release`), export and packaging tools, model cards, licence notice and manifest |
| `demo/` | Gradio demo, Colab notebook and three READ 2016 example images |
| `tests/` | CPU test suite |
| `experiments/`, `results_real/`, `results_recovery/`, `dataset_audit.json` | the run records and measurements behind the reported numbers |
| `docs/` | reproducibility guide, ablations, model card, figures and gallery |

## Citation

Until the paper is published, please cite the software; machine-readable metadata is in
[`CITATION.cff`](CITATION.cff).

## License

The author's own code is released under the MIT license ([`LICENSE`](LICENSE)). The tree also
contains:

| Component | License |
|---|---|
| 27 Python files derived from DAN / VerticalAttentionOCR (Denis Coquenet) | CeCILL-C; each carries the upstream notice, listed in [`release/NOTICE.md`](release/NOTICE.md) |
| Trained weights (Hugging Face, release assets) | CC BY 4.0, adapted from the DAN initialisation checkpoint |
| READ 2016 | CC BY 4.0 (Zenodo 1297399); not redistributed |
| IAM, KHATT | research licenses requiring registration; not redistributed |

Read [`release/NOTICE.md`](release/NOTICE.md) before redistributing anything from this tree.
