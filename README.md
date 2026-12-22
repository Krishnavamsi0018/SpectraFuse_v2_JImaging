# SpectraFuse-v2

Code and per-run results for the manuscript

> **SpectraFuse-v2: Multi-Layer Foundation Features and Decoder-Reconstruction Pseudo-Fakes for Generalizable Detection of Diffusion and In-the-Wild Face Forgeries**
> Supriya and Seshaiah Merikapudi, Department of Computer Science and Engineering, SJC Institute of Technology, Chickballapur, India (affiliated to Visvesvaraya Technological University, Belagavi).

SpectraFuse-v2 is a face-forgery detector built on a **frozen CLIP ViT-L/14** encoder (OpenAI weights, loaded with OpenCLIP). It has two light heads:

* a **layer-token attention head** over the CLS tokens of twelve intermediate blocks (2, 4, …, 24), and
* a **linear head** on the final 768-d CLIP embedding.

The detector averages the two heads' probabilities. Only the heads are trained (0.72 M parameters). Training uses real faces, dataset fakes and three pseudo-fakes synthesized from the real faces:

* **SBI**: self-blended images.
* **SAS**: spectral artifact synthesis, which imitates up-sampling.
* **LDR**: decoder-reconstruction pseudo-fakes. Real faces are re-encoded by public autoencoders that are unrelated to the test generators (Kandinsky 2.2 MoVQ, TAEF1). No Stable Diffusion autoencoder is used.

## Main results (frame-level AUC, %)

**Protocol P1.** Training uses DeepFakeFace (DFF) real faces and InsightFace swaps only. Testing is on unseen generators and an unseen dataset.

| Detector | DFF-T2I | DFF-Inpaint | WildDeepfake | Mean (unseen) |
|---|---|---|---|---|
| SpectraFuse-v1 (dual-stream CNN, design history) | 52.7 | 85.1 | 65.4 | 67.7 |
| UnivFD (linear probe on frozen CLIP) | 85.0 | 98.7 | 64.2 | 82.6 |
| **SpectraFuse-v2** (mean ± sd over 6 runs) | **90.6 ± 0.4** | **98.8 ± 0.1** | **75.6 ± 0.9** | **88.3 ± 0.4** |

**Protocol P2 (leave one generator out).** SpectraFuse-v2 reaches a mean of 98.8% on the held-out generators, against 97.8% for UnivFD, the strongest baseline.

All baselines, ablations, robustness, adversarial and cost results are in the manuscript.

## Repository layout

| Path | Contents |
|---|---|
| `spectrafuse/` | Python package: preprocessing, datasets, pseudo-fakes (SBI, SAS) and degradations (`data/`), SpectraFuse-v2, SpectraFuse-v1 and all baselines (`models/`), losses, metrics |
| `configs/` | Training configurations and benchmark definitions: `mgf_bench.yaml` for P1, `mgf_bench_logo_*.yaml` for P2 |
| `train.py`, `evaluate.py` | End-to-end training and evaluation of SpectraFuse-v1 and the baselines (frame/video metrics, bootstrap CIs, robustness suite) |
| `cache_features.py`, `train_head.py` | SpectraFuse-v2. Stage 1 encodes the training stream once with the frozen encoder; stage 2 trains the heads on the cache |
| `attack_eval.py` | White-box FGSM / PGD evaluation |
| `tools/` | Benchmark construction (`make_items.py`, `split_manifests.py`), LDR pseudo-fakes (`make_recon.py`), degradation diagnostic, complexity measurement and other helpers |
| `kaggle/` | The scripts that ran every experiment of the paper on Kaggle (2 × NVIDIA T4) |
| `aggregate.py`, `aggregate_v2.py` | Collect the result files into the numbers reported in the paper |
| `results/` | Per-run result files of every run reported in the paper: JSON metrics, per-sample scores (`*.scores.npz`), test labels, and the embeddings used for the representation analysis |
| `runs/` | Configuration and per-epoch training log of every end-to-end training run |
| `tests/` | CPU smoke tests |

### Contents of `results/`

| Folder | Contents |
|---|---|
| `p1/` | Protocol P1 results for the baselines and SpectraFuse-v1, including robustness and adversarial results |
| `v2/` | SpectraFuse-v2 pilot: all pre-specified head variants |
| `v2_final/` | Final detector: first stream draw, head seeds 0–2 |
| `v2_confirm/` | Independent second stream draw, head seeds 0–2 |
| `v2_pixel/` | Pixel-level evaluation, robustness, attacks and degradation diagnostic |
| `logo/` | Protocol P2 results for the baselines |
| `v2_logo/` | Protocol P2 results for the SpectraFuse-v2 heads |
| `ablation/` | Component ablations of SpectraFuse-v1 (design history) |

## Installation

```bash
pip install -r requirements.txt
python tests/test_smoke.py          # CPU smoke tests
```

The experiments used Python 3.13 on the Kaggle GPU runtime.

## Data

MGF-Bench is built only from openly downloadable data. No request forms are needed.

* **DeepFakeFace**: Hugging Face dataset [`OpenRL/DeepFakeFace`](https://huggingface.co/datasets/OpenRL/DeepFakeFace). It contains real faces and three generators: InsightFace face swap, Stable Diffusion v1.5 text-to-image, and Stable Diffusion inpainting.
* **WildDeepfake**: Hugging Face dataset [`xingjunm/WildDeepfake`](https://huggingface.co/datasets/xingjunm/WildDeepfake), official test split.

Respect the licenses and terms of use of both datasets. This repository contains no images.

## Reproducing the experiments (Kaggle, as in the paper)

1. **Make the code available to Kaggle.** Upload this repository as a private Kaggle dataset. The scripts find the code anywhere under `/kaggle/input`.
2. **Build the data.** Run `kaggle/run_data.py`. It downloads both sources, detects and crops faces with RetinaFace, applies quality control, and writes the MGF-Bench face crops and protocol manifests: P1 train/val/test and the P2 leave-one-generator-out splits.
3. **Train the baselines.**

   ```bash
   python kaggle/run_jobs.py main tf logo
   ```

   See the docstring of `kaggle/run_jobs.py` for groups and single jobs. A finished job is skipped and training resumes from `last.pt`.
4. **Run SpectraFuse-v2.**

   ```bash
   python kaggle/run_v2.py pilot     # P1: decoder reconstructions, stream cache, all pre-specified head variants
   python kaggle/run_v2.py confirm   # P1 with an independent stream draw (seed 1) and 3 head seeds
   python kaggle/run_v2.py final     # final detector: pixel-level evaluation, robustness, attacks, diagnostic
   python kaggle/run_v2.py logo      # P2: leave one generator out, 3 head seeds
   ```

5. **Aggregate the results.**

   ```bash
   python aggregate.py --results results --runs runs --out results_all.json --gpu "NVIDIA Tesla T4"
   python aggregate_v2.py --results results --inout results_all.json
   ```

   Run on the files in `results/` and `runs/`, these two commands reproduce the complete results file behind every results table and figure of the paper. The cost table is measured separately with `complexity.py` and `tools/complexity_v2.py`. This includes the six-run SpectraFuse-v2 means, the DeLong tests, the ablation, P2, robustness, adversarial and embedding statistics.

To run outside Kaggle, set the paths with the environment variables described in `kaggle/common.py` (`SF_INPUT`, `SF_MGF`, `SF_WORK`, `SF_RUNS`). Or call `tools/make_items.py`, `spectrafuse/data/preprocess.py`, `tools/split_manifests.py`, `train.py`, `evaluate.py`, `cache_features.py` and `train_head.py` directly; every script documents its arguments in its docstring.

## Not included

* **Images and videos** of the source datasets. Download them from the sources above.
* **Model weights.** CLIP ViT-L/14, MoVQ and TAEF1 are public. The baseline checkpoints are not included because of their size.
* **Embeddings of the other test runs** (`*.embed.npz`, about 300 MB). Only the two embedding sets used in the paper are included: SpectraFuse-v1 and the SpectraFuse-v2 layer head. The others are available from the corresponding author on request.

## Citation

The citation will be added after publication.

## License

MIT (see `LICENSE`).
