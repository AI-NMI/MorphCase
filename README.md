# MorphCase

Train and test the MorphCase few-shot classifier on frozen CONCH v1.5 WSI features. The implementation covers morphology-guided regional evidence, bidirectional per-reference matching, hospital-balanced pooling, episodic fitting, and case-level readout.

## Environment

Use Python 3.10. Install the pinned dependencies in a virtual environment.

~~~sh
python -m venv .venv
python -m pip install -r requirements.txt
~~~

Activate the virtual environment before installing. The original training environment used PyTorch 2.5.1 with CUDA 12.1. Use the corresponding PyTorch build for GPU runs and pass --device cuda:0. The default device is CPU.

## Inputs

Provide your own frozen feature exports and patient-level splits. Each slide NPZ contains:

- features, an [N, 768] matrix of native CONCH v1.5 patch embeddings
- coords, an [N, 2] array of matching level-0 patch coordinates in input grid order
- stride, the scalar level-0 patch grid stride

The encoding NPZ contains projection [768, D], texts [P, D], and integer class_index [P] mapping each positive morphology criterion to a diagnosis. Class IDs are consecutive and start at zero. Text vectors and projection must come from the matching frozen contrastive encoder.

Support and query manifests are JSON arrays of objects with a unique case_id and a nonempty slides list of NPZ paths relative to the manifest. For support, give each case one slide, an integer label, and a site identifier. Supply the same number of cases per diagnosis. A query can include multiple slides. Give each query an integer label to compute metrics, or omit all query labels to run inference only.

## Train and test

~~~sh
python -m morphcase train --encoding inputs/encoding.npz --support inputs/support.json --checkpoint runs/model.pt
python -m morphcase test --encoding inputs/encoding.npz --support inputs/support.json --checkpoint runs/model.pt --query inputs/test.json --output runs/predictions.json
~~~

Use disjoint cases and preserve the support order between fitting and testing. Support grouped by source hospital is the default. For the single-pool protocol, train with --pooling pooled. One-shot training uses zero updates. The default at higher budgets is 200 updates. For source-side selection among 50, 200, and 600 updates, pass the fitting split with --support, the source-only selection split with --selection, and the full source support set with --refit-support. Use that full support set during testing.

Predictions and optional accuracy, macro-F1, and ROC-AUC are written to the specified local output. This repository starts at frozen features. It contains neither WSI feature extraction weights nor original cohort manifests, benchmarks, or results.
