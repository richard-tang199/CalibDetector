<h1 align="center">Calibdetector</h1>
<h2 align="center">🔍 Calibrating Foundation Models for Training-Free Time Series Anomaly Detection</h2>

## Table of Contents

- [🏄 Overall Framework](#overview)
- [📄 Main Results](#main-results)
- [⚙️ Setup](#setup)
- [🗄️ Prepare Datasets](#prepare-datasets)
- [🤖 Prepare Foundation Models](#prepare-foundation-models)
- [🔁 Reproduce the Main Results](#reproduce-the-main-results)
- [🔁 Reproduce the Baseline Results](#reproduce-the-baseline-results)
- [🔁 Reproduce the Ablation Study Results](#reproduce-the-ablation-study-results)

<hr>

<h2 id="overview">🏄 Overall Framework</h2>

<p align="center">
  <img src="info/framework.png" alt="The overall framework of CalibDetector" width="1000">
</p>

<h2 id="main-results">📄 Main Results</h2>

<p align="center">
  <img src="info/main_result.png" alt="Main experimental results on the KDD21 and TSB-AD benchmarks" width="1000">
</p>

<hr>

<h2 id="setup">⚙️ Setup</h2>

Installation

```shell
conda create -n CalibDetector python=3.11
conda activate CalibDetector
pip install -r requirements.txt
```

<h2 id="prepare-datasets">🗄️ Prepare Datasets</h2>

Download the datasets from [Google Drive](https://drive.google.com/drive/folders/19qs6owrfgd4kGK75mQHBhI3SwfQ7B12F?usp=drive_link). Extract the downloaded files into the `data` directory in the project root and organize them as follows:

```text
data/
├── UCR/
└── TSB_AD/
```

<h2 id="prepare-foundation-models">🤖 Prepare Foundation Models</h2>

Download the required foundation models from Hugging Face:

- [MOMENT-1-large](https://huggingface.co/AutonLab/MOMENT-1-large)
- [TiRex](https://huggingface.co/NX-AI/TiRex)
- [Chronos-2](https://huggingface.co/amazon/chronos-2)
- [PatchTST-FM](https://huggingface.co/ibm-research/patchtst-fm-r1)

After downloading the models, update the default values of `--moment_checkpoint_path`, `--tirex_checkpoint_path`, `--chronos_checkpoint_path`, and `--patchtst_fm_checkpoint_path` in `meta_detection.py` to match their local checkpoint directories.

<hr>

<h2 id="reproduce-the-main-results">🔁 Reproduce the Main Results</h2>

1. Generate the synthetic training data:

```shell
python ./data/generated_series_new.py generate --n_samples 6000
```

2. Run the main experiments:

```shell
sh runners/run_meta.sh
```

Follow the instructions in `runners/run_meta.sh` to change the backbone. The default backbone is MOMENT.

<h2 id="reproduce-the-baseline-results">🔁 Reproduce the Baseline Results</h2>

### Data Mining Baselines

```shell
sh runners/run_baseline_dm.sh
```

### Other Deep Learning Baselines

```shell
sh runners/run_train_deep_detection.sh
```

### Foundation Model Baselines

After downloading the models, update the corresponding checkpoint paths to match the local model directories before running the foundation model baselines.

```shell
sh runners/run_all_pretrain.sh
```

<h2 id="reproduce-the-ablation-study-results">🔁 Reproduce the Ablation Study Results</h2>

Run each ablation study separately:

```shell
sh runners/run_ablation_patching.sh
sh runners/run_ablation_protofrac.sh
sh runners/run_ablation_sampling.sh
sh runners/run_ablation_composer.sh
```
