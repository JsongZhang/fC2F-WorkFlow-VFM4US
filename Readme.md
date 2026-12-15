
<h1>
  <img src="assets/probe.png" width="50" style="vertical-align: left; margin-right: 0px;"> SonoFound: A workflow-aligned foundation model for reducing operator variability in ultrasound acquisition and interpretation
</h1>

*Jiansong Zhang†, Yongjian Chen†, Shunlan Liu†, Yanli Wang, Jie Wang, Yongji Wu, Guisong Liu, Xiaoling Luo, Bingtian Dong, Huiping Lyu, Ying Zhang, Yongxiang He, Jian Lin, Xiuming Wu, Yaning Han, Guorong Lyu\*, and Linlin Shen\**

† Equal contribution.  
\* Corresponding authors.

[![Project Page](https://img.shields.io/badge/Project-SonoFound-blue)](https://sonofound.github.io/)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-red)](https://pytorch.org/)
[![Parameters](https://img.shields.io/badge/Parameters-11.9M-green)](#pretrained-weights)

## 🔍 Overview

Access to ultrasound does not necessarily translate into access to ultrasound expertise.

This repository contains the official implementation of **SonoFound**, a lightweight ultrasound foundation model that aligns representation learning with the coarse-to-fine structure of clinical ultrasound workflows.

Unlike conventional pretraining on unstructured image collections, SonoFound progressively learns from broad organ-level anatomical context to fine-grained standard-plane and diagnostic representations through a two-stage self-supervised data curriculum.

With a compact **11.9-million-parameter encoder**, SonoFound is designed to support transferable ultrasound representations and efficient real-time clinical assistance across both image acquisition and interpretation.

### Key Highlights

- **Workflow-aligned pretraining:** A clinically inspired coarse-to-fine data curriculum implemented through self-supervised learning.
- **Large-scale ultrasound representation learning:** Two complementary datasets comprising over 510,000 ultrasound images.
- **Broad downstream transfer:** Evaluation across 12 benchmarks covering classification, segmentation, and ultrasound image enhancement.
- **Lightweight architecture:** A compact ResNet-18 encoder designed for efficient inference.
- **Multicentre clinical evaluation:** Evaluation of AI-assisted ultrasound acquisition and interpretation across operators with different levels of clinical experience.

---

## 📊 Framework Overview

![SonoFound Pipeline](./assets/vfm4us_pipeline.jpg)

SonoFound follows a two-stage pretraining strategy inspired by the clinical progression from global anatomical localization to fine-grained diagnostic views:

1. **Coarse-grained pretraining:** Establish organ-level anatomical and spatial representations using the Coarse Ultrasound Dataset (CUD).
2. **Fine-grained pretraining:** Refine the learned representations using the Fine Ultrasound Dataset (FUD), which contains clinically defined standard-plane and diagnostic categories.

The resulting encoder can be adapted to heterogeneous downstream ultrasound tasks and integrated into AI-assisted clinical workflows.

The curriculum operates on structured image collections rather than individual patient scanning trajectories.

---

## 🏥 Clinical Evaluation

Beyond computational benchmarks, SonoFound was evaluated in two complementary multicentre clinical studies addressing different stages of the ultrasound workflow.

### Real-time Liver Ultrasound Acquisition

A prospective multicentre randomized crossover study involving **300 participants and 42 operators across three clinical centres** evaluated SonoFound-assisted acquisition of 13 predefined liver ultrasound standard planes.

- Improvement in qualified standard-plane acquisition: **20.7 percentage points**.
- Reduction in examination duration: **3.1 minutes**.
- Reduced between-operator variability, with larger improvements among less-experienced operators.

### Fine-grained Thyroid Ultrasound Interpretation

An independent multicentre crossover reader study involving **632 pathology-confirmed thyroid nodules and 32 readers across four clinical centres** evaluated SonoFound-assisted interpretation of ACR TI-RADS features.

- Improved fine-grained feature interpretation across all 32 readers.
- Overall improvement in five-feature exact-match accuracy: **28.8 percentage points**.
- Reduction in the performance gap between newly graduated and intermediate readers from **19.1 to 3.6 percentage points**.

These studies evaluate acquisition quality and feature-level interpretation performance rather than downstream patient health outcomes.

---

## 🚀 Getting Started with Pretraining

### 1. Environment Setup

```bash
conda create -n vfm4us python=3.10
conda activate vfm4us
pip install -r requirements.txt
```

### 2. Start Pretraining

```bash
python ./Pretraining/US-SSL/adv_main.py
```

- The configuration file specifies the encoder, pretraining objective, augmentation strategy, loss weights, and learning-rate scheduler.
- SonoFound follows sequential coarse-to-fine self-supervised pretraining.
- Pretraining logs and checkpoints are saved in `logs/`.

Some repository directories and checkpoint filenames retain the original VFM4US naming convention for compatibility.

---

## 📚 Pretraining Datasets

SonoFound was developed using two complementary ultrasound datasets organized according to clinical anatomical granularity.

| Dataset | Description | Categories | Total Images | Pretraining | Held-out Evaluation |
|---|---|---:|---:|---:|---:|
| CUD | Coarse Ultrasound Dataset | 15 | 389,885 | 328,468 | 61,417 |
| FUD | Fine Ultrasound Dataset | 28 | 120,354 | 105,309 | 15,045 |
| **Total** | | | **510,239** | **433,777** | **76,462** |

### Dataset Organization

```text
US-510K/
├── coarse/
└── fine/
```

- **CUD:** Organ-level ultrasound images derived from [RadImageNet](https://www.radimagenet.com/).
- **FUD:** A curated multicentre ultrasound dataset containing fine-grained standard-plane and diagnostic categories.

The held-out evaluation subsets were not used for self-supervised encoder pretraining.

### Data Availability

The coarse-level dataset is derived from RadImageNet and is available subject to its original access conditions.

Individual-level clinical images from FUD are not publicly released owing to institutional ethics and data-governance restrictions. De-identified data may be made available to qualified researchers upon reasonable request, subject to institutional review, data-use agreements, and approval from the participating clinical centres.

---

## 🎯 Downstream Tasks

SonoFound is evaluated across **12 downstream benchmarks constructed from seven publicly available ultrasound datasets**, covering three complementary task families.

| Task | Folder | Benchmarks |
|---|---|---|
| Classification | `./Downstream/Classification/` | Breast-3, Fetal-8 |
| Segmentation | `./Downstream/Segmentation/` | Thyroid, Breast, Colon, Fetal Abdomen, Neck Nerve |
| Ultrasound Image Enhancement | `./Downstream/Generation/` | Thyroid, Carotid, Liver, Kidney, Breast |

The original `Generation` directory name is retained for compatibility with the existing implementation.

### Public Downstream Datasets

| Dataset | Application | Access |
|---|---|---|
| BUSI | Breast classification and segmentation | [Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) |
| FetalBrainUS | Fine-grained fetal ultrasound classification | [Dataset](https://zenodo.org/records/3904280) |
| TN3K | Thyroid nodule segmentation | [Dataset](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation) |
| C-TRUS | Colon segmentation | [Dataset](https://github.com/wwu-mmll/c-trus) |
| FetusUS | Fetal abdominal structure segmentation | [Dataset](https://data.mendeley.com/datasets/4gcpm9dsc3/1) |
| NerveUS | Brachial plexus segmentation | [Dataset](https://www.kaggle.com/competitions/ultrasound-nerve-segmentation) |
| USenhance | Multi-organ ultrasound image enhancement | [Dataset](https://zenodo.org/records/7841250) |

For task-specific data preparation, training, and evaluation instructions, please refer to the README files in the corresponding downstream directories.

---

## 🧠 Pretrained Weights

The following pretrained checkpoints are available for downstream adaptation and representation evaluation.

| Model | Checkpoints | Description |
|---|---|---|
| **SonoFound (ResNet-18)** | [Download](https://drive.google.com/drive/folders/1owCttbnll0-ZjNrG45d3bejOHww0k4js?usp=sharing) | Coarse-grained, fine-grained, and coarse-to-fine pretrained checkpoints |
| MAE | [Download](https://drive.google.com/drive/folders/1qDbgX7eVSqREpCIRgaw1-RhMYa2Lz7D0?usp=sharing) | Comparative pretraining checkpoints |
| DINOv2 | [Download](https://drive.google.com/drive/folders/1voAal8qmRj7gN2Js89hOxv2E6HZftr_p?usp=sharing) | Comparative pretraining checkpoints |

Some checkpoint folders retain their legacy VFM4US identifiers.

### Loading SonoFound Pretrained Weights

```python
checkpoint = torch.load(args.pretrained, map_location="cpu")
state_dict = checkpoint.get('state_dict', checkpoint)

new_state_dict = {}
linear_keyword = 'fc'

for k in list(state_dict.keys()):
    if k.startswith('module.base_encoder') and not k.startswith(
        f'module.base_encoder.{linear_keyword}'
    ):
        new_key = k.replace('module.base_encoder.', '')
        new_state_dict[new_key] = state_dict[k]

net.encoder.load_state_dict(new_state_dict, strict=False)
```

The pretrained encoder can be integrated into task-specific architectures for classification, segmentation, and ultrasound image enhancement.

---

## 🧪 Evaluation Protocol

SonoFound is evaluated through complementary experiments designed to assess representation quality, downstream transfer, data efficiency, and clinical utility.

### Representation Learning

Frozen-encoder linear probing is used to assess coarse-grained and fine-grained representation quality on held-out ultrasound data.

Alternative pretraining curricula include:

- Coarse-only pretraining
- Fine-only pretraining
- Joint mixed pretraining
- Reverse fine-to-coarse pretraining
- Workflow-aligned coarse-to-fine pretraining

### Downstream Transfer

Downstream experiments adapt the pretrained encoder jointly with task-specific prediction heads.

| Task | Adaptation Architecture | Evaluation Metric |
|---|---|---|
| Classification | Fully connected prediction head | Accuracy |
| Segmentation | U-Net-style upsampling decoder | Dice similarity coefficient (DSC) |
| Ultrasound Image Enhancement | StyleGAN-inspired encoder-decoder | Structural similarity index (SSIM) |

Identical benchmark partitions are used across competing foundation models.

### Label-efficient Learning

The transferability of SonoFound is further evaluated under limited supervision using predefined fractions of labelled training data, while maintaining the corresponding validation and test sets.

For detailed quantitative results and comparisons, please refer to the accompanying manuscript.

---

## 🌐 Project Page

For additional information, please visit:

**[SonoFound Project Page](https://sonofound.github.io/)**

---

## ⚠️ Intended Use

SonoFound is a research model intended for ultrasound representation learning and investigation of AI-assisted clinical workflows.

The released implementation is intended for research purposes and is not a substitute for professional medical judgment or independently validated clinical diagnostic systems.

---

## 🧾 Citation

If you find SonoFound useful in your research, please cite:

```bibtex
@unpublished{zhang2026sonofound,
  title   = {A workflow-aligned foundation model for reducing
             operator variability in ultrasound acquisition
             and interpretation},
  author  = {Zhang, Jiansong and Chen, Yongjian and Liu, Shunlan
             and Wang, Yanli and Wang, Jie and Wu, Yongji
             and Liu, Guisong and Luo, Xiaoling and Dong, Bingtian
             and Lyu, Huiping and Zhang, Ying and He, Yongxiang
             and Lin, Jian and Wu, Xiuming and Han, Yaning
             and Lyu, Guorong and Shen, Linlin},
  year    = {2026},
  note    = {Manuscript under review}
}
```

---

## 📬 Contact

For research inquiries, please contact the corresponding authors:

- Guorong Lyu: lgr-feus@sina.com
- Linlin Shen: llshen@szu.edu.cn
