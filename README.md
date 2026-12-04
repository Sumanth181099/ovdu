# Open Vocabulary Domain Unlearning

Train and evaluate Targeted Manifold Scattering (TMS) with one forget domain per run. The same trainer supports Mini-DomainNet, PACS, and OfficeHome.

[Paper on arXiv](https://arxiv.org/abs/2609.31356)

## Abstract

Vision-Language Models (VLMs) exhibit remarkable zero-shot generalization, yet they often encode unwanted or hazardous stylistic domains such as idealized textbook diagrams in medical AI or cartoon vehicles in autonomous driving. Approximate Domain Unlearning (ADU) aims to selectively erase a model’s recognition of a target visual domain while preserving accuracy on the remaining domains. However, existing ADU methods operate under a flawed closed-vocabulary assumption: they evaluate unlearning solely on the specific object classes seen during the unlearning fine-tuning phase. Consequently, these methods do not unlearn the domain itself; they merely overfit to seen class-domain pairs, leaving the domain easily recognizable for unseen classes and providing a false sense of removal. We argue that true domain erasure must be class-agnostic. To address this, we formalize Open-Vocabulary Domain Unlearning (OVDU), a rigorous protocol that requires domain forgetting to transfer to held-out classes in a few-shot setup. To solve the OVDU challenge, we propose a surgical parameter-editing framework. First, a Fisher Information mask restricts updates to parameters with greater empirical sensitivity to the forget domain than to the retain domains, helping limit interference with zero-shot generalization. Second, our Targeted Manifold Scattering (TMS) objective uses preference-based mining to locally scatter the forget domain’s stylistic geometry. Evaluated across PACS, OfficeHome, and DomainNet, our method vastly improves open-vocabulary generalization over existing baselines. Crucially, it delivers exceptional sample efficiency, outperforming peak 8-shot baseline results with only 4 shots.

## Methodology

![Figure 1. Targeted Manifold Scattering uses a Fisher-masked image encoder, same-class retention, and hard-mined cross-class confusion.](OVDU/assets/tms-methodology.png)

*Figure 1 from the paper. Overview of Targeted Manifold Scattering.*

## Install

Use Python 3.10 or later and run `python -m pip install -r OVDU/requirements.txt` to get all the required dependencies.

## Run a dataset sweep

Each launcher trains a separate model for every forget domain and class fraction in the sweep. Arguments after the output directory override the launcher defaults.

| Dataset | Data setup | Command |
| --- | --- | --- |
| Mini-DomainNet | Put the `clipart/`, `painting/`, `real/`, and `sketch/` image trees under the dataset root. The split manifests are bundled. | `bash OVDU/scripts/run_domainnet.sh /path/to/domainnet OVDU/runs/domainnet` |
| PACS | The loader downloads `flwrlabs/pacs` from Hugging Face and makes a stratified train/test split by class and domain. | `bash OVDU/scripts/run_pacs.sh OVDU/runs/pacs` |
| OfficeHome | Use the OfficeHomeDG layout `ROOT/DOMAIN/{train,val}/CLASS/IMAGE`, with domains `art`, `clipart`, `product`, and `real_world`. | `bash OVDU/scripts/run_officehome.sh /path/to/office_home_dg OVDU/runs/officehome` |

The dataset adapters in [`domainnet.py`](OVDU/dataloaders/domainnet.py), [`pacs.py`](OVDU/dataloaders/pacs.py), and [`officehome.py`](OVDU/dataloaders/officehome.py) provide the domain splits, class names, and dataset constructor. They share the support sampler and batching code in [`data_loading.py`](OVDU/dataloaders/data_loading.py). All three use the selected backbone's OpenCLIP image transform.

See [the open-vocabulary split](OVDU/dataloaders/open_vocab_splits.example.yaml) for the Mini-DomainNet and OfficeHome class lists.

## Fisher threshold

CLIP pretraining is largely based on natural imagery, so forgetting the Real domain can require a lower Fisher threshold. With fewer seen classes, lowering the threshold across domains can also improve forgetting by allowing more parameters to update. We lower it conservatively because broader updates can reduce zero-shot accuracy on the retained domains. The default thresholds balance forgetting with preservation of zero-shot generalization. For stronger backbones like ViT-L-14 and MobileCLIP2-B, higher fisher thresholds works well.

## Select a backbone

The launchers default to `ViT-B-16-quickgelu`. Pass `--model ViT-L-14-quickgelu` or `--model MobileCLIP2-B` to any launcher. The ViT models use OpenAI weights, and MobileCLIP2-B uses the `dfndr2b` weights.

```bash
bash OVDU/scripts/run_domainnet.sh /path/to/domainnet OVDU/runs/domainnet-vit-l --model ViT-L-14-quickgelu
bash OVDU/scripts/run_officehome.sh /path/to/office_home_dg OVDU/runs/officehome-mobile --model MobileCLIP2-B
```

## Run one configuration

```bash
python OVDU/preference_unlearning.py --dataset officehome --forget-domain clipart \
    --class-fraction 0.5 --output-dir OVDU/runs/officehome-clipart
```

A TMS run writes `metrics.json` and `tms_unlearned.pt` under `OUTPUT_DIR/DOMAIN/tms_nSHOTS_cfFRACTION/`. Its epoch logs report `L_tms`. The `--ce-only` ablation uses the `ce_only` prefix for its directories and artifacts. Use a separate output directory for each dataset and backbone. To evaluate an existing model, pass `--checkpoint PATH` along with the dataset, backbone, forget domain, and class fraction used to train it. Run `python OVDU/preference_unlearning.py --help` for all options.

## Citation

```bibtex
@article{udupa2026open,
  title={Open Vocabulary Domain Unlearning},
  author={Udupa, Sumanth and Harandi, Mehrtash and Luo, Yadan and Baktashmotlagh, Mahsa},
  journal={arXiv preprint arXiv:2609.31356},
  year={2026}
}
```
