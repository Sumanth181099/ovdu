# Open Vocabulary Domain Unlearning

## Abstract

Vision-Language Models (VLMs) exhibit remarkable zero-shot generalization, yet they often encode unwanted or hazardous stylistic domains such as idealized textbook diagrams in medical AI or cartoon vehicles in autonomous driving. Approximate Domain Unlearning (ADU) aims to selectively erase a model’s recognition of a target visual domain while preserving accuracy on the remaining domains. However, existing ADU methods operate under a flawed closed-vocabulary assumption: they evaluate unlearning solely on the specific object classes seen during the unlearning fine-tuning phase. Consequently, these methods do not unlearn the domain itself; they merely overfit to seen class-domain pairs, leaving the domain easily recognizable for unseen classes and providing a false sense of removal. We argue that true domain erasure must be class-agnostic. To address this, we formalize Open-Vocabulary Domain Unlearning (OVDU), a rigorous protocol that requires domain forgetting to transfer to held-out classes in a few-shot setup. To solve the OVDU challenge, we propose a surgical parameter-editing framework. First, a Fisher Information mask restricts updates to parameters with greater empirical sensitivity to the forget domain than to the retain domains, helping limit interference with zero-shot generalization. Second, our Targeted Manifold Scattering (TMS) objective uses preference-based mining to locally scatter the forget domain’s stylistic geometry. Evaluated across PACS, OfficeHome, and DomainNet, our method vastly improves open-vocabulary generalization over existing baselines. Crucially, it delivers exceptional sample efficiency, outperforming peak 8-shot baseline results with only 4 shots.

## Methodology

![Figure 1. Targeted Manifold Scattering uses a Fisher-masked image encoder, same-class retention, and hard-mined cross-class confusion.](OVDU/assets/tms-methodology.png)

*Overview of Targeted Manifold Scattering.*

## Citation

```bibtex
@article{udupa2026open,
  title={Open Vocabulary Domain Unlearning},
  author={Udupa, Sumanth and Harandi, Mehrtash and Luo, Yadan and Baktashmotlagh, Mahsa},
  journal={arXiv preprint arXiv:2609.31356},
  year={2026}
}
```
