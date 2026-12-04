"""Mini-DomainNet split loading and few-shot support sampling."""
from functools import partial
from pathlib import Path

from .data_loading import ImagePathDataset

DOMAINS = ("clipart", "painting", "real", "sketch")


def read_split(domain, split):
    manifest = Path(__file__).resolve().parent / "splits_mini" / f"{domain}_{split}.txt"
    samples = []
    for line in manifest.read_text().splitlines():
        if line.strip():
            path, label = line.split()
            samples.append((path, int(label)))
    return samples


def class_names(train):
    names = {label: path.split("/")[1].replace("_", " ")
             for path, label in train["clipart"]}
    if set(names) != set(range(126)):
        raise ValueError("Expected the Mini-DomainNet manifests with 126 class IDs.")
    return [names[label] for label in range(126)]


def load(args):
    train = {domain: read_split(domain, "train") for domain in DOMAINS}
    test = {domain: read_split(domain, "test") for domain in DOMAINS}
    return train, test, class_names(train), partial(ImagePathDataset, args.data_root)
