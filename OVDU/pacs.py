"""PACS via the Hugging Face dataset with a stratified train/test split."""
import random
from collections import defaultdict
from functools import partial

from torch.utils.data import Dataset

DOMAINS = ("art_painting", "cartoon", "photo", "sketch")
CLASS_NAMES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]


class PACSDataset(Dataset):
    def __init__(self, images, samples, transform):
        self.images = images
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row, label = self.samples[index]
        image = self.images[row]["image"].convert("RGB")
        return self.transform(image), label


def split_samples(labels, domains):
    buckets = defaultdict(list)
    for row, (label, domain) in enumerate(zip(labels, domains)):
        buckets[int(label), domain].append(row)

    rng = random.Random(42)
    train_rows, test_rows = [], []
    for key in sorted(buckets):
        rows = buckets[key]
        rng.shuffle(rows)
        n_test = round(0.2 * len(rows))
        test_rows.extend(rows[:n_test])
        train_rows.extend(rows[n_test:])

    def group_by_domain(rows):
        splits = {domain: [] for domain in DOMAINS}
        for row in sorted(rows):
            splits[domains[row]].append((row, int(labels[row])))
        return splits

    return group_by_domain(train_rows), group_by_domain(test_rows)


def load(args):
    from datasets import load_dataset

    data = load_dataset("flwrlabs/pacs", split="train", cache_dir=args.dataset_cache_dir)
    metadata = data.select_columns(["label", "domain"])
    train, test = split_samples(list(metadata["label"]), list(metadata["domain"]))
    return train, test, CLASS_NAMES, partial(PACSDataset, data.select_columns(["image"]))
