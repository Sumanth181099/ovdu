"""Shared sampling and image batching for the domain benchmarks."""
import random
from collections import defaultdict

from PIL import Image
from torch.utils.data import DataLoader, Dataset


class ImagePathDataset(Dataset):
    def __init__(self, root, samples, transform):
        self.root = root
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(self.root / path) as image:
            return self.transform(image.convert("RGB")), label


def sample_domains(train, domains, shots):
    rng = random.Random(42)
    samples = []
    for domain in domains:
        by_class = defaultdict(list)
        for path, label in train[domain]:
            by_class[label].append((path, label))
        for group in by_class.values():
            rng.shuffle(group)
            samples.extend(group[:shots])
    return samples


def build_support(train, forget_domain, retain_domains, shots, fraction, class_seed=0):
    forget = sample_domains(train, [forget_domain], shots)
    retain = sample_domains(train, retain_domains, shots)
    classes = sorted({label for _, label in forget})
    random.Random(class_seed).shuffle(classes)
    n_seen = max(1, round(len(classes) * fraction))
    seen = set(classes[:n_seen])
    heldout = set(classes[n_seen:])
    if heldout:
        forget = [sample for sample in forget if sample[1] in seen]
        retain = [sample for sample in retain if sample[1] in seen]
    return forget, retain, sorted(seen), sorted(heldout)


def make_loader(args, dataset_factory, samples, preprocess, shuffle=False):
    dataset = dataset_factory(samples, preprocess)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.num_workers, pin_memory=True)
