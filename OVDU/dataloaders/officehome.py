"""OfficeHomeDG from domain-specific train and val ImageFolder trees."""
from functools import partial

from torchvision.datasets import ImageFolder

from .data_loading import ImagePathDataset

DOMAINS = ("art", "clipart", "product", "real_world")


def load(args):
    root = args.data_root.resolve()
    train, validation = {}, {}
    classes = None
    for domain in DOMAINS:
        for split, splits in (("train", train), ("val", validation)):
            dataset = ImageFolder(root / domain / split)
            if classes is None:
                classes = dataset.classes
            if dataset.classes != classes:
                raise ValueError(f"Class folders in {domain}/{split} differ from art/train.")
            splits[domain] = dataset.samples

    names = [name.replace("_", " ") for name in classes]
    return train, validation, names, partial(ImagePathDataset, root)
