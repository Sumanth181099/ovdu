"""Train and evaluate TMS on DomainNet, PACS, and OfficeHome with one forget domain per run."""
import argparse
import json
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F

from dataloaders import domainnet, officehome, pacs
from dataloaders.data_loading import build_support, make_loader
from evaluation import _config_metrics, predict
from TMS.tms import train

DATASETS = {"domainnet": domainnet, "pacs": pacs, "officehome": officehome}
DEFAULT_MODEL = "ViT-B-16-quickgelu"
PRETRAINED = {
    DEFAULT_MODEL: "openai",
    "ViT-L-14-quickgelu": "openai",
    "MobileCLIP2-B": "dfndr2b",
}

FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="domainnet")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--model", choices=PRETRAINED, default=DEFAULT_MODEL)
    parser.add_argument("--dataset-cache-dir", help="Hugging Face cache directory for PACS")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--forget-domain",
                        help="Domain to forget (defaults to the first domain of the dataset)")
    parser.add_argument("--class-fraction", type=float, nargs="+", choices=FRACTIONS,
                        default=[0.25])
    parser.add_argument("--shots", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--fisher-threshold", type=float)
    parser.add_argument("--ce-only", action="store_true",
                        help="Train with signed cross-entropy and Fisher masking only")
    parser.add_argument("--class-seed", type=int, default=0,
                        help="Seed for selecting seen and held-out classes")
    parser.add_argument("--seed", type=int, default=0, help="PyTorch seed for loader order")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--cache-dir")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a saved model state dict")
    args = parser.parse_args()
    domains = DATASETS[args.dataset].DOMAINS
    args.forget_domain = args.forget_domain or domains[0]
    if args.forget_domain not in domains:
        parser.error(f"--forget-domain for {args.dataset} must be one of {', '.join(domains)}.")
    if args.dataset != "pacs" and args.data_root is None:
        parser.error(f"--data-root is required for {args.dataset}.")
    if min(args.shots, args.epochs, args.batch_size) < 1 or args.num_workers < 0:
        parser.error("Shots, epochs and batch size must be positive. Workers must be nonnegative.")
    if len(set(args.class_fraction)) != len(args.class_fraction):
        parser.error("Class fractions must be unique.")
    if args.checkpoint and len(args.class_fraction) != 1:
        parser.error("Specify the single class fraction used to train the checkpoint.")
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    return args


def default_threshold(args, fraction):
    domain = args.forget_domain
    if args.dataset == "pacs":
        return 0.15 if domain == "photo" else 0.3
    if args.dataset == "officehome":
        return 0.15 if domain == "real_world" else 0.3
    if fraction == 0.25:
        return 0.3
    if args.model == "ViT-L-14-quickgelu":
        return 0.15 if domain == "real" else 0.3
    return 0.3 if domain == "real" else 0.5


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    forget_domain = args.forget_domain
    benchmark = DATASETS[args.dataset]
    retain_domains = [domain for domain in benchmark.DOMAINS if domain != forget_domain]
    train_splits, test_splits, names, dataset_factory = benchmark.load(args)
    pretrained = PRETRAINED[args.model]

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=pretrained, cache_dir=args.cache_dir,
    )
    model = model.to(args.device).eval()
    model.requires_grad_(False)
    model.visual.requires_grad_(True)

    tokenizer = open_clip.get_tokenizer(args.model)
    with torch.no_grad():
        tokens = tokenizer([f"a photo of {name}" for name in names]).to(args.device)
        text_features = F.normalize(model.encode_text(tokens), dim=-1)
    test_loaders = {domain: make_loader(args, dataset_factory, samples, preprocess)
                    for domain, samples in test_splits.items()}
    baseline = predict(model, test_loaders, text_features, args.device)
    initial_visual = {name: tensor.detach().cpu().clone()
                      for name, tensor in model.visual.state_dict().items()}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    method = "ce_only" if args.ce_only else "tms"
    fixed_threshold = args.fisher_threshold
    for fraction in args.class_fraction:
        args.fisher_threshold = (fixed_threshold if fixed_threshold is not None
                                 else default_threshold(args, fraction))
        output = args.output_dir / forget_domain / f"{method}_n{args.shots}_cf{fraction:g}"
        output.mkdir(parents=True, exist_ok=True)
        forget, retain, seen, heldout = build_support(
            train_splits, forget_domain, retain_domains, args.shots, fraction,
            class_seed=args.class_seed,
        )
        print(f"Forget {forget_domain}, class fraction {fraction:g}, "
              f"{len(seen)} seen and {len(heldout)} held out")
        training = {}
        if args.checkpoint:
            model.load_state_dict(torch.load(args.checkpoint, map_location="cpu",
                                             weights_only=True))
        else:
            model.visual.load_state_dict(initial_visual)
            forget_loader = make_loader(args, dataset_factory, forget, preprocess, shuffle=True)
            retain_loader = make_loader(args, dataset_factory, retain, preprocess, shuffle=True)
            history, alpha_r, alpha_f = train(
                model, forget_loader, retain_loader, text_features, args, args.device,
            )
            training = dict(train=history, alpha_retain=alpha_r, alpha_forget=alpha_f)
            torch.save(model.state_dict(), output / f"{method}_unlearned.pt")

        predictions = predict(model, test_loaders, text_features, args.device)
        metrics = _config_metrics(predictions, baseline, [forget_domain],
                                  retain_domains, seen, heldout)
        result = dict(class_fraction=fraction, forget_domains=[forget_domain],
                      retain_domains=retain_domains, n_seen=len(seen),
                      n_heldout=len(heldout), **metrics)
        results.append(result)
        save_json(output / "metrics.json", {
            "args": {**vars(args), "class_fraction": fraction},
            "method": method,
            "model": args.model,
            "pretrained": pretrained,
            "seen_classes": seen,
            "heldout_classes": heldout,
            "n_forget_support": len(forget),
            "n_retain_support": len(retain),
            **training,
            **result,
        })
    summary = args.output_dir / forget_domain / f"{method}_retain_seen_unseen_eval_n{args.shots}.json"
    save_json(summary, {"dataset": args.dataset, "model": args.model,
                        "method": method, "configs": results})


if __name__ == "__main__":
    main()
