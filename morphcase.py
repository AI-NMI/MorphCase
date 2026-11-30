"""Train and test MorphCase on user-supplied frozen CONCH v1.5 features."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from morphcase_core import compile_bag, extract_evidence, group_indices, infer, train


class Dataset:
    def __init__(self, encoding, device):
        self.device = torch.device(device)
        with np.load(encoding, allow_pickle=False) as arrays:
            self.projection = torch.as_tensor(arrays["projection"], dtype=torch.float32, device=self.device)
            text = torch.as_tensor(arrays["texts"], dtype=torch.float32, device=self.device)
            indices = arrays["class_index"]
        if (self.projection.ndim != 2 or self.projection.shape[0] != 768
                or text.ndim != 2 or text.shape[1] != self.projection.shape[1]
                or indices.shape != (len(text),) or indices.dtype.kind not in "iu"):
            raise ValueError("Expected projection [768, D], texts [P, D], and integer class_index [P].")
        classes = np.unique(indices)
        if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError("Class IDs must be consecutive integers starting from zero.")
        self.texts = F.normalize(text, dim=-1)
        self.program = [
            {"branches": [{"positive": np.flatnonzero(indices == label).tolist()}]}
            for label in classes
        ]
        self.scopes = ["focal"] * len(text)

    def slide(self, path):
        with np.load(path, allow_pickle=False) as arrays:
            features = torch.as_tensor(arrays["features"], dtype=torch.float32, device=self.device)
            coords = torch.as_tensor(arrays["coords"], device=self.device)
            stride = float(arrays["stride"].item())
        if features.ndim != 2 or features.shape[1] != 768:
            raise ValueError(f"Expected 768-dimensional frozen features in {path}")
        bag = extract_evidence(features, coords, stride, self.projection, self.texts)
        return compile_bag(bag, self.program, self.scopes)

    def stack(self, slides):
        rows = [self.slide(path) for path in slides]
        return {name: torch.stack([row[name] for row in rows]).to(self.device) for name in rows[0]}

    def support(self, path):
        rows = read_cases(path)
        if any(len(row["slides"]) != 1 or "site" not in row for row in rows):
            raise ValueError("Support cases require one slide and a site identifier each.")
        labels = self.labels(rows)
        groups = group_indices(labels)
        if groups.shape[0] != len(self.program):
            raise ValueError("Support must cover each diagnosis in the encoding.")
        sites = {name: i for i, name in enumerate(dict.fromkeys(row["site"] for row in rows))}
        site_ids = torch.tensor([sites[row["site"]] for row in rows], device=self.device)
        return self.stack([row["slides"][0] for row in rows]), labels, site_ids

    def labels(self, rows):
        labels = [row["label"] for row in rows]
        if any(type(label) is not int or not 0 <= label < len(self.program) for label in labels):
            raise ValueError("Every labeled case needs a valid integer diagnosis ID.")
        return torch.tensor(labels, device=self.device)

    def predict_cases(self, model, rows, support):
        return np.stack([
            infer(model, self.stack(row["slides"]), *support, fusion=True).mean(axis=0)
            for row in rows
        ])


def read_cases(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected a nonempty case list in {path}")
    seen = set()
    for row in raw:
        identifier = row["case_id"]
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError(f"Case IDs must be unique nonempty strings in {path}")
        seen.add(identifier)
        slides = row["slides"]
        if not isinstance(slides, list) or not slides or any(not isinstance(item, str) for item in slides):
            raise ValueError(f"Missing slide paths for case {identifier}")
        row["slides"] = [path.parent / slide for slide in slides]
    return raw


def ensure_disjoint(support_path, query_rows):
    support_rows = read_cases(support_path)
    support_ids = {row["case_id"] for row in support_rows}
    support_paths = {path.resolve() for row in support_rows for path in row["slides"]}
    if any(row["case_id"] in support_ids or any(path.resolve() in support_paths for path in row["slides"])
           for row in query_rows):
        raise ValueError("Support and query cases must be disjoint.")


def fit(args, dataset):
    support = dataset.support(args.support)
    shots = group_indices(support[1]).shape[1]
    steps = (0 if shots == 1 else 200) if args.steps is None else args.steps
    if steps < 0 or (shots == 1 and steps):
        raise ValueError("Training steps must be nonnegative; 1-shot support uses zero updates.")

    if args.selection:
        if args.steps is not None or shots < 2 or args.refit_support is None:
            raise ValueError("Schedule selection requires at least 2 fitting shots, a refit support set, and no --steps.")
        selection = read_cases(args.selection)
        ensure_disjoint(args.support, selection)
        targets = dataset.labels(selection).cpu().numpy()
        schedule = (50, 200, 600)
        model, checkpoints = train(*support, max(schedule), args.seed, checkpoints=schedule, pooling=args.pooling)
        losses = {}
        for step in schedule:
            model.load_state_dict(checkpoints[step])
            probabilities = dataset.predict_cases(model, selection, support)
            losses[step] = -np.log(probabilities[np.arange(len(targets)), targets].clip(min=1e-12)).mean()
        steps = min(step for step in schedule if losses[step] <= min(losses.values()) + 1e-5)
        support = dataset.support(args.refit_support)
    elif args.refit_support is not None:
        raise ValueError("--refit-support requires --selection.")

    if group_indices(support[1]).shape[1] == 1 and steps:
        raise ValueError("Refit support must have at least two cases per class when updates are enabled.")
    model, _ = train(*support, steps, args.seed, pooling=args.pooling)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "steps": steps, "pooling": args.pooling}, args.checkpoint)
    print(f"Saved checkpoint after {steps} updates.")


def test(args, dataset):
    from morphcase_core import FastRegionMetric

    queries = read_cases(args.query)
    ensure_disjoint(args.support, queries)
    support = dataset.support(args.support)
    config = torch.load(args.checkpoint, map_location=dataset.device, weights_only=True)
    model = FastRegionMetric(pooling=config["pooling"]).to(dataset.device).eval()
    model.load_state_dict(config["state_dict"])
    probs = dataset.predict_cases(model, queries, support)
    predictions = probs.argmax(axis=1)
    report = {
        "cases": [{"case_id": row["case_id"], "prediction": int(pred), "probabilities": prob.tolist()}
                  for row, pred, prob in zip(queries, predictions, probs)]
    }
    labeled = ["label" in row for row in queries]
    if any(labeled) and not all(labeled):
        raise ValueError("Query labels must be supplied for all cases or none.")
    if all(labeled):
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

        targets = dataset.labels(queries).cpu().numpy()
        count = len(dataset.program)
        report["accuracy"] = accuracy_score(targets, predictions)
        report["macro_f1"] = f1_score(targets, predictions, average="macro", labels=list(range(count)), zero_division=0)
        if len(np.unique(targets)) == count:
            report["auc"] = (roc_auc_score(targets, probs[:, 1]) if count == 2
                             else roc_auc_score(targets, probs, average="macro", multi_class="ovr"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote predictions for {len(queries)} cases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    testing = commands.add_parser("test")
    for command in (training, testing):
        command.add_argument("--encoding", type=Path, required=True)
        command.add_argument("--support", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--device", default="cpu")
    training.add_argument("--steps", type=int)
    training.add_argument("--seed", type=int, default=20261118)
    training.add_argument("--pooling", choices=("balanced", "pooled"), default="balanced")
    training.add_argument("--selection", type=Path)
    training.add_argument("--refit-support", type=Path)
    testing.add_argument("--query", type=Path, required=True)
    testing.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = Dataset(args.encoding, args.device)
    (fit if args.command == "train" else test)(args, dataset)


if __name__ == "__main__":
    main()
