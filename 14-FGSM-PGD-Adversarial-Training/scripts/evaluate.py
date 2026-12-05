import argparse

import torch

from src.config import get_device, load_config
from src.data import build_dataloaders
from src.models import build_model
from src.utils import fgsm_attack, pgd_attack


def evaluate_attacks(model, loader, device, config):
    model.eval()
    epsilons = config["attacks"]["epsilons"]
    multiplier = config["attacks"]["pgd_multiplier"]
    results = {"clean": [], "fgsm": [], "pgd_k5": [], "pgd_k10": []}
    for epsilon in epsilons:
        correct = {key: 0 for key in results}
        total = 0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            clean = inputs
            fgsm = fgsm_attack(model, inputs, targets, epsilon)
            pgd5 = pgd_attack(model, inputs, targets, epsilon, multiplier * epsilon / 5, 5)
            pgd10 = pgd_attack(model, inputs, targets, epsilon, multiplier * epsilon / 10, 10)
            for key, batch in {"clean": clean, "fgsm": fgsm, "pgd_k5": pgd5, "pgd_k10": pgd10}.items():
                with torch.no_grad():
                    correct[key] += (model(batch).argmax(dim=1) == targets).sum().item()
            total += targets.size(0)
        for key in results:
            results[key].append(100.0 * correct[key] / total)
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint against FGSM and PGD.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", choices=["simple_cnn", "resnet18"], default="simple_cnn")
    parser.add_argument("--mode", choices=["standard", "adversarial"], default="standard")
    args = parser.parse_args()
    config = load_config(args.config)
    device = get_device(config)
    _, test_loader = build_dataloaders(config)
    model = build_model(
        args.model,
        config["data"]["num_classes"],
        config["models"][args.model]["pretrained"],
    ).to(device)
    checkpoint_name = config["models"][args.model][
        "adversarial_checkpoint" if args.mode == "adversarial" else "standard_checkpoint"
    ]
    checkpoint_path = config["paths"]["models_dir"] + "/" + checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    results = evaluate_attacks(model, test_loader, device, config)
    for epsilon, clean, fgsm, pgd5, pgd10 in zip(
        config["attacks"]["epsilons"],
        results["clean"],
        results["fgsm"],
        results["pgd_k5"],
        results["pgd_k10"],
    ):
        print(f"epsilon={epsilon}: clean={clean:.2f}% fgsm={fgsm:.2f}% pgd5={pgd5:.2f}% pgd10={pgd10:.2f}%")


if __name__ == "__main__":
    main()
