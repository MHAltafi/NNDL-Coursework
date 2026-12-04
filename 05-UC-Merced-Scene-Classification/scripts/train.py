import argparse, sys
from pathlib import Path
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CONFIG, ensure_output_dirs
from src.data import build_loaders, seed_everything
from src.models import create_model
from src.training import fit

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cnn_mlp", choices=["cnn_mlp", "xception", "xception_finetune"])
    parser.add_argument("--optimizer", default="adagrad", choices=["adagrad", "adam"])
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()
    ensure_output_dirs() 
    seed_everything(CONFIG.runtime.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, valid_loader, _ = build_loaders(CONFIG, augment=not args.no_augment)
    model = create_model(args.model, CONFIG.model.num_classes).to(device)
    optimizer_cls = torch.optim.Adam if args.optimizer == "adam" else torch.optim.Adagrad
    optimizer = optimizer_cls((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    history = fit(model, train_loader, valid_loader, optimizer, torch.nn.CrossEntropyLoss(), args.epochs, device,
                  CONFIG.paths.models / f"{args.model}_{args.optimizer}_best.pt")
    pd.DataFrame(history).to_csv(CONFIG.paths.reports / f"{args.model}_{args.optimizer}_history.csv", index=False)

if __name__ == "__main__": main()

