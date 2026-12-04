import argparse, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CONFIG
from src.data import build_loaders
from src.models import create_model
from src.training import run_epoch
from src.utils import load_checkpoint

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model", default="cnn_mlp")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, valid_loader, classes = build_loaders(CONFIG, augment=False)
    model = load_checkpoint(create_model(args.model, len(classes), pretrained=False), args.checkpoint, device)
    loss, acc = run_epoch(model, valid_loader, torch.nn.CrossEntropyLoss(), device)
    print(f"validation_loss={loss:.4f} validation_accuracy={acc:.4f}")

if __name__ == "__main__": main()

