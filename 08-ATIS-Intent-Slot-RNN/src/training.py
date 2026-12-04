from pathlib import Path

import torch
from tqdm import tqdm


def _accuracy(logits, targets, ignore_index=None):
    predictions = logits.argmax(dim=-1)
    if ignore_index is not None:
        mask = targets.ne(ignore_index)
        predictions = predictions[mask]
        targets = targets[mask]
    return (predictions == targets).float().mean().item() if targets.numel() else 0.0


def run_epoch(model, loader, optimizer, device, model_type, num_slots, num_intents, gradient_clip=None, train=True):
    model.train(train)
    total_loss = 0.0
    total_slot_accuracy = 0.0
    total_intent_accuracy = 0.0
    batches = 0
    slot_loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
    intent_loss_fn = torch.nn.CrossEntropyLoss()
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for inputs, slot_targets, intent_targets, lengths in tqdm(loader, leave=False):
            inputs = inputs.to(device)
            slot_targets = slot_targets.to(device)
            intent_targets = intent_targets.to(device)
            if train:
                optimizer.zero_grad()
            if model_type == "intent_birnn":
                intent_logits = model(inputs)
                loss = intent_loss_fn(intent_logits, intent_targets)
                slot_accuracy = 0.0
                intent_accuracy = _accuracy(intent_logits, intent_targets)
            elif model_type == "slot_birnn":
                slot_logits = model(inputs)
                loss = slot_loss_fn(slot_logits.reshape(-1, num_slots), slot_targets.reshape(-1))
                slot_accuracy = _accuracy(slot_logits, slot_targets, -100)
                intent_accuracy = 0.0
            else:
                if model_type == "joint_encoder_decoder":
                    slot_logits, intent_logits = model(inputs, lengths, slot_targets.size(1))
                else:
                    slot_logits, intent_logits = model(inputs, lengths)
                loss = slot_loss_fn(slot_logits.reshape(-1, num_slots), slot_targets.reshape(-1))
                loss = loss + intent_loss_fn(intent_logits, intent_targets)
                slot_accuracy = _accuracy(slot_logits, slot_targets, -100)
                intent_accuracy = _accuracy(intent_logits, intent_targets)
            if train:
                loss.backward()
                if gradient_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            total_loss += loss.item()
            total_slot_accuracy += slot_accuracy
            total_intent_accuracy += intent_accuracy
            batches += 1
    return {"loss": total_loss / batches, "slot_accuracy": total_slot_accuracy / batches, "intent_accuracy": total_intent_accuracy / batches}


def save_checkpoint(model, optimizer, epoch, metrics, dataset, config, path):
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "vocab": dataset.vocab,
        "slot_classes": dataset.slot_encoder.classes_.tolist(),
        "intent_classes": dataset.intent_encoder.classes_.tolist(),
        "config": config,
    }
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)
