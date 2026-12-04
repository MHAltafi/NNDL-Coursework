import torch
from sklearn.metrics import accuracy_score
from seqeval.metrics import f1_score


def evaluate_joint(model, loader, dataset, device):
    model.eval()
    true_slots = []
    predicted_slots = []
    true_intents = []
    predicted_intents = []
    slot_names = dataset.slot_encoder.classes_
    with torch.no_grad():
        for inputs, slot_targets, intent_targets, lengths in loader:
            inputs = inputs.to(device)
            slot_logits, intent_logits = model(inputs, lengths)
            slot_predictions = slot_logits.argmax(dim=-1).cpu()
            for row in range(slot_targets.size(0)):
                valid = slot_targets[row].ne(-100)
                true_slots.append([slot_names[index] for index in slot_targets[row][valid].tolist()])
                predicted_slots.append([slot_names[index] for index in slot_predictions[row][valid].tolist()])
            true_intents.extend(intent_targets.tolist())
            predicted_intents.extend(intent_logits.argmax(dim=-1).cpu().tolist())
    return {"intent_accuracy": accuracy_score(true_intents, predicted_intents), "slot_f1": f1_score(true_slots, predicted_slots), "true_slots": true_slots, "predicted_slots": predicted_slots}
