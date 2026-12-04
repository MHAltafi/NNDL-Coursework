from pathlib import Path

import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


class ATISDataset(Dataset):
    def __init__(self, path, vocab=None, slot_encoder=None, intent_encoder=None):
        frame = pd.read_csv(Path(path))
        self.tokens = [text.split() for text in frame["tokens"]]
        self.slots = [text.split() for text in frame["slots"]]
        self.intents = frame["intent"].tolist()
        self.vocab = vocab or {"<PAD>": 0, "<UNK>": 1}
        if vocab is None:
            for sentence in self.tokens:
                for token in sentence:
                    if token not in self.vocab:
                        self.vocab[token] = len(self.vocab)
        self.slot_encoder = slot_encoder or LabelEncoder()
        if slot_encoder is None:
            self.slot_encoder.fit([slot for sequence in self.slots for slot in sequence])
        self.intent_encoder = intent_encoder or LabelEncoder()
        if intent_encoder is None:
            self.intent_encoder.fit(self.intents)

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        inputs = torch.tensor([self.vocab.get(token, 1) for token in self.tokens[index]], dtype=torch.long)
        slot_targets = torch.tensor(self.slot_encoder.transform(self.slots[index]), dtype=torch.long)
        intent_target = torch.tensor(self.intent_encoder.transform([self.intents[index]])[0], dtype=torch.long)
        return inputs, slot_targets, intent_target


def collate_batch(batch):
    inputs, slot_targets, intent_targets = zip(*batch)
    lengths = torch.tensor([len(item) for item in inputs], dtype=torch.long)
    inputs = pad_sequence(inputs, batch_first=True, padding_value=0)
    slot_targets = pad_sequence(slot_targets, batch_first=True, padding_value=-100)
    intent_targets = torch.stack(intent_targets)
    return inputs, slot_targets, intent_targets, lengths


def build_dataloaders(config):
    data_config = config["data"]
    train_dataset = ATISDataset(data_config["train"])
    validation_dataset = ATISDataset(data_config["validation"], train_dataset.vocab, train_dataset.slot_encoder, train_dataset.intent_encoder)
    test_dataset = ATISDataset(data_config["test"], train_dataset.vocab, train_dataset.slot_encoder, train_dataset.intent_encoder)
    loader_args = {"batch_size": data_config["batch_size"], "num_workers": data_config.get("num_workers", 0), "collate_fn": collate_batch}
    loaders = {
        "train": DataLoader(train_dataset, shuffle=True, **loader_args),
        "validation": DataLoader(validation_dataset, shuffle=False, **loader_args),
        "test": DataLoader(test_dataset, shuffle=False, **loader_args),
    }
    return loaders, train_dataset
