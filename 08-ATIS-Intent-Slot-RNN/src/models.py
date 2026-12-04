import torch
from torch import nn


class IntentBiRNN(nn.Module):
    def __init__(self, vocab_size, num_intents, embedding_dim=128, hidden_dim=128, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * 2, num_intents)

    def forward(self, inputs):
        embedded = self.dropout(self.embedding(inputs))
        _, hidden = self.rnn(embedded)
        representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.head(self.dropout(representation))


class SlotBiRNN(nn.Module):
    def __init__(self, vocab_size, num_slots, embedding_dim=128, hidden_dim=128, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * 2, num_slots)

    def forward(self, inputs):
        embedded = self.dropout(self.embedding(inputs))
        output, _ = self.rnn(embedded)
        return self.head(self.dropout(output))


class JointBiLSTM(nn.Module):
    def __init__(self, vocab_size, num_slots, num_intents, embedding_dim=128, hidden_dim=128, dropout=0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.slot_head = nn.Linear(hidden_dim * 2, num_slots)
        self.intent_head = nn.Linear(hidden_dim * 2, num_intents)

    def forward(self, inputs, lengths):
        embedded = self.embedding(inputs)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.rnn(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True, total_length=inputs.size(1))
        output = self.dropout(output)
        mask = inputs.ne(0).unsqueeze(-1)
        representation = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.slot_head(output), self.intent_head(self.dropout(representation))


class JointEncoderDecoder(nn.Module):
    def __init__(self, vocab_size, num_slots, num_intents, bos_idx, embedding_dim=128, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.decoder_embedding = nn.Embedding(num_slots, embedding_dim // 2)
        self.decoder = nn.LSTM(embedding_dim // 2, hidden_dim * 2, batch_first=True)
        self.slot_head = nn.Linear(hidden_dim * 2, num_slots)
        self.intent_head = nn.Linear(hidden_dim * 2, num_intents)
        self.bos_idx = bos_idx

    def forward(self, inputs, lengths, max_len):
        embedded = self.embedding(inputs)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, cell) = self.encoder(packed)
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        cell = torch.cat((cell[-2], cell[-1]), dim=1)
        hidden = torch.tanh(self.bridge(hidden)).unsqueeze(0)
        cell = torch.tanh(self.bridge(cell)).unsqueeze(0)
        intent_logits = self.intent_head(hidden.squeeze(0))
        decoder_input = torch.full((inputs.size(0), 1), self.bos_idx, dtype=torch.long, device=inputs.device)
        outputs = []
        for _ in range(max_len):
            decoder_output, (hidden, cell) = self.decoder(self.decoder_embedding(decoder_input), (hidden, cell))
            logits = self.slot_head(decoder_output[:, 0])
            outputs.append(logits.unsqueeze(1))
            decoder_input = logits.argmax(dim=-1).unsqueeze(1)
        return torch.cat(outputs, dim=1), intent_logits
