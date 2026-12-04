import torch.nn as nn


class MLPBaseline(nn.Module):
    def __init__(self, input_features, window_size, hidden_size=128, output_size=4, dropout=0.2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_features * window_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, inputs):
        return self.network(inputs)


class CNNLSTMModel(nn.Module):
    def __init__(self, input_size=10, hidden_size=64, output_size=4):
        super().__init__()
        self.conv = nn.Conv1d(input_size, hidden_size, kernel_size=3, padding=1)
        self.lstm1 = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, output_size)

    def forward(self, inputs):
        features = inputs.transpose(1, 2)
        features = self.conv(features).relu().transpose(1, 2)
        features, _ = self.lstm1(features)
        _, (hidden, _) = self.lstm2(features)
        return self.output(hidden[-1])


class CNNGRUModel(nn.Module):
    def __init__(self, input_size=10, hidden_size=64, output_size=4):
        super().__init__()
        self.conv = nn.Conv1d(input_size, hidden_size, kernel_size=3, padding=1)
        self.gru1 = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.gru2 = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, output_size)

    def forward(self, inputs):
        features = inputs.transpose(1, 2)
        features = self.conv(features).relu().transpose(1, 2)
        features, _ = self.gru1(features)
        _, hidden = self.gru2(features)
        return self.output(hidden[-1])


class CNNOnly(nn.Module):
    def __init__(self, input_size=10, window_size=10, output_size=4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * window_size, 32),
            nn.ReLU(),
            nn.Linear(32, output_size),
        )

    def forward(self, inputs):
        return self.network(inputs.transpose(1, 2))


def build_model(name, config):
    model_config = config["models"]
    input_size = model_config["input_features"]
    output_size = model_config["output_features"]
    window_size = config["data"]["window_size"]
    hidden_size = model_config["hidden_size"]
    if name == "baseline_mlp":
        return MLPBaseline(input_size, window_size, model_config["mlp_hidden_size"], output_size, model_config["dropout"])
    if name == "cnn_lstm":
        return CNNLSTMModel(input_size, hidden_size, output_size)
    if name == "cnn_gru":
        return CNNGRUModel(input_size, hidden_size, output_size)
    if name == "cnn_only":
        return CNNOnly(input_size, window_size, output_size)
    raise ValueError(f"Unknown model: {name}")
