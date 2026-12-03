import torch.nn as nn


class AutoEncoder(nn.Module):
    def __init__(self, input_features=784, first_layer_dim=256,
                 second_layer_dim=64, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_features, first_layer_dim), nn.ReLU(),
            nn.Linear(first_layer_dim, second_layer_dim), nn.ReLU(),
            nn.Linear(second_layer_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, second_layer_dim), nn.ReLU(),
            nn.Linear(second_layer_dim, first_layer_dim), nn.ReLU(),
            nn.Linear(first_layer_dim, input_features), nn.Sigmoid(),
        )

    def forward(self, inputs):
        encoded = self.encoder(inputs)
        return encoded, self.decoder(encoded)
