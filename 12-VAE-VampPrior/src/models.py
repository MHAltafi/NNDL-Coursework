import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleVAE(nn.Module):
    def __init__(self, input_dim: int = 784, hidden_dim: int = 400, latent_dim: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = F.relu(self.fc1(x.view(-1, self.input_dim)))
        return self.fc_mu(hidden), self.fc_logvar(hidden)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc4(F.relu(self.fc3(z))))

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z

    def loss_function(self, recon_x, x, mu, logvar, z=None):
        batch_size = x.size(0)
        bce = F.binary_cross_entropy(
            recon_x,
            x.view(-1, self.input_dim),
            reduction="sum",
        ) / batch_size
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
        return bce + kld, bce, kld


class VampPriorVAE(nn.Module):
    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 400,
        latent_dim: int = 2,
        num_pseudo_inputs: int = 500,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.K = num_pseudo_inputs
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )
        self.means = nn.Linear(num_pseudo_inputs, input_dim, bias=False)
        nn.init.uniform_(self.means.weight, 0, 1)
        self.register_buffer("idle_input", torch.eye(num_pseudo_inputs))

    def encode(self, x: torch.Tensor):
        hidden = self.encoder(x.view(-1, self.input_dim))
        return self.fc_mu(hidden), self.fc_logvar(hidden)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def get_prior_parameters(self):
        pseudo_inputs = torch.sigmoid(self.means(self.idle_input))
        return self.encode(pseudo_inputs)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z

    def log_normal_diag(self, x, mu, logvar, dim=1):
        log_2pi = math.log(2 * math.pi)
        density = -0.5 * (log_2pi + logvar + (x - mu).pow(2) / logvar.exp())
        return density.sum(dim)

    def loss_function(self, recon_x, x, mu, logvar, z):
        bce = F.binary_cross_entropy(
            recon_x,
            x.view(-1, self.input_dim),
            reduction="none",
        ).sum(1)
        log_q_zx = self.log_normal_diag(z, mu, logvar)
        mu_p, logvar_p = self.get_prior_parameters()
        values = self.log_normal_diag(
            z.unsqueeze(1),
            mu_p.unsqueeze(0),
            logvar_p.unsqueeze(0),
            dim=2,
        )
        log_p_z = torch.logsumexp(values, dim=1) - math.log(self.K)
        kl_div = torch.mean(log_q_zx - log_p_z)
        recon_loss = torch.mean(bce)
        return recon_loss + kl_div, recon_loss, kl_div


MODEL_CLASSES = {
    "simple_vae": SimpleVAE,
    "vamp_prior_vae": VampPriorVAE,
}


def build_model(name: str, model_config: dict) -> nn.Module:
    try:
        model_class = MODEL_CLASSES[name]
    except KeyError as error:
        raise ValueError(f"Unknown model: {name}") from error
    return model_class(**model_config)
