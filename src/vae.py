import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import numpy as np
from tqdm import tqdm


# Basic VAE - Fully Connected

class BasicVAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, latent_dim=32):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    @staticmethod
    def loss_function(recon_x, x, mu, logvar):
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + kl_loss, recon_loss, kl_loss


# Convolutional VAE - For Spectrograms

class ConvVAE(nn.Module):
    def __init__(self, n_mels=128, time_steps=130, latent_dim=64):
        super().__init__()
        self.n_mels = n_mels
        self.time_steps = time_steps
        self.latent_dim = latent_dim

        # Encoder: Conv2d layers
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),   # -> (16, 64, 65)
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # -> (32, 32, 33)
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # -> (64, 16, 17)
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # -> (128, 8, 9)
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        # Compute flattened size after conv layers
        self._conv_out_h = n_mels // 16  # 128 // 16 = 8
        self._conv_out_w = time_steps // 16 + (1 if time_steps % 16 else 0)  # ~9
        # More robust: compute dynamically
        self._compute_conv_output_size()

        self.fc_mu = nn.Linear(self._flat_size, latent_dim)
        self.fc_logvar = nn.Linear(self._flat_size, latent_dim)

        # Decoder
        self.fc_decode = nn.Linear(latent_dim, self._flat_size)

        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def _compute_conv_output_size(self):
        # Dynamically compute the output size of the conv encoder
        dummy = torch.zeros(1, 1, self.n_mels, self.time_steps)
        with torch.no_grad():
            out = self.encoder_conv(dummy)
        self._conv_out_shape = out.shape[1:]  # (C, H, W)
        self._flat_size = int(np.prod(self._conv_out_shape))

    def encode(self, x):
        h = self.encoder_conv(x)
        h_flat = h.view(h.size(0), -1)
        return self.fc_mu(h_flat), self.fc_logvar(h_flat)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(-1, *self._conv_out_shape)
        recon = self.decoder_conv(h)
        # Crop or pad to match original input size
        recon = recon[:, :, :self.n_mels, :self.time_steps]
        return recon

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    @staticmethod
    def loss_function(recon_x, x, mu, logvar):
        # Crop recon to match x size if needed
        if recon_x.shape != x.shape:
            min_h = min(recon_x.shape[2], x.shape[2])
            min_w = min(recon_x.shape[3], x.shape[3])
            recon_x = recon_x[:, :, :min_h, :min_w]
            x = x[:, :, :min_h, :min_w]
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + kl_loss, recon_loss, kl_loss


# Beta-VAE - Disentangled Representations

class BetaVAE(ConvVAE):
    def __init__(self, n_mels=128, time_steps=130, latent_dim=64, beta=4.0):
        super().__init__(n_mels=n_mels, time_steps=time_steps, latent_dim=latent_dim)
        self.beta = beta

    def loss_function(self, recon_x, x, mu, logvar):
        if recon_x.shape != x.shape:
            min_h = min(recon_x.shape[2], x.shape[2])
            min_w = min(recon_x.shape[3], x.shape[3])
            recon_x = recon_x[:, :, :min_h, :min_w]
            x = x[:, :, :min_h, :min_w]
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        total_loss = recon_loss + self.beta * kl_loss
        return total_loss, recon_loss, kl_loss


# Conditional VAE - Conditioned on Label

class CVAE(nn.Module):
    def __init__(self, input_dim, n_conditions, hidden_dim=256, latent_dim=32):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_conditions = n_conditions

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + n_conditions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + n_conditions, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x, c):
        xc = torch.cat([x, c], dim=1)
        h = self.encoder(xc)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        zc = torch.cat([z, c], dim=1)
        return self.decoder(zc)

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, c)
        return recon, mu, logvar

    @staticmethod
    def loss_function(recon_x, x, mu, logvar):
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + kl_loss, recon_loss, kl_loss


# Simple Autoencoder (Baseline - non-variational)

class SimpleAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


# Training & Inference Utilities

def train_vae(model, dataloader, epochs=50, lr=1e-3, device='cpu',
              is_conditional=False, verbose=True, kl_anneal_epochs=None):
    model = model.to(device)
    model.train()
    optimizer = Adam(model.parameters(), lr=lr)

    use_annealing = kl_anneal_epochs is not None and kl_anneal_epochs > 0

    losses = {'total': [], 'recon': [], 'kl': []}

    epoch_iter = tqdm(range(epochs), desc="Training VAE") if verbose else range(epochs)

    for epoch in epoch_iter:
        # KL annealing weight
        if use_annealing:
            kl_weight = min(1.0, (epoch + 1) / kl_anneal_epochs)
        else:
            kl_weight = 1.0

        epoch_total = 0
        epoch_recon = 0
        epoch_kl = 0
        n_batches = 0

        for batch in dataloader:
            if is_conditional:
                if len(batch) == 2:
                    x, c = batch
                    x, c = x.to(device), c.to(device)
                else:
                    x = batch[0].to(device)
                    c = batch[1].to(device)
                recon, mu, logvar = model(x, c)
            else:
                if isinstance(batch, (list, tuple)):
                    x = batch[0].to(device)
                else:
                    x = batch.to(device)
                recon, mu, logvar = model(x)

            if hasattr(model, 'beta'):
                total_loss, recon_loss, kl_loss = model.loss_function(recon, x, mu, logvar)
            else:
                _, recon_loss, kl_loss = model.__class__.loss_function(
                    recon, x, mu, logvar
                )
                # Apply KL annealing weight
                total_loss = recon_loss + kl_weight * kl_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            epoch_total += total_loss.item()
            epoch_recon += recon_loss.item()
            epoch_kl += kl_loss.item()
            n_batches += 1

        avg_total = epoch_total / len(dataloader.dataset)
        avg_recon = epoch_recon / len(dataloader.dataset)
        avg_kl = epoch_kl / len(dataloader.dataset)

        losses['total'].append(avg_total)
        losses['recon'].append(avg_recon)
        losses['kl'].append(avg_kl)

        if verbose and (epoch + 1) % 10 == 0:
            kl_str = f" | KL weight: {kl_weight:.2f}" if use_annealing else ""
            tqdm.write(f"Epoch {epoch+1}/{epochs} | Loss: {avg_total:.4f} "
                       f"| Recon: {avg_recon:.4f} | KL: {avg_kl:.4f}{kl_str}")

    return losses


def train_autoencoder(model, dataloader, epochs=50, lr=1e-3, device='cpu', verbose=True):
    model = model.to(device)
    model.train()
    optimizer = Adam(model.parameters(), lr=lr)

    losses = []
    epoch_iter = tqdm(range(epochs), desc="Training AE") if verbose else range(epochs)

    for epoch in epoch_iter:
        epoch_loss = 0
        for batch in dataloader:
            if isinstance(batch, (list, tuple)):
                x = batch[0].to(device)
            else:
                x = batch.to(device)

            recon, z = model(x)
            loss = F.mse_loss(recon, x, reduction='sum')

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader.dataset)
        losses.append(avg_loss)

        if verbose and (epoch + 1) % 10 == 0:
            tqdm.write(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

    return losses


def extract_latent(model, dataloader, device='cpu', is_conditional=False):
    model = model.to(device)
    model.eval()

    all_mu = []
    with torch.no_grad():
        for batch in dataloader:
            if is_conditional:
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    x, c = batch[0].to(device), batch[1].to(device)
                    mu, _ = model.encode(x, c)
                else:
                    x = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
                    # Use zeros for condition if not provided
                    c = torch.zeros(x.size(0), model.n_conditions).to(device)
                    mu, _ = model.encode(x, c)
            else:
                if isinstance(batch, (list, tuple)):
                    x = batch[0].to(device)
                else:
                    x = batch.to(device)
                mu, _ = model.encode(x)
            all_mu.append(mu.cpu().numpy())

    return np.concatenate(all_mu, axis=0)


def extract_autoencoder_latent(model, dataloader, device='cpu'):
    model = model.to(device)
    model.eval()

    all_z = []
    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, (list, tuple)):
                x = batch[0].to(device)
            else:
                x = batch.to(device)
            _, z = model(x)
            all_z.append(z.cpu().numpy())

    return np.concatenate(all_z, axis=0)
