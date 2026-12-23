#!/usr/bin/env python3
"""
WGAN-GP Generator for Synthetic Data Generation
Implements Wasserstein GAN with Gradient Penalty for high-quality synthetic sample generation
Following EWAD-IIoT approach for handling extreme class imbalance
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class Generator(nn.Module):
    """
    Generator network for WGAN-GP
    Generates synthetic samples from random noise
    """
    
    def __init__(self, noise_dim: int, output_dim: int, hidden_dims: list = [128, 256, 512]):
        """
        Args:
            noise_dim: Dimension of input noise vector
            output_dim: Dimension of output (number of features)
            hidden_dims: List of hidden layer dimensions
        """
        super(Generator, self).__init__()
        
        layers = []
        input_dim = noise_dim
        
        # Build hidden layers
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(input_dim, output_dim))
        layers.append(nn.Tanh())  # Tanh for bounded output
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        """
        Generate synthetic samples from noise
        
        Args:
            noise: Random noise vector [batch_size, noise_dim]
        
        Returns:
            Generated samples [batch_size, output_dim]
        """
        return self.model(noise)


class Discriminator(nn.Module):
    """
    Discriminator (Critic) network for WGAN-GP
    Distinguishes between real and synthetic samples
    """
    
    def __init__(self, input_dim: int, hidden_dims: list = [512, 256, 128]):
        """
        Args:
            input_dim: Dimension of input (number of features)
            hidden_dims: List of hidden layer dimensions
        """
        super(Discriminator, self).__init__()
        
        layers = []
        current_dim = input_dim
        
        # Build hidden layers
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.LeakyReLU(0.2))
            current_dim = hidden_dim
        
        # Output layer (single value for Wasserstein distance)
        layers.append(nn.Linear(current_dim, 1))
        # No sigmoid - WGAN uses raw output
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Wasserstein distance (critic score)
        
        Args:
            x: Input samples [batch_size, input_dim]
        
        Returns:
            Critic scores [batch_size, 1]
        """
        return self.model(x)


class WGAN_GP:
    """
    Wasserstein GAN with Gradient Penalty for synthetic data generation
    """
    
    def __init__(self, noise_dim: int = 100, n_critic: int = 5, lambda_gp: float = 10.0,
                 lr_g: float = 0.0001, lr_d: float = 0.0001, device: str = 'cpu'):
        """
        Args:
            noise_dim: Dimension of noise vector
            n_critic: Number of discriminator updates per generator update
            lambda_gp: Gradient penalty coefficient
            lr_g: Learning rate for generator
            lr_d: Learning rate for discriminator
            device: Device for computation ('cpu' or 'cuda')
        """
        self.noise_dim = noise_dim
        self.n_critic = n_critic
        self.lambda_gp = lambda_gp
        self.device = device
        
        # Will be initialized when fit() is called
        self.generator = None
        self.discriminator = None
        self.optimizer_g = None
        self.optimizer_d = None
        self.scaler = None  # For feature scaling
        
    def _compute_gradient_penalty(self, real_samples: torch.Tensor, 
                                   fake_samples: torch.Tensor) -> torch.Tensor:
        """
        Compute gradient penalty for WGAN-GP
        
        Args:
            real_samples: Real samples [batch_size, feature_dim]
            fake_samples: Generated samples [batch_size, feature_dim]
        
        Returns:
            Gradient penalty value
        """
        # Random interpolation between real and fake samples
        alpha = torch.rand(real_samples.size(0), 1, device=self.device)
        alpha = alpha.expand_as(real_samples)
        
        interpolated = alpha * real_samples + (1 - alpha) * fake_samples
        interpolated.requires_grad_(True)
        
        # Compute discriminator output for interpolated samples
        d_interpolated = self.discriminator(interpolated)
        
        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Compute gradient penalty: (||gradients||_2 - 1)^2
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        
        return gradient_penalty
    
    def fit(self, X: np.ndarray, n_epochs: int = 100, batch_size: int = 64,
            verbose: bool = True) -> None:
        """
        Train WGAN-GP on minority class data
        
        Args:
            X: Minority class samples [n_samples, n_features]
            n_epochs: Number of training epochs
            batch_size: Batch size for training
            verbose: Whether to print training progress
        """
        # Normalize features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        n_samples, n_features = X_scaled.shape
        
        # Initialize networks
        self.generator = Generator(
            noise_dim=self.noise_dim,
            output_dim=n_features,
            hidden_dims=[128, 256, 512]
        ).to(self.device)
        
        self.discriminator = Discriminator(
            input_dim=n_features,
            hidden_dims=[512, 256, 128]
        ).to(self.device)
        
        # Optimizers (RMSprop is recommended for WGAN)
        self.optimizer_g = torch.optim.RMSprop(self.generator.parameters(), lr=0.0001)
        self.optimizer_d = torch.optim.RMSprop(self.discriminator.parameters(), lr=0.0001)
        
        # Convert to tensors
        real_data = torch.FloatTensor(X_scaled).to(self.device)
        
        # Training loop
        for epoch in range(n_epochs):
            epoch_d_loss = 0.0
            epoch_g_loss = 0.0
            
            # Shuffle data
            indices = torch.randperm(n_samples)
            real_data_shuffled = real_data[indices]
            
            # Train discriminator n_critic times
            for i in range(0, n_samples, batch_size):
                batch_real = real_data_shuffled[i:i+batch_size]
                batch_size_actual = batch_real.size(0)
                
                # Train discriminator
                self.optimizer_d.zero_grad()
                
                # Generate fake samples
                noise = torch.randn(batch_size_actual, self.noise_dim, device=self.device)
                fake_samples = self.generator(noise).detach()
                
                # Discriminator loss: maximize D(real) - D(fake)
                d_real = self.discriminator(batch_real)
                d_fake = self.discriminator(fake_samples)
                
                # Gradient penalty
                gradient_penalty = self._compute_gradient_penalty(batch_real, fake_samples)
                
                # Discriminator loss
                d_loss = d_fake.mean() - d_real.mean() + self.lambda_gp * gradient_penalty
                
                d_loss.backward()
                self.optimizer_d.step()
                
                epoch_d_loss += d_loss.item()
                
                # Train generator (once per n_critic discriminator updates)
                if (i // batch_size) % self.n_critic == 0:
                    self.optimizer_g.zero_grad()
                    
                    # Generate fake samples
                    noise = torch.randn(batch_size_actual, self.noise_dim, device=self.device)
                    fake_samples = self.generator(noise)
                    
                    # Generator loss: maximize D(fake) (minimize -D(fake))
                    g_loss = -self.discriminator(fake_samples).mean()
                    
                    g_loss.backward()
                    self.optimizer_g.step()
                    
                    epoch_g_loss += g_loss.item()
            
            if verbose and (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{n_epochs}: D_loss={epoch_d_loss:.4f}, G_loss={epoch_g_loss:.4f}")
    
    def generate(self, n_samples: int) -> np.ndarray:
        """
        Generate synthetic samples
        
        Args:
            n_samples: Number of samples to generate
        
        Returns:
            Generated samples [n_samples, n_features] (in original feature space)
        """
        if self.generator is None:
            raise ValueError("WGAN-GP must be trained first. Call fit() before generate().")
        
        self.generator.eval()
        
        with torch.no_grad():
            # Generate samples
            noise = torch.randn(n_samples, self.noise_dim, device=self.device)
            generated_scaled = self.generator(noise).cpu().numpy()
        
        # Inverse transform to original feature space
        generated = self.scaler.inverse_transform(generated_scaled)
        
        return generated


def generate_synthetic_samples_wgan_gp(X: np.ndarray, n_samples: int, 
                                       n_epochs: int = 100, batch_size: int = 64,
                                       device: str = 'cpu', verbose: bool = True) -> np.ndarray:
    """
    Convenience function to generate synthetic samples using WGAN-GP
    
    Args:
        X: Minority class samples [n_samples, n_features]
        n_samples: Number of synthetic samples to generate
        n_epochs: Number of training epochs
        batch_size: Batch size for training
        device: Device for computation ('cpu' or 'cuda')
        verbose: Whether to print training progress
    
    Returns:
        Generated synthetic samples [n_samples, n_features]
    """
    wgan = WGAN_GP(device=device)
    wgan.fit(X, n_epochs=n_epochs, batch_size=batch_size, verbose=verbose)
    synthetic_samples = wgan.generate(n_samples)
    
    return synthetic_samples

