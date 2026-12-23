import torch
import torch.nn as nn
import torch.nn.functional as F

class Chomp1d(nn.Module):
    """Remove padding from the right side of the input"""
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    """Temporal block with causal dilated convolution and residual connection"""
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        
        # First convolution
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        # Second convolution
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # Combine operations
        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )
        
        # Residual connection
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        
        # Initialize weights
        self.init_weights()

    def init_weights(self):
        """Initialize weights for better training stability"""
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        """Forward pass with residual connection"""
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class OptimizedTCN(nn.Module):
    """Optimized TCN with 2 layers for reduced complexity"""
    def __init__(self, input_size, output_size, num_channels, kernel_size, dropout=0.2):
        super(OptimizedTCN, self).__init__()
        
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_size if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            # Use kernel_size=5 for the last layer (dilation=4)
            current_kernel_size = kernel_size if dilation_size != 4 else 5
            
            layers += [TemporalBlock(
                in_channels, out_channels, current_kernel_size, 
                stride=1, dilation=dilation_size,
                padding=(current_kernel_size-1) * dilation_size, 
                dropout=dropout
            )]

        self.network = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], output_size)

    def forward(self, x):
        """
        Forward pass
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
        Returns:
            output: Output tensor of shape (batch_size, output_size)
                    Only the last (causal) timestep is projected — all earlier
                    timestep projections are wasteful for any seq_len > 1.
        """
        # Convert to (batch_size, input_size, sequence_length) for Conv1d
        x = x.permute(0, 2, 1)

        # Apply TCN layers → (batch_size, channels, sequence_length)
        output = self.network(x)

        # Extract last timestep only before the linear projection.
        # In a causal TCN, output[:, :, -1] is the only position that has
        # access to the full sequence history — analogous to LSTM's h_T.
        # Applying the linear here (not across all timesteps) avoids computing
        # (seq_len - 1) projections that are immediately discarded, which
        # matters when seq_len is large (e.g. 10, 30).
        last = output[:, :, -1]           # (batch_size, channels)
        return self.linear(last)          # (batch_size, output_size)

class OptimizedMultiScaleTCN(nn.Module):
    """Optimized multi-scale TCN with reduced hidden dimensions"""
    def __init__(self, input_dim: int, sequence_length: int, hidden_dim: int = 64, dropout: float = 0.2):
        super(OptimizedMultiScaleTCN, self).__init__()
        
        # Three TCN branches with optimized dimensions
        self.tcn_branch1 = OptimizedTCN(
            input_dim, hidden_dim, [hidden_dim] * 2, 
            kernel_size=3, dropout=dropout
        )
        self.tcn_branch2 = OptimizedTCN(
            input_dim, hidden_dim // 2, [hidden_dim // 2] * 2, 
            kernel_size=3, dropout=dropout
        )
        self.tcn_branch3 = OptimizedTCN(
            input_dim, hidden_dim * 2, [hidden_dim * 2] * 2, 
            kernel_size=3, dropout=dropout
        )
        
        # Calculate total output dimension
        self.output_dim = hidden_dim + (hidden_dim // 2) + (hidden_dim * 2)

    def forward(self, x):
        """
        Forward pass through multi-scale TCN branches
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_dim)
        Returns:
            combined_features: shape (batch_size, total_dim)
                Each branch returns (batch_size, branch_output_size) — the last
                causal timestep projected by the branch's linear layer.
        """
        # Each branch returns (batch_size, branch_output_size) directly
        out1 = self.tcn_branch1(x)   # (batch_size, hidden_dim)
        out2 = self.tcn_branch2(x)   # (batch_size, hidden_dim // 2)
        out3 = self.tcn_branch3(x)   # (batch_size, hidden_dim * 2)

        return torch.cat([out1, out2, out3], dim=1)   # (batch_size, total_dim)
