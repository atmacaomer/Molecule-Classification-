from abc import abstractmethod
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GATConv, GINConv, global_mean_pool


def masked_loss(pred, target):
    """
    Masking before calculation to prevent NaN gradient propagation.
    """
    # Identify valid indices
    mask = ~torch.isnan(target)

    # Slice tensors to include ONLY valid entries
    # This removes NaNs entirely from the math operations
    valid_pred = pred[mask]
    valid_target = target[mask]

    # Calculate loss on valid data only
    if valid_target.numel() == 0:
        return torch.tensor(0.0, requires_grad=True, device=pred.device)

    return nn.functional.binary_cross_entropy_with_logits(valid_pred, valid_target)


# Base abstract GNN model
# All GNN models will inherit this
class BaseGNN(torch.nn.Module):
    def __init__(self, train_loader, val_loader):
        super(BaseGNN, self).__init__()
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.num_tasks = 12
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)

    @abstractmethod
    def forward(self, x, edge_index, batch):
        # To be implemented by GCN, GAT, or GIN
        raise NotImplementedError("Subclasses must implement the forward pass.")

    def fit(self, epochs=100, lr=0.001):
        """
        Returns the loss values
        """
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        loss_values = []

        for epoch in range(epochs):
            self.train()
            total_loss = 0

            for batch in self.train_loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()

                # Forward pass: needs x, edge_index, and batch (for pooling)

                out = self.forward(batch.x, batch.edge_index, batch.batch)

                # Compute loss only on valid (non-NaN) labels
                loss = masked_loss(out, batch.y)

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            l = total_loss / len(self.train_loader)
            loss_values.append(l)
            print(f"{epoch + 1:03d} Loss: {l:.4f}")

        return loss_values


class GCN(BaseGNN):
    def __init__(self, train_loader, val_loader, hidden_channels, num_layers):
        super(GCN, self).__init__(train_loader, val_loader)

        # Dynamically get input dimension from the first batch
        input_dim = train_loader.dataset.num_node_features
        self.convs = nn.ModuleList()

        # Input Layer
        self.convs.append(GCNConv(input_dim, hidden_channels))

        # Hidden Layers
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))

        # Output Layer
        self.lin = nn.Linear(hidden_channels, self.num_tasks)

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index).relu()

        x = global_mean_pool(x, batch)
        return self.lin(x)


class GAT(BaseGNN):
    def __init__(self, train_loader, val_loader, hidden_channels, num_layers, heads=4):
        super(GAT, self).__init__(train_loader, val_loader)

        input_dim = train_loader.dataset.num_node_features
        self.convs = torch.nn.ModuleList()

        # Input Layer
        self.convs.append(GATConv(input_dim, hidden_channels, heads=heads, concat=True))

        # Hidden Layers
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels * heads, hidden_channels, heads=heads, concat=True))

        # Final Conv Layer
        self.convs.append(GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False))

        self.lin = torch.nn.Linear(hidden_channels, self.num_tasks)

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index).relu()
        x = global_mean_pool(x, batch)
        return self.lin(x)


class GIN(BaseGNN):
    def __init__(self, train_loader, val_loader, hidden_channels, num_layers):
        super(GIN, self).__init__(train_loader, val_loader)

        input_dim = train_loader.dataset.num_node_features
        self.convs = torch.nn.ModuleList()

        for i in range(num_layers):
            dim = input_dim if i == 0 else hidden_channels

            # GIN needs an MLP as its kernel
            mlp = nn.Sequential(
                nn.Linear(dim, hidden_channels),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU()
            )
            self.convs.append(GINConv(mlp))

        self.lin = nn.Linear(hidden_channels, self.num_tasks)

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index)  # GIN usually has ReLU inside the MLP
        x = global_mean_pool(x, batch)
        return self.lin(x)
