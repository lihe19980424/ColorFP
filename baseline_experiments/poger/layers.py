"""Apache-2.0: POGER upstream/POGER/utils/functions.py MLP."""
from torch import nn

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, dropout):
        super().__init__()
        layers=[]
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(input_dim,hidden_dim),nn.ReLU(),nn.Dropout(dropout)])
            input_dim=hidden_dim
        layers.append(nn.Linear(input_dim,output_dim))
        self.mlp=nn.Sequential(*layers)

    def forward(self,x):
        return self.mlp(x)
