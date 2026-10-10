import torch.nn as nn

class TCA(nn.Module):
    def __init__(self, input_dim, condition_dim):
        super(TCA,self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(condition_dim, input_dim * 2),
            nn.GELU(),
            nn.Linear(input_dim * 2, input_dim * 2)
        )

    def forward(self, x, t): #alpha  ->t  ##加入非线性成分后效果改善很明显
        film = self.mlp(t)  # [B, 2C]
        gamma, beta = film.chunk(2, dim=-1)
        y = gamma * x + beta
        return y
    




# class TCA(nn.Module):
#     def __init__(self, input_dim, condition_dim):
#         super(TCA, self).__init__()
#         self.mlp = nn.Sequential(
#             nn.Linear(condition_dim, input_dim * 2),
#             nn.GELU(),
#             nn.Linear(input_dim * 2, input_dim * 2)
#         )
#         nn.init.zeros_(self.mlp[-1].weight)
#         nn.init.zeros_(self.mlp[-1].bias)

#     def forward(self, x, t):
#         film = self.mlp(t)
#         gamma, beta = film.chunk(2, dim=-1)
#         return x * (1.0 + gamma) + beta