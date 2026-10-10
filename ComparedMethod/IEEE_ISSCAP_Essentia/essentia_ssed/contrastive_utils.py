import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = float(temperature)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, queries: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        batch_size = queries.shape[0]
        neg_num = negatives.shape[0]

        queries = F.normalize(queries.reshape(batch_size, -1), dim=1)
        positives = F.normalize(positives.reshape(batch_size, -1), dim=1)
        negatives = F.normalize(negatives.reshape(neg_num, -1), dim=1)

        pos_scores = torch.sum(queries * positives, dim=1) / self.temperature
        neg_scores = torch.mm(queries, negatives.t()) / self.temperature
        logits = torch.cat((pos_scores.unsqueeze(1), neg_scores), dim=1)
        targets = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        return self.criterion(logits, targets)
