"""Optional disjoint categorical pairs. Only the current fill set can be paired."""
import torch
from torch import nn


def mutual_pairs(active, neighbors):
    """Match reciprocal first available neighbors. Return batch, i, j and both edge slots."""
    batch, length = active.shape
    ids = torch.arange(length, device=active.device)[None, :]
    batch_ids = torch.arange(batch, device=active.device)[:, None]
    graph = neighbors.expand(batch, -1, -1)
    allowed = active[batch_ids[:, :, None], graph] & (graph != ids[:, :, None])
    slot = allowed.int().argmax(-1)
    partner = graph.gather(2, slot[..., None]).squeeze(-1)
    partner = torch.where(active & allowed.any(-1), partner, ids)
    paired = (partner > ids) & (partner.gather(1, partner) == ids)
    b, i = paired.nonzero(as_tuple=True)
    j = partner[b, i]
    return b, i, j, slot[b, i], slot[b, j]


class PairHead(nn.Module):
    """Residual joint scores on static projected edges, independent of checkpoint state."""

    def __init__(self, hidden=192, classes=20, width=32):
        super().__init__()
        self.classes = classes
        self.net = nn.Sequential(nn.Linear(hidden, width), nn.SiLU(), nn.Linear(width, classes**2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, forward_edge, reverse_edge):
        size = self.classes
        both = self.net(torch.stack((forward_edge, reverse_edge))).unflatten(-1, (size, size))
        interaction = (both[0] + both[1].transpose(-1, -2)) * 0.5
        # Remove row and column offsets so the head cannot just relearn unary biases.
        centered = interaction - interaction.mean(-1, keepdim=True)
        return centered - centered.mean(-2, keepdim=True)

    def draw(self, scores, active, encoded, generator, mode):
        """One parallel draw per pair, all unmatched positions retain categorical sampling."""
        _, edges, neighbors, _, _ = encoded
        b, i, j, ij, ji = mutual_pairs(active, neighbors)
        singles = active.clone()
        singles[b, i] = False
        singles[b, j] = False
        result = torch.empty_like(active, dtype=torch.long)
        result[singles] = torch.multinomial(scores[singles].softmax(-1), 1, generator=generator).flatten()
        if not i.numel():
            return result[active]
        # sample_v2 shares the same single input graph across all its samples.
        joint = self(edges[0, i, ij].float(), edges[0, j, ji].float())
        joint = joint + scores[b, i, :, None] + scores[b, j, None, :]
        if mode == "marginal":
            # Same two marginals, but independent draws within each block.
            joint = joint.logsumexp(-1, keepdim=True) + joint.logsumexp(-2, keepdim=True)
        draw = torch.multinomial(joint.flatten(1).softmax(-1), 1, generator=generator).flatten()
        result[b, i], result[b, j] = draw // self.classes, draw % self.classes
        return result[active]
