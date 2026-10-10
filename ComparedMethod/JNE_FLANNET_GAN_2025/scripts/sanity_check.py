import torch
from flanet.models.flanet import FLANetGenerator, PatchDiscriminator

x = torch.randn(2, 19, 512)
G = FLANetGenerator(in_ch=19, seq_len=512, base_channels=32, ssafe_blocks=1)
D = PatchDiscriminator(in_ch=19, base=16)
y = G(x)
score, feat = D(y, return_features=True)
print('input:', x.shape)
print('output:', y.shape)
print('disc score:', score.shape, 'feat:', feat.shape)
assert y.shape == x.shape
