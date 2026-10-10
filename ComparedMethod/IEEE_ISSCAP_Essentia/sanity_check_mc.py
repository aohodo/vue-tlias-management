import torch
from essentia_ssed import UnetNKDMSem, GaussianDiffusionE2ELoss, ContrastiveSemanticTFMulti

B, C, L = 1, 19, 64
clean = torch.randn(B, C, L)
noisy = clean + 0.1 * torch.randn_like(clean)
semantic_net = ContrastiveSemanticTFMulti(signal_length=L, input_channels=C)
semantic = semantic_net(noisy)
model = UnetNKDMSem(
    dim=4,
    signal_length=L,
    dim_mults=(1, 2),
    channels=C,
    latent_diffusion=True,
    attn_heads=1,
    attn_dim_head=4,
    resnet_block_groups=1,
)
diffusion = GaussianDiffusionE2ELoss(model, signal_length=L, timesteps=4, sampling_timesteps=2)
noise, pred_noise = diffusion.contrastive_forward(noisy, clean, semantic)
pred = diffusion.contrastive_sample(noisy, semantic)
print('semantic:', tuple(semantic.shape))
print('noise:', tuple(noise.shape))
print('pred_noise:', tuple(pred_noise.shape))
print('sample:', tuple(pred.shape))
