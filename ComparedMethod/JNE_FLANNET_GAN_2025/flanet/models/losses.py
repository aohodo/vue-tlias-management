import torch
import torch.nn.functional as F


def discriminator_lsgan_loss(real_score, fake_score):
    return 0.5 * (torch.mean((real_score - 1.0) ** 2) + torch.mean(fake_score ** 2))


def generator_adv_lsgan_loss(fake_score):
    return torch.mean((fake_score - 1.0) ** 2)


def sdd_loss(clean_feat, denoised_feat, eps: float = 1e-6):
    """Practical SDD/DPP-style loss from discriminator intermediate features.

    For a batch, flatten each sample's feature map, L2-normalize, construct
    sample-similarity kernels K = Phi Phi^T, then align eigen spectra/vectors.
    Uses small batch matrices; reduce batch size if eigen decomposition is heavy.
    """
    b = clean_feat.shape[0]
    c = F.normalize(clean_feat.flatten(1), dim=1)
    d = F.normalize(denoised_feat.flatten(1), dim=1)
    kc = c @ c.t()
    kd = d @ d.t()
    kc = kc + eps * torch.eye(b, device=kc.device, dtype=kc.dtype)
    kd = kd + eps * torch.eye(b, device=kd.device, dtype=kd.dtype)
    eval_c, evec_c = torch.linalg.eigh(kc)
    eval_d, evec_d = torch.linalg.eigh(kd)
    eig_l2 = (eval_d - eval_c).pow(2)
    eval_d_norm = (eval_d - eval_d.min()) / (eval_d.max() - eval_d.min() + eps)
    cos = F.cosine_similarity(evec_d, evec_c, dim=0).abs()
    return torch.relu((eig_l2 - eval_d_norm * cos).sum())


def generator_total_loss(denoised, clean, fake_score, clean_feat=None, denoised_feat=None, alpha=0.05, beta=0.3):
    mse = F.mse_loss(denoised, clean)
    adv = generator_adv_lsgan_loss(fake_score)
    if clean_feat is not None and denoised_feat is not None and beta > 0:
        sdd = sdd_loss(clean_feat, denoised_feat)
    else:
        sdd = denoised.new_tensor(0.0)
    total = mse + alpha * adv + beta * sdd
    return total, {"mse": float(mse.detach().cpu()), "adv": float(adv.detach().cpu()), "sdd": float(sdd.detach().cpu())}
