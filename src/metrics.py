"""FID, category accuracy and diversity in our own classifier's feature space.

These FIDs do not use Inception features, so compare them only with each other.
"""
import torch


def _sqrt_psd(m):
    vals, vecs = torch.linalg.eigh(m)
    return (vecs * vals.clamp(min=0).sqrt()) @ vecs.T


def fid(a, b):
    """Frechet distance between Gaussians fitted to two feature sets."""
    a, b = a.double(), b.double()
    ca, cb = torch.cov(a.T), torch.cov(b.T)
    ra = _sqrt_psd(ca)
    cross = torch.linalg.eigvalsh(ra @ cb @ ra).clamp(min=0).sqrt().sum()
    return ((a.mean(0) - b.mean(0)).square().sum()
            + ca.trace() + cb.trace() - 2 * cross).item()


def accuracy(pred, y):
    return (pred == y).float().mean().item()


def diversity(feats, y):
    """Mean feature distance between pairs of the same class, over classes."""
    return torch.stack([torch.pdist(feats[y == c]).mean() for c in y.unique()]).mean().item()
