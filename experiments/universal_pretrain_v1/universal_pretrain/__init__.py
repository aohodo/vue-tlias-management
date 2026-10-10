"""Zero-intrusive universal pretraining package.

No legacy loader/model is imported until a factory function is explicitly called.
"""

def build_universal_datasets(*args, **kwargs):
    from .factory import build_universal_datasets as implementation
    return implementation(*args, **kwargs)


def build_universal_dataloaders(*args, **kwargs):
    from .factory import build_universal_dataloaders as implementation
    return implementation(*args, **kwargs)

__all__ = ["build_universal_datasets", "build_universal_dataloaders"]
