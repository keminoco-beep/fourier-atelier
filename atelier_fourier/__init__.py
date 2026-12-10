"""Atelier Fourier: reconstruct a reference using an ordered score of brush strokes."""
__version__ = "1.1.0"

def paint(*args, **kwargs):
    from .pipeline import paint as run
    return run(*args, **kwargs)
