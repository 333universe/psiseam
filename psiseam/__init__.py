"""
PsiSeam (Ψ-Seam): Quadratic State-Evolution & Timing Router Engine.
Implements Ψ = M · R² under 3+1 holographic conservation (E + B + C + O = 1.0000).
"""

from .core import PsiSeamAnalyzer, PsiSeamKernel, PsiSeamNormalizer

__version__ = "0.1.0"
__all__ = [
    "PsiSeamKernel",
    "PsiSeamNormalizer",
    "PsiSeamAnalyzer",
]
