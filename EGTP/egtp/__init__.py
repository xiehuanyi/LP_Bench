"""
egtp – Entropy-Guided Token Pooling for LLM Output Length Prediction
=====================================================================
Public API:

    from egtp import EGTPHead, EGTPFeatureExtractor, EGTPPredictor, EGTPTrainer
"""

from egtp.model import EGTPHead
from egtp.feature_extractor import EGTPFeatureExtractor
from egtp.trainer import EGTPTrainer
from egtp.predictor import EGTPPredictor

__all__ = [
    "EGTPHead",
    "EGTPFeatureExtractor",
    "EGTPTrainer",
    "EGTPPredictor",
]
