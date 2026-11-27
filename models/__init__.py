"""Core neural backbone components shared with VigiLens V2."""

from models.anomaly_model import VigiLensModel
from models.feature_extractor import IRFeatureExtractor, RGBFeatureExtractor, ResNet50FeatureExtractor
from models.fusion import ModalityAwareFusion
from models.temporal_lstm import TemporalModel

__all__ = [
    "IRFeatureExtractor",
    "ModalityAwareFusion",
    "RGBFeatureExtractor",
    "ResNet50FeatureExtractor",
    "TemporalModel",
    "VigiLensModel",
]
