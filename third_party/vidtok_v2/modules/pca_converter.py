import torch
import numpy as np
from sklearn.decomposition import PCA

class FeatureToPCAConverter:
    def __init__(self):
        self.pca = None
        self.fitted = False
    
    def convert_to_rgb(self, features):
        """
        Convert features [B, C, T, H, W] to RGB [B, 3, T, H, W] using PCA
        """
        with torch.no_grad():
            B, C, T, H, W = features.shape
            device = features.device
            
            # Fit PCA on first call
            if not self.fitted:
                # Reshape for PCA fitting
                features_flat = features.permute(0, 2, 3, 4, 1).reshape(-1, C).cpu().numpy()
                self.pca = PCA(n_components=3)
                self.pca.fit(features_flat)
                self.fitted = True
                print(f"PCA fitted - Variance explained: {self.pca.explained_variance_ratio_.sum():.3f}")
            
            # Transform to 3D
            features_flat = features.permute(0, 2, 3, 4, 1).reshape(-1, C).cpu().numpy()
            pca_features = self.pca.transform(features_flat)
            
            # Back to tensor
            pca_tensor = torch.from_numpy(pca_features).float().to(device)
            rgb_features = pca_tensor.reshape(B, T, H, W, 3).permute(0, 4, 1, 2, 3)  # [B, 3, T, H, W]
            
            # Normalize to [0, 1]
            rgb_min = rgb_features.view(B, 3, -1).min(dim=2, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
            rgb_max = rgb_features.view(B, 3, -1).max(dim=2, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
            rgb_features = (rgb_features - rgb_min) / (rgb_max - rgb_min + 1e-8)
            
            return rgb_features

# Global converter instance
_pca_converter = FeatureToPCAConverter()

def convert_feature_to_rgb(features):
    """Helper function to convert features to RGB"""
    return _pca_converter.convert_to_rgb(features)