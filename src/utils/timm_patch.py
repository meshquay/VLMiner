#!/usr/bin/env python3
"""
Compatibility patch for timm library to add missing ImageNetInfo class
"""

import timm.data

# Create a simple ImageNetInfo class that mimics the expected interface
class ImageNetInfo:
    """Compatibility class for ImageNet dataset information"""
    
    def __init__(self, default_pool=None, **kwargs):
        self.default_pool = default_pool or "avg"
    
    @classmethod
    def from_config(cls, config):
        return cls()

# Add the ImageNetInfo class to timm.data
timm.data.ImageNetInfo = ImageNetInfo

# Also create the infer_imagenet_subset function if it doesn't exist
def infer_imagenet_subset(model_name):
    """Compatibility function for imagenet subset inference"""
    return None

if not hasattr(timm.data, 'infer_imagenet_subset'):
    timm.data.infer_imagenet_subset = infer_imagenet_subset

print("[OK] Timm compatibility patch applied successfully") 