"""Spot segmentation with U-Net or DeepLabV3-ResNet50 (needs the `seg` extra: torch, torchvision).

Nothing is imported here, so that `import ed_pattern_indexer` stays light:

    from ed_pattern_indexer.segmentation.data import to_gray             # numpy only
    from ed_pattern_indexer.segmentation.models import UNet, DeepLabV3R50, load_model
    from ed_pattern_indexer.segmentation.train import predict, evaluate
"""
