import timm

def create_swinv1(backbone_cfg):
    model = timm.create_model(
        backbone_cfg.timm_name,
        in_chans=backbone_cfg.input_channels,
        img_size=backbone_cfg.image_size,
        features_only=True,
    )

    return model