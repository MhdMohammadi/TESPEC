
def normalize_patch(images):
    mean = images.mean(dim=-1, keepdim=True)
    var = images.var(dim=-1, keepdim=True)
    normalized_images = (images - mean) / (var + 1.0e-6) ** 0.5
    return normalized_images
    

