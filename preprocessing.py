"""Step 2: preprocessing."""


def to_grayscale(rgb_images):
    """One brightness value per pixel, instead of three colour values."""
    return (0.299 * rgb_images[:, :, :, 0]
            + 0.587 * rgb_images[:, :, :, 1]
            + 0.114 * rgb_images[:, :, :, 2])
