"""Step 3: HOG feature extraction."""

import numpy as np


def hog_single(img, cell=8, bins=9):
    """HOG for one image, written from scratch with numpy.

    Steps:
      1. work out how fast the brightness changes across x and y (gradients)
      2. from those two numbers get the edge strength and its direction
      3. split the face into 8x8 cells
      4. in each cell, count how much edge strength points in each of 9 directions
      5. normalise, so bright and dark photos give comparable numbers
    """
    grad_y, grad_x = np.gradient(img)
    magnitude = np.hypot(grad_x, grad_y)
    angle = np.degrees(np.arctan2(grad_y, grad_x)) % 180.0   # 0..180, direction only

    cells_y, cells_x = img.shape[0] // cell, img.shape[1] // cell
    histogram = np.zeros((cells_y, cells_x, bins))

    bin_index = np.minimum((angle / (180.0 / bins)).astype(int), bins - 1)

    for i in range(cells_y):
        for j in range(cells_x):
            rows = slice(i * cell, (i + 1) * cell)
            cols = slice(j * cell, (j + 1) * cell)
            cell_magnitude = magnitude[rows, cols]
            cell_bins = bin_index[rows, cols]
            for b in range(bins):
                histogram[i, j, b] = cell_magnitude[cell_bins == b].sum()

    histogram = np.sqrt(histogram)                 # compress the very strong edges
    vector = histogram.ravel()
    return vector / (np.linalg.norm(vector) + 1e-8)


def hog_features(gray_images):
    return np.array([hog_single(img) for img in gray_images])
