"""Step 1: load the photos."""

import os

import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people, get_data_home

from config import WANTED


def lfw_paths(data_folder, min_faces=10):
    """The photo files of LFW, in exactly the order fetch_lfw_people returns
    them, so a picture on screen is the very photo the model was given."""
    person_names, file_paths = [], []
    for person_name in sorted(os.listdir(data_folder)):
        folder_path = os.path.join(data_folder, person_name)
        if not os.path.isdir(folder_path):
            continue
        paths = [os.path.join(folder_path, f)
                 for f in sorted(os.listdir(folder_path))]
        if len(paths) >= min_faces:
            person_names.extend([person_name.replace("_", " ")] * len(paths))
            file_paths.extend(paths)

    paths = np.array(file_paths)
    order = np.arange(len(paths))
    np.random.RandomState(42).shuffle(order)      # same shuffle as sklearn
    return paths[order]


def load_data():
    # ------------------------------------------------------------------
    # 1. DATA ACQUISITION
    # LFW is a real photo collection of public figures, taken in the wild:
    # different lighting, angles, ages, expressions and backgrounds.
    # ------------------------------------------------------------------
    lfw = fetch_lfw_people(min_faces_per_person=10, resize=0.5, color=True)
    all_names = list(lfw.target_names)

    keep = [all_names.index(name) for name in WANTED]
    mask = np.isin(lfw.target, keep)
    rgb = lfw.images[mask]                       # colour photos, H x W x 3

    # The very same photos again at their full 250x250 size, read straight
    # from the files on disk. These are used only for the pictures on screen;
    # the model still learns from the cropped, half-size version, so every
    # number below stays exactly as it was.
    lfw_dir = os.path.join(get_data_home(), "lfw_home", "lfw_funneled")
    rgb_hd = np.stack([
        np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        for path in lfw_paths(lfw_dir, min_faces=10)[mask]
    ])
    labels = np.array([keep.index(t) for t in lfw.target[mask]])
    names = list(WANTED)
    y = labels

    return rgb, rgb_hd, y, names
