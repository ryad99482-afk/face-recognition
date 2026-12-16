"""All the pictures: the figures saved to disk and shown on screen."""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# Use a real window when one is available, otherwise fall back to files only.
try:
    matplotlib.use("TkAgg")
except Exception:
    matplotlib.use("Agg")


def save_samples(rgb_hd, y, names):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    for ax, i in zip(axes.ravel(), range(len(names))):
        ax.imshow(rgb_hd[np.where(y == i)[0][0]])
        ax.set_title(names[i], fontsize=9)
        ax.axis("off")
    fig.suptitle("One photo of each person")
    fig.tight_layout()
    fig.savefig("celebs_samples.png", dpi=160)
    plt.close(fig)


def save_hog_example(sample):
    grad_y, grad_x = np.gradient(sample)
    edges = np.hypot(grad_x, grad_y)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].imshow(sample, cmap="gray")
    axes[0].set_title("The face, in grayscale")
    axes[0].axis("off")
    axes[1].imshow(edges, cmap="gray")
    axes[1].set_title("What HOG works on: edge strength")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig("celebs_hog.png", dpi=160)
    plt.close(fig)


def save_confusion(cm, names):
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion matrix")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(image)
    fig.tight_layout()
    fig.savefig("celebs_confusion.png", dpi=160)
    plt.close(fig)


def show_result(index, predicted, true_person, rgbhd_test, rgb_hd, y, names):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].imshow(rgbhd_test[index])
    axes[0].set_title("Photo given to the system")
    axes[0].axis("off")
    axes[1].imshow(rgb_hd[np.where(y == predicted)[0][0]])
    axes[1].set_title("Closest match: %s" % names[predicted])
    axes[1].axis("off")
    fig.suptitle("Predicted %s   |   true %s   |   %s"
                 % (names[predicted], names[true_person],
                    "correct" if predicted == true_person else "WRONG"),
                 fontsize=13)
    fig.tight_layout()
    fig.savefig("celebs_last_recognition.png", dpi=160)
    print("   Close the picture window to try another photo.")
    try:
        plt.show(block=True)
    except Exception:
        print("   (open celebs_last_recognition.png to see the photo)")
    plt.close(fig)
