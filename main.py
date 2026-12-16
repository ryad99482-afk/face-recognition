"""
Pattern Recognition Project - Celebrity Face Recognition

Run:  python main.py
"""

import numpy as np
from sklearn.model_selection import train_test_split

from config import banner
from data_loader import load_data
from preprocessing import to_grayscale
from features import hog_features
from classifier import train_svm
from evaluation import evaluate
from plots import save_samples, save_hog_example
from demo import run_demo


def main():
    # 1. Data acquisition
    rgb, rgb_hd, y, names = load_data()

    banner("1. DATA ACQUISITION")
    print("Photos : %d" % rgb.shape[0])
    print("Size   : %dx%d pixels, colour" % (rgb_hd.shape[1], rgb_hd.shape[2]))
    print("People : %d" % len(names))
    for i, name in enumerate(names):
        print("   %-22s %3d photos" % (name, int(np.sum(y == i))))
    save_samples(rgb_hd, y, names)

    # 2. Preprocessing
    gray = to_grayscale(rgb)

    (X_train, X_test, y_train, y_test,
     rgb_train, rgb_test, rgbhd_train, rgbhd_test) = train_test_split(
        gray, y, rgb, rgb_hd, test_size=0.30, random_state=42, stratify=y
    )

    banner("2. PREPROCESSING")
    print("Colour photos converted to grayscale (%dx%d)."
          % (gray.shape[1], gray.shape[2]))
    print("Training photos: %d" % X_train.shape[0])
    print("Test photos    : %d" % X_test.shape[0])

    # 3. Feature extraction
    X_train_hog = hog_features(X_train)
    X_test_hog = hog_features(X_test)

    banner("3. FEATURE EXTRACTION (HOG)")
    print("%d pixels per face -> %d HOG features"
          % (gray.shape[1] * gray.shape[2], X_train_hog.shape[1]))
    print("Each feature counts how strong the edges are in one direction,")
    print("inside one small 8x8 cell of the face. HOG is implemented here")
    print("from scratch with numpy, so no extra image library is needed.")

    # Show what HOG actually sees, for one face.
    save_hog_example(X_train[0])

    # 4. Classification
    svm = train_svm(X_train_hog, y_train)
    y_pred = svm.predict(X_test_hog)

    banner("4. CLASSIFICATION (SVM)")
    print("Trained on %d photos, tested on %d it had never seen."
          % (X_train_hog.shape[0], X_test_hog.shape[0]))

    # 5. Evaluation
    accuracy = evaluate(y_test, y_pred, names)

    # 6. Try it
    run_demo(svm, X_test_hog, y_test, rgbhd_test, rgb_hd, y, names)

    banner("SUMMARY")
    print("Dataset       : %d colour photos of %d famous people"
          % (rgb.shape[0], len(names)))
    print("Feature step  : HOG -> %d features per face" % X_train_hog.shape[1])
    print("Classifier    : Support Vector Machine")
    print("Test accuracy : %.2f%%" % (100 * accuracy))
    print("\nFigures written: celebs_samples.png, celebs_hog.png, "
          "celebs_confusion.png, celebs_last_recognition.png")


if __name__ == "__main__":
    main()
