"""Step 5: accuracy, confusion matrix and errors."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from config import banner
from plots import save_confusion


def evaluate(y_test, y_pred, names):
    accuracy = accuracy_score(y_test, y_pred)

    banner("5. EVALUATION")
    print("Accuracy: %.2f%%" % (100 * accuracy))
    print("Correct : %d of %d unseen photos"
          % (np.sum(y_test == y_pred), len(y_test)))

    cm = confusion_matrix(y_test, y_pred)
    save_confusion(cm, names)

    errors = [(names[int(t)], names[int(p)]) for t, p in zip(y_test, y_pred) if t != p]
    print("Wrong: %d" % len(errors))
    for true_name, predicted_name in errors:
        print("   %s -> %s" % (true_name, predicted_name))

    return accuracy
