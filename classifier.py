"""Step 4: the Support Vector Machine."""

from sklearn.svm import SVC


def train_svm(X_train, y_train):
    svm = SVC(C=10, gamma="scale")
    svm.fit(X_train, y_train)
    return svm
