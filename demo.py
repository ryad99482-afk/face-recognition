"""Step 6: interactive demo."""

import numpy as np

from config import banner
from plots import show_result


def run_demo(svm, X_test_hog, y_test, rgbhd_test, rgb_hd, y, names):
    banner("6. TRY IT: GIVE THE SYSTEM A PHOTO")
    print("Type a number from 0 to %d, press Enter for a random photo, or q to stop."
          % (len(y_test) - 1))

    while True:
        try:
            choice = input("\nPhoto number: ").strip()
        except EOFError:
            break

        if choice.lower() in ("q", "quit", "exit"):
            print("Done.")
            break

        if choice == "":
            index = int(np.random.randint(len(y_test)))
        else:
            try:
                index = int(choice)
            except ValueError:
                print("Type a number, or press Enter, or q.")
                continue
            if index < 0 or index >= len(y_test):
                print("Pick a number between 0 and %d." % (len(y_test) - 1))
                continue

        predicted = int(svm.predict(X_test_hog[index].reshape(1, -1))[0])
        true_person = int(y_test[index])

        print("   True      : %s" % names[true_person])
        print("   Predicted : %s" % names[predicted])
        print("   Verdict   : %s" % ("correct" if predicted == true_person else "WRONG"))

        show_result(index, predicted, true_person,
                    rgbhd_test, rgb_hd, y, names)
