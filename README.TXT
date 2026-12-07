Assignment 2 - Comparing Three Classifiers on the Spambase Dataset

Group 28
    Thammineni Yashwitha Chowdary
    Bachala Santhan Kumar Reddy


1. Overview
    We compare three classifiers on the Spambase dataset:
        Naive Bayes (GaussianNB)
        Logistic Regression
        Random Forest

    They are compared on:
        1. Training time (computational performance)
        2. Accuracy
        3. F-measure (F1, with spam as the positive class)

    We use stratified 10-fold cross-validation. For each measure the program
    prints a table like Example 12.4 in Flach's book, the Friedman test like
    Example 12.8, and the Nemenyi test when the Friedman test is significant.
    We wrote the Friedman and Nemenyi tests ourselves, no library does them.


2. Files
    spam_comparison.py    the code
    spambase.data         the dataset from the UCI repository
    requirements.txt      the Python packages we used
    README.TXT            this file


3. Setup
    You need Python 3.10 or newer and these packages:
        numpy
        pandas
        scikit-learn

    Open a terminal in this folder and install them with:
        pip install -r requirements.txt

    (Optional) to keep them separate, make a virtual environment first:
        python -m venv venv
        venv\Scripts\activate          (Windows)
        source venv/bin/activate       (macOS / Linux)
        pip install -r requirements.txt


4. How to run
    Keep spambase.data in the same folder as spam_comparison.py, then run:
        python spam_comparison.py

    It takes less than a minute.


5. Output
    For each of the three measures the program prints:
        - the value and rank of each algorithm in every fold,
          followed by avg, stdev and avg rank
        - the Friedman test: average rank, the two sums of squares,
          the Friedman statistic and the critical value
        - the Nemenyi critical difference and the pairwise result,
          if the Friedman test finds a significant difference

    Accuracy and F1 are the same on every run because the random seed is
    fixed (42). Training times depend on the computer, so the seconds will
    be a bit different on your machine, but the ranking stays the same.
