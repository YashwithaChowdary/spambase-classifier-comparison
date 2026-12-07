"""
Comparison of Learning Algorithms on the Spambase Dataset
Group 28:
    1.Thammineni Yashwitha Chowdary
    2.Bachala Santhan Kumar Reddy

We compare Naive Bayes, Logistic Regression and Random Forest with
stratified 10-fold cross validation on training time, accuracy and F1.
The Friedman and Nemenyi tests are written by us, no library is used for them.
"""
import os
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# read the dataset (no header, the last column is the label: 1 = spam, 0 = not spam)
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spambase.data")
data = pd.read_csv(path, header=None)
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# quick look at how many spam and non-spam emails there are
print("number of emails:", len(y))
print("spam:", sum(y), " not spam:", len(y) - sum(y))

# the three classifiers we compare
# LR gets a StandardScaler first (inside a pipeline, so it is only fitted on the
# training part of each fold). NB and RF work fine on the raw values.
def make_models():
    nb = GaussianNB()
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
    return {"NB": nb, "LR": lr, "RF": rf}

algos = ["NB", "LR", "RF"]

# lists to save the result of every fold
times = {"NB": [], "LR": [], "RF": []}
accs = {"NB": [], "LR": [], "RF": []}
f1s = {"NB": [], "LR": [], "RF": []}

# stratified 10-fold cross validation, so every fold keeps the same spam ratio
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

fold = 1
for train, test in kf.split(X, y):
    models = make_models()   # fresh, untrained models for every fold
    for name in algos:
        model = models[name]

        # only the training (fit) is timed, as the task asks for training time
        t0 = time.perf_counter()
        model.fit(X[train], y[train])
        t1 = time.perf_counter()

        # predict the test fold and save time, accuracy and F1 (spam = positive class)
        pred = model.predict(X[test])

        times[name].append(t1 - t0)
        accs[name].append(accuracy_score(y[test], pred))
        f1s[name].append(f1_score(y[test], pred))

    print("fold", fold, "finished")
    fold += 1

# ranks the algorithms inside one fold: 1 = best, 3 = worst
# for time smaller is better, so we flip the sign first
# if two values are equal they share the average rank (e.g. 1.5 and 1.5)
def get_ranks(values, bigger_is_better):
    if not bigger_is_better:
        values = [-v for v in values]
    ranks = []
    for v in values:
        better = 0
        equal = 0
        for other in values:
            if other > v:
                better += 1
            elif other == v:
                equal += 1
        ranks.append(better + (equal + 1) / 2)
    return ranks

# Friedman test, the same way as Example 12.8 in Flach:
#   R      = (k + 1) / 2, the average rank if all algorithms were equal
#   part1  = n * sum_j (R_j - R)^2
#   part2  = 1 / (n(k-1)) * sum_ij (R_ij - R)^2
#   Friedman statistic = part1 / part2
def friedman(rank_table):
    n = len(rank_table)
    k = len(rank_table[0])
    avg_rank = np.mean(rank_table, axis=0)
    R = (k + 1) / 2

    part1 = n * sum((r - R) ** 2 for r in avg_rank)
    part2 = 0
    for row in rank_table:
        for r in row:
            part2 += (r - R) ** 2
    part2 = part2 / (n * (k - 1))

    return avg_rank, R, part1, part2, part1 / part2


# prints everything for one measure: the table, the Friedman test and,
# if the Friedman test is significant, the Nemenyi test
def show_results(title, results, bigger_is_better):
    print()
    print("-" * 55)
    print(title)
    print("-" * 55)

    # table like Example 12.4 in Flach: value with the rank in brackets for every fold
    rank_table = []
    print("fold".ljust(8), "NB".rjust(14), "LR".rjust(14), "RF".rjust(14))
    for i in range(10):
        row = [results[a][i] for a in algos]
        r = get_ranks(row, bigger_is_better)
        rank_table.append(r)
        line = str(i + 1).ljust(8)
        for j in range(3):
            line += ("%.4f (%g)" % (row[j], r[j])).rjust(15)
        print(line)

    # last rows of the table: average, standard deviation and average rank
    rank_table = np.array(rank_table)
    print("avg".ljust(8), *["%14.4f" % np.mean(results[a]) for a in algos])
    print("stdev".ljust(8), *["%14.4f" % np.std(results[a], ddof=1) for a in algos])
    print("avg rank".ljust(8), *["%14.1f" % m for m in rank_table.mean(axis=0)])

    # Friedman test, compared with the critical value from the table
    avg_rank, R, part1, part2, stat = friedman(rank_table)
    critical = 6.2   # k = 3, n = 10, alpha = 0.05 (table value)

    print("\nFriedman test")
    print("average rank R =", R)
    print("n * sum(R_j - R)^2 =", round(part1, 2))
    print("1/(n(k-1)) * sum(R_ij - R)^2 =", round(part2, 2))
    print("Friedman statistic =", round(stat, 2))
    print("critical value =", critical)

    # only go on to the Nemenyi test when the Friedman test says there is a difference
    if stat > critical:
        print("-> significant difference, doing the Nemenyi test")
    else:
        print("-> no significant difference, Nemenyi test not needed")
        return

    # Nemenyi test: CD = q * sqrt(k(k+1) / (6n)), with q = 2.343 for k = 3 at alpha = 0.05
    # two algorithms are significantly different if their average ranks differ by more than CD
    q = 2.343
    k, n = 3, 10
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    print("\nNemenyi critical difference CD =", round(cd, 3))

    pairs = [(0, 1), (0, 2), (1, 2)]
    for a, b in pairs:
        diff = abs(avg_rank[a] - avg_rank[b])
        if diff > cd:
            print(algos[a], "vs", algos[b], ": difference", diff, "> CD, significant")
        else:
            print(algos[a], "vs", algos[b], ": difference", diff, "<= CD, not significant")


# run the analysis for the three measures
show_results("Training time (seconds) - lower is better", times, False)
show_results("Accuracy - higher is better", accs, True)
show_results("F1 score - higher is better", f1s, True)