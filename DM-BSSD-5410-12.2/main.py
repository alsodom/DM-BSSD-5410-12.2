import numpy as np
import csv

from Perceptron import *


def load_data():
    iris = {}
    X = []
    y = []

    with open("penguins.csv", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            sp = (row.get("species") or "").strip()
            if sp == "Adelie":
                lab = 0
            elif sp == "Gentoo":
                lab = 1
            else:
                continue

            try:
                v1 = float(row["bill_length_mm"])
                v2 = float(row["bill_depth_mm"])
                v3 = float(row["flipper_length_mm"])
                v4 = float(row["body_mass_g"])
            except:
                continue

            X.append([v1, v2, v3, v4])
            y.append(lab)

    iris["data"] = np.array(X, dtype=float)
    iris["target"] = np.array(y, dtype=int)

    return type("IrisLike", (), iris)()
    #print(iris.feature_names)
    #print(iris.data[:4])
    #print(iris.data.shape)
    #print(iris.target_names)
    #print(iris.target[:4])

    #print('\n')
    #for _ in range(5):
    #    index = random.randint(0, iris.data.shape[0] - 1)
    #    name = iris.target_names[iris.target[index]]
    #    print("iris {0} and has the folowing measurments:".format(index, name))
    #    for i, j in zip(iris.feature_names, iris.data[index]):
    #        print(i, ':', j)
#end def load_data()


def sum_row(row):
    wsum = row[0] *-0.5 + row[1]*-0.42 + row[2]*0.68 + row[3]*0.22
    return wsum
#end def sum_row(row):

def average(data):
    size = data.shape[0]
    summ = 0
    for row in data:
        summ += sum_row(row)
    return summ / size

#end def average

def test(data, ans, tol):
    sum_res = 0
    for row in data:
        summ = sum_row(row)
        result = int(summ + tol > ans and summ - tol < ans)
        sum_res += result
        print(sum_res/len(data))

#end def test(data,ans, tol):

def old_main():
    iris = load_data()
    versic_idx = list(iris.target).index(1)
    sertosa = iris.data[:versic_idx]
    versic = iris.data[versic_idx:]

    sertosa_train = sertosa[:int(len(sertosa)*0.8)]
    sertosa_test = sertosa[int(len(sertosa)*0.8):]

    versic_train = versic[:int(len(versic)*0.8)]
    versic_test = versic[int(len(versic)*0.8):]

    print("s ave:", average(sertosa_train))
    print("v ave:", average(versic_train))

    print("---------sertosa-------------")
    print("Should be trues")
    test(sertosa_test, average(sertosa_train), 1)
    print("Should be trues")
    test(sertosa_train, average(sertosa_train), 1)
    print("Should be falses")
    test(versic_test, average(sertosa_train), 1)

    print("---------versic-------------")
    print("Should be trues")
    test(versic_test, average(versic_train), 1)
    print("Should be trues")
    test(versic_train, average(versic_train), 1)
    print("Should be falses")
    test(sertosa_test, average(versic_train), 1)

def main():
    iris = load_data()
    idx = np.arange(len(iris.data)); np.random.shuffle(idx)
    iris.data = iris.data[idx]; iris.target = iris.target[idx]
    train_data = iris.data[:int(len(iris.data)* 0.8)]
    test_data = iris.data[int(len(iris.data)* 0.8):]
    train_labels = iris.target[:int(len(iris.data)* 0.8)]
    test_labels = iris.target[int(len(iris.data)* 0.8):]

    classifier = Perceptron(learning_rate=0.25, n_iters=20)
    classifier.fit(train_data, train_labels)
    print("computed weights are:", classifier.weights)

    for i in range(len(test_labels)):
        print(classifier.predict(test_data[i]), test_labels[i])


#end def main():

if __name__ == '__main__':
    main()
#end def main()
