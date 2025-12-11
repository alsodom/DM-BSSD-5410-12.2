from sklearn.datasets import load_iris


from Perceptron import *


def load_data():
    iris = load_iris()

    cutoff = list(iris.target).index(2)
    #throwaway data and labels after cutoff
    iris.data = iris.data[:cutoff]
    iris.target = iris.target[:cutoff]
    return iris

    #print(iris.feature_names)
    #print(iris.data[:4])  # first 4 iris measurements
    #print(iris.data.shape)
    #print(iris.target_names)
    #print(iris.target[:4])  # first 4 iris labels

    #print('\n')
    # pick 5 irises at random and print their data
    #for _ in range(5):
    #    index = random.randint(0, iris.data.shape[0] - 1)
    #    name = iris.target_names[iris.target[index]]
    #    print("iris {0} and has the folowing measurments:".format(index, name))
    #    for i, j in zip(iris.feature_names, iris.data[index]):
    #        print(i, ':', j)
#end def load_data()


def sum_row(row):
    #assumes row of lenght 4 is constant
    #calculate weighted sum
    wsum = row[0] *-0.5 + row[1]*-0.42 + row[2]*0.68 + row[3]*0.22
    #return sum(row)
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
        #prints accurat percentage. if should be fals then 0.0 will be 100%
        #print(result)
        print(sum_res/len(data))

#end def test(data,ans, tol):

def old_main():
    iris = load_data()
    #find where types of change
    versic_idx = list(iris.target).index(1)
    #separate all sertosa and versic types
    sertosa = iris.data[:versic_idx]
    versic = iris.data[versic_idx:]

    #first 80 percent to train on
    sertosa_train = sertosa[:int(len(sertosa)*0.8)]
    #remaining 20% to test with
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
    train_data = iris.data[:int(len(iris.data)* 0.8)]
    test_data = iris.data[int(len(iris.data)* 0.8):]
    train_labels = iris.target[:int(len(iris.data)* 0.8)]
    test_labels = iris.target[int(len(iris.data)* 0.8):]
    #versic_train = versic[int(len(versic)*0.8)]
    #versic_test = versic[int(len(versic(int(versic)*0.8):]

    classifier = Perceptron(learning_rate=0.25, n_iters=20)
    classifier.fit(train_data, train_labels)
    print("computed weights are:", classifier.weights)

    for i in range(len(test_labels)):
        print(classifier.predict(test_data[i]), test_labels[i])



    # find where types of change
    #versic_idx = list(iris.target).index(1)
    # separate all sertosa and versic types
    #sertosa = iris.[:versic_idx]
    #versic = iris.data[versic_idx:]

    # first 80 percent to train on
    #sertosa_train = sertosa[:int(len(sertosa) * 0.8)]
    # remaining 20% to test with
    #sertosa_test = sertosa[int(len(sertosa) * 0.8):]

    #versic_train = versic[:int(len(versic) * 0.8)]
    #versic_test = versic[int(len(versic) * 0.8):]



#end def main():

#end def main
if __name__ == '__main__':
    #old_main()
    main()
#end def main()
