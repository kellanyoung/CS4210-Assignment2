#-------------------------------------------------------------------------
# AUTHOR: Kellan Young
# FILENAME: decision_tree_2.py
# SPECIFICATION: Train and test decision trees using 3 training sets.
# FOR: CS 4210- Assignment #2
# TIME SPENT: 40 minutes
#-----------------------------------------------------------*/
#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM
#Importing some Python libraries
from sklearn import tree
import pandas as pd
dataSets = ['contact_lens_training_1.csv', 'contact_lens_training_2.csv',
            'contact_lens_training_3.csv']
#Reading the test data in a csv file using pandas
dbTest = []
df_test = pd.read_csv('contact_lens_test.csv')

for _, row in df_test.iterrows():
    dbTest.append(row.tolist())

for ds in dataSets:

    dbTraining = []
    X = []
    Y = []
    #Reading the training data in a csv file using pandas
    # --> add your Python code here
    df_Training = pd.read_csv(ds)
    for _, row in df_Training.iterrows():
        dbTraining.append(row.tolist())

    #Transform the original categorical training features to numbers and add to the 4D array X.
    #For instance Young = 1, Prepresbyopic = 2, Presbyopic = 3, X = [[1, 1, 1, 1], [2, 2, 2, 2], ...]]
    #--> add your Python code here
    age_map = {"Young":1, "Prepresbyopic":2, "Presbyopic":3}
    spec_map = {"Myope":1, "Hypermetrope":2}
    astig_map = {"No":1, "Yes":2}
    tear_map = {"Reduced":1, "Normal":2}
    class_map = {"Yes":1, "No":2}

    for data in dbTraining:
        X.append([
            age_map[data[0]],
            spec_map[data[1]],
            astig_map[data[2]],
            tear_map[data[3]],
        ])

    #Transform the original categorical training classes to numbers and add to the vector Y.
    #For instance Yes = 1 and No = 2, Y = [1, 1, 2, 2, ...]
    #--> add your Python code here
        Y.append(class_map[data[4]])

    totalAccuracy = 0

    #Loop your training and test tasks 10 times here
    for i in range (10):

        # fitting the decision tree to the data using entropy as your impurity measure and maximum depth = 5
        # --> addd your Python code here
        clf = tree.DecisionTreeClassifier(criterion="entropy", max_depth = 5)
        clf.fit(X, Y)
        correct = 0

        #Read the test data and add this data to dbTest
        #--> add your Python code here
        for data in dbTest:
            #Transform the features of the test instances to numbers following the same strategy done during training,
            #and then use the decision tree to make the class prediction. For instance: class_predicted = clf.predict([[3, 1, 2, 1]])[0]
            #where [0] is used to get an integer as the predicted class label so that you can compare it with the true label
            #--> add your Python code here
            testInstance = [[
                age_map[data[0]],
                spec_map[data[1]],
                astig_map[data[2]],
                tear_map[data[3]],
            ]]

            class_predicted = clf.predict(testInstance)[0]

            #Compare the prediction with the true label (located at data[4]) of the test instance to start calculating the accuracy.
            #--> add your Python code here
            if class_predicted == class_map[data[4]]:
                correct += 1
        accuracy = correct / len(dbTest)
        totalAccuracy += accuracy

    #Find the average of this model during the 10 runs (training and test set)
    #--> add your Python code here
    finalAccuracy = totalAccuracy / 10

    #Print the average accuracy of this model during the 10 runs (training and test set).
    #Your output should be something like that: final accuracy when training on contact_lens_training_1.csv: 0.2
    #--> add your Python code here
    print("final accuracy when training on", ds, ":", finalAccuracy)
