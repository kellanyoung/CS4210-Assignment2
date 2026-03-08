#-------------------------------------------------------------------------
# AUTHOR: Kellan Young
# FILENAME: naive_bayes.py
# SPECIFICATION: This program trains a Gaussian Naive Bayes classifier using the weather_training.csv dataset and predicts the class
# FOR: CS 4210- Assignment #2
# TIME SPENT: 30 minutes
#-----------------------------------------------------------*/
#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM
#Importing some Python libraries
from sklearn.naive_bayes import GaussianNB
import pandas as pd

dbTraining = []
dbTest = []

#Reading the training data using Pandas
df = pd.read_csv('weather_training.csv')
for _, row in df.iterrows():
    dbTraining.append(row.tolist())

#Transform the original training features to numbers and add them to the 4D array X.
#For instance Sunny = 1, Overcast = 2, Rain = 3, X = [[3, 1, 1, 2], [1, 3, 2, 2], ...]]
#--> add your Python code here
outlook_map = {"Sunny": 0, "Cloudy": 1, "Overcast": 2, "Rain": 3}
temp_map = {"Hot": 1, "Mild": 2, "Cool": 3}
humidity_map = {"High":1, "Normal":2}
wind_map = {"Weak": 1, "Strong":2}

X = []
for data in dbTraining:
    X.append([
        outlook_map[data[1]],
        temp_map[data[2]],
        humidity_map[data[3]],
        wind_map[data[4]]
    ])

#Transform the original training classes to numbers and add them to the vector Y.
#For instance Yes = 1, No = 2, so Y = [1, 1, 2, 2, ...]
#--> add your Python code here
class_map = {"Yes": 1, "No": 2}
inv_class_map = {1:"Yes", 2:"No"}

Y = []
for data in dbTraining:
    Y.append(class_map[data[5]])

#Fitting the naive bayes to the data using smoothing
#--> add your Python code here
clf = GaussianNB(var_smoothing=1e-9)
clf.fit(X, Y)

#Reading the test data using Pandas
df = pd.read_csv('weather_test.csv', dtype=str)
for _, row in df.iterrows():
    dbTest.append(row.tolist())

#Printing the header os the solution
#--> add your Python code here
print("Day Outlook Temperature Humidity Wind PlayTennis Confidence")
#Use your test samples to make probabilistic predictions. For instance: clf.predict_proba([[3, 1, 2, 1]])[0]
#--> add your Python code here
for data in dbTest:

    testInstance = [[
        outlook_map[data[1]],
        temp_map[data[2]],
        humidity_map[data[3]],
        wind_map[data[4]]
    ]]

    probabilities = clf.predict_proba(testInstance)[0]

    max_index = probabilities.argmax()
    predicted_class = clf.classes_[max_index]
    confidence = probabilities[max_index]

    if confidence >= 0.75:
        print(data[0],
              data[1],
              data[2],
              data[3],
              data[4],
              inv_class_map[int(predicted_class)],
              round(float(confidence), 2))