import pandas as pd
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,classification_report
import seaborn as sns

FILE_NAME = "Student Performance and Behaviour.csv"
COLS = ["Weekly_Study_Hours","Sleep_Hours"] #selecting only necessary columns for better memory usage

data = pd.read_csv(FILE_NAME, usecols=COLS) #using pandas over csv library to read the file for faster execution
grades = pd.read_csv(FILE_NAME, usecols=["Final_Exam_Score"]) #seperating final grades from sleep/study hours for conveince but keepig the index parallel 

bins = [-np.inf, 60, 70, 80, 90, 100]
letterGrades = ["F", "D", "C", "B", "A"]

grades = pd.cut(grades["Final_Exam_Score"], bins, labels=letterGrades) #converts number grade to letter grade for catagorical predictions

trainDataDF = data.iloc[:350000,:] #using 70% of the data for training
trainGradesDF = grades.iloc[:350000]
testDataDF = data.iloc[350000:,:]  #using 30% of the data for testing
testGradesDF = grades.iloc[350000:]

trainData = trainDataDF.values.tolist() #converting from pandas dataframes to lists for easier use 
trainGrades = trainGradesDF.values.tolist()
testData = testDataDF.values.tolist()
testGrades = testGradesDF.values.tolist()

class KNN():
    def __init__(self, k):
        self.k = k
        
    def square_matrix_distance(self, points):
        return (points ** 2).sum(axis=1)[:, None] + self._train_sq[None, :] - 2 * points @ self.points.T
    
    def fit(self, trainPoints, trainLabels):
        self.points = np.asarray(trainPoints)
        self.labels = np.asarray(trainLabels)
        self._train_sq = (self.points ** 2).sum(axis=1)
    
    def list_prediction(self, listOfPoints, batch_size=1024):
        X = np.asarray(listOfPoints, dtype=float)
        k = min(self.k, len(self.points))
        listOfPredictions = []

        # Batching keeps the distance matrix from eating all your memory
        for start in range(0, len(X), batch_size):
            d = self.square_matrix_distance(X[start:start + batch_size])

            # Partial selection of the k smallest
            idx = np.argpartition(d, k - 1, axis=1)[:, :k]

        # Order just those k by distance so ties break toward the nearest
            order = np.argsort(np.take_along_axis(d, idx, axis=1), axis=1)
            idx = np.take_along_axis(idx, order, axis=1)

            for row in self.labels[idx]:
                listOfPredictions.append(Counter(row.tolist()).most_common(1)[0][0])

        
        return listOfPredictions
    


predictions = KNN(1001) #k=1,001 seems to give decent prediction results (recommended to use odd numbers to avoid ties)
predictions.fit(trainData, trainGrades)
predictedGrades = predictions.list_prediction(testData)


# =============================================================================
# visualize data with confusion matrix and classification report to illustrate precision and that the algorithm can properly predict some data (further evaluation of k-values would be necessary for proper predictions)
# scatter plots are traditional visual aids for illustrating how a KNN algorithm works, but becomes a jubbled mess with 500k rows of data (data with stronger corelation would show more obvious results in other types of graphs)
# =============================================================================
actual = np.array(testGrades)
predicted = np.array(predictedGrades)

cm = confusion_matrix(actual, predicted) 
sns.heatmap(cm, 
            annot=True,
            fmt='g', 
            xticklabels=["A", "B", "C", "D", "F"],
            yticklabels=["A", "B", "C", "D", "F"])
plt.ylabel('Actual', fontsize=13)
plt.title('Confusion Matrix', fontsize=17, pad=20)
plt.gca().xaxis.set_label_position('top') 
plt.xlabel('Prediction', fontsize=13)
plt.gca().xaxis.tick_top()

plt.gca().figure.subplots_adjust(bottom=0.2)
plt.gca().figure.text(0.5, 0.05, 'Prediction', ha='center', fontsize=13)
plt.show()

print(classification_report(actual, predicted))