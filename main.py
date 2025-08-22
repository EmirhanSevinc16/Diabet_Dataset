import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("16-diabetes.csv")

pd.set_option("display.max_columns",None)


columns_to_search = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]

print("Percenteges Of None Values In Every Column")
for col in columns_to_search:
    print(col)
    zero_values = df[df[col] == 0][col].count()
    percentage = 100* zero_values/len(df)
    print(f"%{percentage:.2f}")
print("--------------------------------------------")

df1 = df.drop(["Insulin","SkinThickness"],axis=1)



columns_to_fill1 = ["Glucose","BloodPressure","BMI"]

medians = {}

for col in columns_to_fill1:
    medians[col] = df1[col].median()
    df1[col] = df1[col].replace(0,medians[col])

from sklearn.model_selection import train_test_split

X1 = df1.drop(["Outcome"],axis=1)
y1 = df1["Outcome"]

X1_train,X1_test,y1_train,y1_test = train_test_split(X1,y1,test_size=0.2,random_state=16)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()



X1_train = scaler.fit_transform(X1_train)
X1_test = scaler.transform(X1_test)

from sklearn.linear_model import LogisticRegression,Ridge,Lasso
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score



models = [LogisticRegression(),SVC(),DecisionTreeClassifier(),RandomForestClassifier(),KNeighborsClassifier(),AdaBoostClassifier()]

print("Prediction Scores Models Without the Insulin and SkinThickness")
print("")
for model in models:
    model.fit(X1_train,y1_train)
    y1_pred = model.predict(X1_test)
    print(f"{model} Accuracy Score -------> {accuracy_score(y1_test,y1_pred)}")
print("-------------------------------------------------------------------")



for col in columns_to_search:
    medians[col] = df[col].median()
    df[col] = df[col].replace(0,medians[col])


X = df.drop(["Outcome"],axis=1)
y = df["Outcome"]


X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=16)


X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("")
print("Prediction Scores Models With the Insulin and SkinThickness Filled with Median")
print("")
for model in models:
    model.fit(X_train,y_train)
    y_pred = model.predict(X_test)
    print(f"{model} Accuracy Score -------> {accuracy_score(y_test,y_pred)}")
print("-------------------------------------------------------------------")

