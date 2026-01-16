import os
import numpy as np 
import joblib as jb
import pandas as pd
import seaborn as sns  
from sklearn.svm import SVC
from dotenv import load_dotenv
import matplotlib.pyplot as plt    
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


load_dotenv()
os.system('cls')

lr = LogisticRegression(max_iter=1000, solver='liblinear')
dtc = DecisionTreeClassifier(max_depth=10, random_state=42, criterion='gini')
rfc = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42, max_depth=10)

data = pd.read_csv(f'{os.getenv("DATA")}/training_data.csv')
print("Data loaded successfully!!")

x = data.drop('diagnosis', axis=1)
y = data['diagnosis']


# Ensure both have matching indices
common_indices = x.index.intersection(y.index)
x = x.loc[common_indices]
y = y.loc[common_indices]


x_train, x_test, y_train, y_test = train_test_split(x,y, random_state=42, test_size=0.2, stratify=y)








lr.fit(x_train, y_train)
dtc.fit(x_train, y_train)
rfc.fit(x_train,y_train)

rfc_y_pred = rfc.predict(x_test)
dtc_y_pred = dtc.predict(x_test)
lr_y_pred = lr.predict(x_test)

accuracy = accuracy_score(y_test, rfc_y_pred)
print("✅ Random Forest Results")
print("------------------------")
print("Accuracy:", accuracy)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, rfc_y_pred))
print("\nClassification Report:\n", classification_report(y_test, rfc_y_pred))

print()
accuracy = accuracy_score(y_test, dtc_y_pred)
print("✅ Decision Tree Results")
print("------------------------")
print("Accuracy:", accuracy)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, dtc_y_pred))
print("\nClassification Report:\n", classification_report(y_test, dtc_y_pred))

print()
accuracy = accuracy_score(y_test, lr_y_pred)
print("✅ Logistic Regression Results")
print("------------------------")
print("Accuracy:", accuracy)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, lr_y_pred))
print("\nClassification Report:\n", classification_report(y_test, lr_y_pred))


jb.dump(lr, f'{os.getenv("MODEL")}/logistic.pkl')
jb.dump(rfc, f'{os.getenv("MODEL")}/random_forest.pkl')
jb.dump(dtc, f'{os.getenv("MODEL")}/decision_tree.pkl')

print(f'Models have been saved in {os.getenv("MODEL")} successfully!!')