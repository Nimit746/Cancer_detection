import os
import numpy as np 
import joblib as jb
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler

load_dotenv()

data = pd.read_csv(f'{os.getenv("DATA")}/preprocessed_data.csv')
print('Data loaded successfully')




le = LabelEncoder()
data['diagnosis'] = le.fit_transform(data['diagnosis'])

new = data.drop('diagnosis', axis=1)
scaler = StandardScaler()
for col in new.columns:
    new[col] = scaler.fit_transform(new[[col]])

for i in range(1, len(new.columns)+1):
    data[col] = new[col]

print('This is the information about the dataset: ')
print(data.info())
print('This is the description of the dataset: ')
print(data.describe())
print('This is the number of null values in the dataset: ')
print(data.isnull().sum())
print('These are the columns in the dataset: ')
print(data.columns)
print('This is the shape of the dataset: ')
print(data.shape)
print('This is the size of the dataset: ')
print(data.size)
print('These are the first 5 rows of the dataset: ')
print(data.head())
print()

data.to_csv(f'{os.getenv("DATA")}/training_data.csv', index=False)
print(f'The data has been analysed and is saved as training_data.csv into the {os.getenv("DATA")}')
