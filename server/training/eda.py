import os
import numpy as np 
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()
data = pd.read_csv(f'{os.getenv("DATA")}/data.csv')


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

new = data.drop(['id','diagnosis'], axis=1)

print(new.corr())

plt.figure(figsize=(20, 16))
sns.heatmap(new.corr(), annot=False, cmap='coolwarm', linewidths=0.5, square=True)
plt.title('Correlation Matrix - Cancer Dataset', fontsize=16)
plt.xticks(rotation=90, fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.show()

data.drop('id', axis=1, inplace=True)

data.to_csv(f'{os.getenv("DATA")}/preprocessed_data.csv', index=False)
print(f'The data has been analysed and is saved as preprocessed_data.csv into the {os.getenv("DATA")}')
