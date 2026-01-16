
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
