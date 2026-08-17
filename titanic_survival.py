import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[1]
df=pd.read_csv(BASE/'data/titanic.csv').drop_duplicates()
X=df.drop(columns=['PassengerId','Survived','Name']); y=df.Survived
num=X.select_dtypes(include=['int64','float64']).columns.tolist(); cat=X.select_dtypes(include=['object']).columns.tolist()
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),
('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cat)])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
models={'Logistic Regression':LogisticRegression(max_iter=1000),'Random Forest':RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=-1)}
results={}; predictions={}
for name,m in models.items():
    pipe=Pipeline([('preprocessor',pre),('model',m)]); pipe.fit(Xtr,ytr); p=pipe.predict(Xte); predictions[name]=p
    results[name]={'Accuracy':accuracy_score(yte,p),'Precision':precision_score(yte,p),'Recall':recall_score(yte,p),'F1':f1_score(yte,p)}
print(pd.DataFrame(results).T.round(3))
best=max(results,key=lambda x:results[x]['F1'])
ConfusionMatrixDisplay(confusion_matrix(yte,predictions[best]),display_labels=['Did Not Survive','Survived']).plot()
plt.title(f'Confusion Matrix — {best}'); plt.tight_layout(); plt.show()
