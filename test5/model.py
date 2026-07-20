import pandas as pd
import numpy as np
import joblib

df = pd.read_csv("covid_toy - covid_toy.csv")

df['fever'] = df['fever'].fillna(df['fever'].mean())

from sklearn.preprocessing import LabelEncoder
lb = LabelEncoder()

df['gender'] = lb.fit_transform(df['gender'])
df['cough'] = lb.fit_transform(df['cough'])
df['city'] = lb.fit_transform(df['city'])
df['has_covid'] = lb.fit_transform(df['has_covid'])

from sklearn.model_selection import train_test_split

x = df.drop(columns=['has_covid'])
y = df['has_covid']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)


from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score

models = {
    "LR": LogisticRegression(),
    "KNN": KNeighborsClassifier(n_neighbors=4),
    "DT": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(kernel='rbf'),
    "Naive Bayes": GaussianNB()
}

best_model = None
best_model_name = ""
best_accuracy = 0

for name, model in models.items():

    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"{name:<22} : {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model   
        best_model_name = name

print(best_model_name)
print(best_accuracy)

joblib.dump(best_model, "model.pkl")
joblib.dump(sc, "scaler.pkl")