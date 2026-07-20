import pandas as pd
import numpy as np 

df = pd.read_csv("covid_toy - covid_toy.csv")

df['fever'] = df['fever'].fillna(df['fever'].mean())

from sklearn.preprocessing import LabelEncoder
lb = LabelEncoder()
df['gender'] = lb.fit_transform(df['gender'])
df['cough'] = lb.fit_transform(df['cough'])
df['city'] = lb.fit_transform(df['city'])
df['has_covid'] = lb.fit_transform(df['has_covid'])

from sklearn.model_selection import train_test_split

x = df.drop(columns = ['has_covid'])
y = df['has_covid']

x_train , x_test , y_train , y_test = train_test_split(x,y,test_size=0.2 , random_state=42)

from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=4)

knn.fit(x_train , y_train)
y_pred = knn.predict(x_test)

from sklearn.metrics import accuracy_score
print(accuracy_score(y_test , y_pred))
