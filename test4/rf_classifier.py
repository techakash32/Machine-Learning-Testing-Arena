import numpy as np
import pandas as pd

df=pd.read_csv('Churn_Modelling - Churn_Modelling.csv')


df.drop(columns=['RowNumber','CustomerId','Surname'], inplace=True)

x=df.drop(columns=['Exited'])
y=df['Exited']

from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
x['Geography']=le.fit_transform(x['Geography'])
x['Gender']=le.fit_transform(x['Gender'])

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

from sklearn.ensemble import RandomForestClassifier
rf=RandomForestClassifier(n_estimators=100,random_state=42)

rf.fit(x_train,y_train)

y_pred=rf.predict(x_test)

from sklearn.metrics import accuracy_score

print(accuracy_score(y_test,y_pred))
