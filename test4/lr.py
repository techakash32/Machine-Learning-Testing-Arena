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

from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)

from sklearn.linear_model import LogisticRegression
lg=LogisticRegression()

lg.fit(x_train,y_train)
y_pred=lg.predict(x_test)

from sklearn.metrics import accuracy_score

print(accuracy_score(y_test,y_pred))
