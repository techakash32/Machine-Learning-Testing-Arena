import pandas as pd
import numpy as np


df=pd.read_csv('Churn_Modelling - Churn_Modelling.csv')

print(df.head(2))

df=df.drop(columns=['RowNumber','CustomerId','Surname'])

print(df.isnull().sum())                                                                                                1   

x=df.drop(columns=['Balance'])
y=df['Balance']


from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
x['Geography']=le.fit_transform(x['Geography'])
x['Gender']=le.fit_transform(x['Gender'])

print(x.head(2))


#OUTLIERS HANDLING (trimming the outliers)
Q1=x['Age'].quantile(0.25)
Q3=x['Age'].quantile(0.75)
IQR=Q3-Q1
lower=Q1-1.5*IQR
upper=Q3+1.5*IQR
print(lower,upper)

x['Age']=np.where(x['Age']<lower,lower,x['Age'])
x['Age']=np.where(x['Age']>upper,upper,x['Age'])

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0)

print(x_train.head(2))

from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)
print(x_train)
print(x_test)

from sklearn.preprocessing import MinMaxScaler
mn=MinMaxScaler()
x_train=mn.fit_transform(x_train)
x_test=mn.transform(x_test)
print(x_train)
print(x_test)

#seond part of the code

df=pd.read_csv('Churn_Modelling - Churn_Modelling.csv')

df=df.drop(columns=['RowNumber','CustomerId','Surname'])

x=df.drop(columns=['Balance'])
y=df['Balance']


from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler


ct=ColumnTransformer(
    transformers=[
        ('cat',OneHotEncoder(drop='first',sparse_output=False,dtype=np.int32),["Geography", "Gender"]),
        ('num',StandardScaler(),["CreditScore","Age","EstimatedSalary"])
        
        ],remainder='passthrough'
    )

x_train=ct.fit_transform(x_train)
x_test=ct.fit_transform(x_test)

x_train_df = pd.DataFrame(x_train, columns=ct.get_feature_names_out())
x_test_df = pd.DataFrame(x_test, columns=ct.get_feature_names_out())

print(x_train_df)
print(x_test_df)