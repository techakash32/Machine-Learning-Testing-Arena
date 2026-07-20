import mysql.connector
import pandas as pd
import numpy as np

conn = mysql.connector.connect(
    host='localhost',
    user='root',
    password='1234',
    database='test'
)

df=pd.read_sql("SELECT * FROM tips", conn)

print(df.head())
df_label = df.copy()
df_ordinal = df.copy()
df_onehot = df.copy()
df_dummy = df.copy()

#LABEL ENCODER

from sklearn.preprocessing import LabelEncoder
lb=LabelEncoder()
df_label['sex']=lb.fit_transform(df_label['sex'])
df_label['smoker']=lb.fit_transform(df_label['smoker'])
df_label['day']=lb.fit_transform(df_label['day'])
df_label['time']=lb.fit_transform(df_label['time'])

print(df_label)

#ORDINAL ENCODER
from sklearn.preprocessing import OrdinalEncoder
oe = OrdinalEncoder(categories=[
    ['Thur', 'Fri', 'Sat', 'Sun'],
    ['Female', 'Male'],
    ['No', 'Yes'],
    ['Lunch', 'Dinner']
])

df_ordinal[['day','sex','smoker','time']] = oe.fit_transform(df_ordinal[['day','sex','smoker','time']])

print(df_ordinal)


#ONEHOT ENCODER

from sklearn.preprocessing import OneHotEncoder
ohe=OneHotEncoder(drop='first',sparse_output=False,dtype=np.int32)
x = ohe.fit_transform(df_onehot[['day','sex','smoker','time']])

print(pd.DataFrame(x))

#GET_DUMMIES

df_dummy=pd.get_dummies(df_dummy,columns=['day','sex','smoker','time'],drop_first=True)

df_dummy=df_dummy.astype(int)
print(df_dummy)