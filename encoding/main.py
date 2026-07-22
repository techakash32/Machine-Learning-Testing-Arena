import pandas as pd
import mysql.connector

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="1234",
    database="sakila"
)

cursor = conn.cursor()
cursor.execute("SELECT * FROM actor")

df = pd.DataFrame(cursor.fetchall())

print(df)



# Encoding --- > Transform your categorical data into Numerical data .
# (1). Label -- > 1-1 column apply but we cannot set the order manually .
# (2). Ordinal -- > multi-column apply and we can set the order manually .
# (3). OneHotEncoder --- > has_covid[yes, no] -- > 2 column create -- > covid_yes, covid_no .
# (4). get_dummies --- > has_covid[yes, no] -- > 2 column create -- > column name with values

import numpy as np
import pandas as pd

df=pd.read_csv("/content/covid_toy.csv")

df.head(2)

df=df.dropna()

df=df.drop(columns=['city'])

## APPROACH-1. : LabelEncoder

from sklearn.preprocessing import LabelEncoder

lb=LabelEncoder()

df['gender']=lb.fit_transform(df['gender'])
df['cough']=lb.fit_transform(df['cough'])
df['has_covid']=lb.fit_transform(df['has_covid'])

df.head(2)

## APPROACH-2: OrdinalEncoding

df=pd.read_csv("/content/covid_toy.csv")

df.head(2)

df=df.drop(columns=['city','age','fever'])

df=df.dropna()

df_new=df.copy()

from sklearn.preprocessing import OrdinalEncoder

oe=OrdinalEncoder(categories=[['Male','Female'],
                               ['Mild','Strong'],
                               ['No','Yes']])

oe_df=oe.fit_transform(df)

df_oe=pd.DataFrame(oe_df,columns=df_new.columns)

df_oe

## APPROACH 3: ONEHOTENCODER

df=pd.read_csv("/content/covid_toy.csv")

from sklearn.preprocessing import OneHotEncoder

ohe=OneHotEncoder(drop='first',sparse_output=False,dtype=np.int32)

ohe.fit_transform(df[['gender','cough','city','has_covid']])

df

## APPROACH: 4 GET_DUMMIES

df=pd.read_csv("/content/covid_toy.csv")

df=df.dropna()

df=pd.get_dummies(df,columns=['gender','cough','city','has_covid'],drop_first=True)

df=df.astypes(int)

df


