import pandas as pd
import mysql.connector

conn=mysql.connector.connect(
    host="localhost",
    user="root",
    password="1234",
    database="sakila",
    charset="utf8mb4"
)



df=pd.read_sql("SELECT * FROM actor", conn)
print(df)
