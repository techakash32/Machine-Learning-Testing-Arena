import seaborn as sns
import pandas as pd
from sqlalchemy import create_engine

df=sns.load_dataset('tips')

engine = create_engine(
    "mysql+mysqlconnector://root:1234@localhost/test"
)

df.to_sql("tips", engine, if_exists="replace", index=False)


