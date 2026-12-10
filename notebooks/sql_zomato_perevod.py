import pandas as pd
from sqlalchemy import create_engine
df = pd.read_csv(r'C:\Users\User\Documents\Coffee_analysis_DA\data\processed\zomato.csv',encoding = 'latin1')


engine = create_engine(
    "postgresql+psycopg2://postgres:PusiMan@localhost:5432/zomato_db"
)
df.to_sql(
    name="zomato",
    con=engine,
    if_exists="replace",
    index=False,
    chunksize=1000
)