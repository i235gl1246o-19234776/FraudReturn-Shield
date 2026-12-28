#Диагностика графовых признаков: распределения по меткам и сплитам, вклад в разделение колец
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import psycopg2

from fraudcore.graph import GRAPH_FEATURES
from training.train_v5 import load_events
from training.train_v6 import build_dataset_v6

params = {
    'host': os.getenv('DB_HOST', 'localhost'), 'port': int(os.getenv('DB_PORT', '5433')),
    'database': os.getenv('DB_NAME', 'fraudreturn'), 'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres'),
}
conn = psycopg2.connect(**params)
ev = load_events(conn)
conn.close()
df = build_dataset_v6(ev)
print('n =', len(df))
print('\nСредние графовые признаки по метке:')
print(df.groupby('is_fraud')[GRAPH_FEATURES].mean().round(2).to_string())
print('\nДоля клиентов с graph_component_size > 1:')
print(df.groupby('is_fraud')['graph_component_size'].apply(lambda s: round((s > 1).mean(), 3)).to_string())
print('\nПо сплитам:')
n = len(df)
df['split'] = ['train'] * int(n * 0.7) + ['val'] * (int(n * 0.85) - int(n * 0.7)) + ['test'] * (n - int(n * 0.85))
print(df.groupby('split')[GRAPH_FEATURES + ['is_fraud']].mean().round(2).to_string())
print('\nДоля graph_component_size>1 по сплитам x метка:')
print(df.assign(conn=df['graph_component_size'] > 1).groupby(['split', 'is_fraud'])['conn'].mean().round(3).to_string())

#насколько графовые признаки разделяют фрод среди rings: признак fraud_component > 0
print('\nФрод с graph_fraud_component>0 (всего / фрод):',
      int(((df['graph_fraud_component'] > 0) & (df['is_fraud'] == 1)).sum()),
      'из', int(df['is_fraud'].sum()))
print('Легит с graph_fraud_component>0:', int(((df['graph_fraud_component'] > 0) & (df['is_fraud'] == 0)).sum()))
