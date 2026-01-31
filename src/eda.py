import numpy as np
import pandas as pd
import os
import pickle
import gc
# 分布
import pandas_profiling as pdp
#　可視化
import matplotlib.pyplot as ply
# 前処理
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
#モデリング
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

import lightgbm as lgb

import warnings

warnings.filterwarnings('ignore')

# matplotlib で日本語表示したい場合はこれをinstallしてインポートする
# !pip install japanize-matplotlib
# import japanize_matplotlib
# %matplotlib inline
# 
# 

df_train = pd.read_csv('../data/train.csv')
df_train.head()