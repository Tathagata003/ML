import datetime, warnings, scipy
import pandas as pd
import numpy as np
# seaborn is for visualising the plots
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
plt.rcParams['patch.force_edgecolor'] = True
plt.style.use('fivethirtyeight')
mpl.rc('patch', edgecolor='dimgray', linewidth=1)
from IPython.core.interactiveshell import InteractiveShell
InteractiveShell.ast_node_interactivity = 'last_expr'
pd.options.display.max_columns = 50
warnings.filterwarnings('ignore')

import math
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error

df = pd.read_csv('air_quality.csv')
# print(df.head())

# convert time and date to date time
def combine_date():
    date_time = []
    for i in range(df.shape[0]):
        date_time.append(df.iloc[i: 2] + 'T' + df.iloc[i: 3])
    return np.array(date_time )


combine_date()