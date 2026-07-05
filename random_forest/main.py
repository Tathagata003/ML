import pandas as pd
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

dgt = load_digits()
# print(dgt.keys())

plt.gray()
# plt.matshow(dgt.images[0])
df = pd.DataFrame(dgt.data)
df['target'] = df.target
X_train, X_test, y_train, y_test = train_test_split(df.drop(df.target, axis='columns'), df.target, test_size=0.2)

 # when we use multiple algorithm to predict the test
 from sklearn.ensemble import RandomForestClassifier
 model = RandomForestClassifier()
 model.fit(X_train, y_train)