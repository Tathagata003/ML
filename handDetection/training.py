import os
import numpy as np
import pandas as pd
import cv2 as cv
from tqdm import tqdm
import tensorflow as tf
from keras.models import Sequential, Model
from keras.layers import Dense, Activation, MaxPooling2D


DIR = r'D:\python\handDetection\dataset'

df = pd.DataFrame()
for folder in tqdm(os.listdir(DIR)):
    folder_path = os.path.join(DIR, folder)
    X = []
    Y = []
    Z = []
    hand_sign=[]
    for array_name in os.listdir(folder_path):
        array_path = os.path.join(folder_path, array_name)

        x = np.load(array_path, 'r')

        for j in len(x.shape[0]):
            X.append(x[0])
            Y.append(x[1])
            Z.append(x[2])
            hand_sign.append(folder)

df['x'] = X
df['y'] = Y
df['z'] = Z
df['hand_sign'] = hand_sign
print(df.head())




input_shape = X.shape
# model = Model()


