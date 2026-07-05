from keras.applications.vgg16 import VGG16, preprocess_input, decode_predictions
from keras.preprocessing.image import image_utils
from keras.applications.imagenet_utils import preprocess_input
import numpy as np
import cv2 as cv

model = VGG16()
# print(model.summary())

img = image_utils.load_img(path='cat.jpg', target_size=(224, 224))
# resize to 224*224 coz VGG will take only that size

img = np.array(img)
img = img.reshape((1, img.shape[0], img.shape[1], img.shape[2]))
img = preprocess_input(img)


# my_img = cv.imread('cat.jpg')
# cv.imshow('img', my_img)
# cv.waitKey(0)
pred = model.predict(img)
label = decode_predictions(pred)
print(label)