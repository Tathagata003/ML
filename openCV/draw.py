import numpy as np
import cv2 as cv

blank = np.zeros((500, 500, 3), dtype='uint8')
# cv.imshow('Blank', blank)

# 1.PAINT AN IMAGE A CERTAIN COLOR
# blank[150:350, 150:350] = 0, 0, 225
# cv.imshow('Green', blank)

# 2.DRAW A RECTANGLE
# cv.rectangle(blank, (0,0), (250,500), (0, 250, 0), thickness=2)
# thickness= int value for the thickness of the border
# thickness=cvFILLED or -1 for filling the whole rectangle with a color
# cv.imshow('rectangle', blank)

# 3.DRAW A CIRCLE
# cv.circle(blank, (blank.shape[0]//2,blank.shape[1]//2), 100, (255,255,255), thickness=2)
# cv.imshow('circle', blank)

# WRITE A TEXT
cv.putText(blank, 'Hello, my name is Rishi!!', (40, 225), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), thickness=2)
cv.imshow('hello', blank)

cv.waitKey(3000)