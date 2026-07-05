import cv2 as cv
import numpy as np

img = cv.imread('photos/cat.jpg')
# cv.imshow('Cats', img)
#


# TO SHOW BLANK SCREEN
# blank = np.zeros(img.shape, dtype='uint8')
# cv.imshow('Blank', blank)
# #

# TO SHOW IMAGE IN GRAY
# gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
# cv.imshow('Gray', gray)
#

# TO BLUR THE IMAGE
# blur = cv.GaussianBlur(gray, (5,5), cv.BORDER_DEFAULT)
# cv.imshow('Blur', blur)


# SIMPLE vTHRESHING
# ret, thresh = cv.threshold(gray, 125, 255, cv.THRESH_BINARY)
# cv.imshow('Thresh', thresh)

# threshold, thresh_inv = cv.threshold(gray, 150, 255, cv.THRESH_BINARY_INV )
# cv.imshow('Simple Thresholded Inverse', thresh_inv)

# Adaptive Thresholding
# adaptive_thresh = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 9)
# cv.imshow('Adaptive Thresholding', adaptive_thresh)

# CANNY
# canny = cv.Canny(img, 125, 175)
# cv.imshow('Canny Edges', canny)


# TO FIND THE NUMBER OF CONTOURS
# contours, hierarchies = cv.findContours(canny, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
# print(f'{len(contours)} contour(s) found!')
# #

# DRAW CONTOURS
# cv.drawContours(blank, contours, -1, (0,0,255), 1)
# cv.imshow('Contours Drawn', blank)

cv.waitKey(0)