import cv2 as cv

# Read in an image
img = cv.imread('photos/cat.jpg')
cv.imshow('cat', img)

# # Converting to grayscale
# gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
# cv.imshow('Gray', gray)
#
# # Blur-> blurring the image

# average = cv.blur(img, (3,3))
# cv.imshow('Average Blur', average)

# blur = cv.GaussianBlur(img, (7,7), cv.BORDER_DEFAULT)
# cv.imshow('Blur', blur)

# # Median Blur
# median = cv.medianBlur(img, 3)
# cv.imshow('Median Blur', median)
#
# # Bilateral
# bilateral = cv.bilateralFilter(img, 10, 35, 25)
# cv.imshow('Bilateral', bilateral)
#
# # Edge Cascade-> it gives the photo highlighting the edges of the objects in the image
# canny = cv.Canny(img, 125, 175)
# cv.imshow('Canny Edges', canny)
#
# # Dilating the image->Erodes away the boundaries of the foreground object
# Used to diminish the features of an image.
# dilated = cv.dilate(img, (7,7), iterations=3)
# cv.imshow('Dilated', dilated)
#
# # Eroding
# eroded = cv.erode(img, (7,7), iterations=3)
# cv.imshow('Eroded', eroded)
# #
# # Resize
# resized = cv.resize(img, (500,500), interpolation=cv.INTER_CUBIC)
# cv.imshow('Resized', resized)
#
# # Cropping
# cropped = img[50:200, 200:400]
# cv.imshow('Cropped', cropped)

cv.waitKey(3000)