import numpy as np
import cv2

# draw a rectangle
rectangle = np.zeros((300, 400), dtype="uint8")
# cv2.rectangle(rectangle, (100, 50), (350, 250), (255, 255, 255), -1)
# cv2.imshow("Rectangle", rectangle)

# draw a circle
circle = np.zeros((300, 400), dtype="uint8")
# cv2.circle(circle, (150, 150), 150, (255,255,255), -1)
# cv2.imshow("Circle", circle)

# a bitwise 'AND' is only 'True' when both inputs have a value that
# is 'ON' -- in this case, the cv2.bitwise_and function examines
# every pixel in the rectangle and circle; if *BOTH* pixels have a
# value greater than zero then the pixel is turned 'ON' (i.e., 255)
# in the output image; otherwise, the output value is set to
# 'OFF' (i.e., 0)
bitwiseAnd = cv2.bitwise_and(rectangle, circle)
# cv2.imshow("AND", bitwiseAnd)


# a bitwise 'OR' examines every pixel in the two inputs, and if
# *EITHER* pixel in the rectangle or circle is greater than 0,
# then the output pixel has a value of 255, otherwise it is 0
bitwiseOr = cv2.bitwise_or(rectangle, circle)
# cv2.imshow("OR", bitwiseOr)

# the bitwise 'XOR' is identical to the 'OR' function, with one
# exception: the rectangle and circle are not allowed to *BOTH*
# either of them is 1 and other is 0 then output is 1
# have values greater than 0 (only one can be 0) both 1 then 0, both 0 then also 0
bitwiseXor = cv2.bitwise_xor(rectangle, circle)
# cv2.imshow("XOR", bitwiseXor)

# finally, the bitwise 'NOT' inverts the values of the pixels;
# pixels with a value of 255 become 0, and pixels with a value of 0
# become 255
bitwiseNot = cv2.bitwise_not(bitwiseXor)
# cv2.imshow("NOT", bitwiseNot)



# MASKING

img = cv2.imread('photos/cat.jpg')
# cv2.imshow('Cats', img)

blank = np.zeros(img.shape[:2], dtype='uint8')
# cv2.imshow('Blank Image', blank)

circle = cv2.circle(blank.copy(), (img.shape[1]//2 +50,img.shape[0]//2), 220, 255, -1)
# cv2.imshow('Circle', circle)

rectangle = cv2.rectangle(blank.copy(), (30,30), (400,450), 255, -1)
# cv2.imshow('Rectangle', rectangle)

weird_shape = cv2.bitwise_and(circle,rectangle)
# cv2.imshow('Weird Shape', weird_shape)

masked = cv2.bitwise_and(img,img,mask=weird_shape)
cv2.imshow('Weird Shaped Masked Image', masked)


cv2.waitKey(3000)