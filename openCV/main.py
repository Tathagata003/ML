import cv2 as cv
import pandas as pd
import numpy as np

# img = cv.imread('photos/cat.jpg')
# cv.imshow('cat', img)
#
# cv.waitKey(0)

# function to resize the image or video
def rescaleFrame(frame, scale):
    width = int(frame.shape[1]*scale)
    height = int(frame.shape[0]*scale)
    dimensions = (width, height)

    return cv.resize(frame, dimensions, interpolation=cv.INTER_AREA)



# FOR VIDEO OUTPUT
# capture2 = cv.VideoCapture('videos/output.mp4')
capture = cv.VideoCapture('videos/meme.mp4')

while True:
    isTrue, frame = capture.read()
    # isTrue, frame2 = capture2.read()
    # frame_resized = rescaleFrame(frame, 0.3)

    cv.imshow('Video', frame)
    # cv.imshow('Video', frame2)
    
    # cv.imshow('Video Resezed', frame_resized)

    if cv.waitKey(20) & 0xFF == ord('d'): # stops when clicked d
        break

capture.release()
cv.destroyAllWindows


# FOR RESIZING THE IMAGE
# img = cv.imread('photos/cat.jpg')
# cv.imshow('Cat', img)
#
# # resized image
# resized_img = rescaleFrame(frame=img, scale=.6)
# cv.imshow('Cat resized', resized_img)
#
# cv.waitKey(0)



# INCREASE VIDEO RESOLUTION
# cap = cv.VideoCapture('videos/meme.mp4')
#
# fourcc = cv.VideoWriter_fourcc('m','p','4','v')
# out = cv.VideoWriter('videos/output.mp4', fourcc, 5, (1280, 720))
#
# while True:
#     ret, frame = cap.read()
#     if ret == True:
#         b = cv.resize(frame, (1280, 720), fx=0, fy=0, interpolation=cv.INTER_CUBIC)
#         out.write(b)
#     else:
#         break
#
# cap.release()
# out.release()
# cv.destroyAllWindows()