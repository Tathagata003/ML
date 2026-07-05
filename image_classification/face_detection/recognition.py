import cv2 as cv
import numpy as np


people = ['shah rukh khan', 'priyanka chopra', 'brad pitt', 'angelina jolie']

haar_cascade = cv.CascadeClassifier('haar_face.xml')

# features = np.load('features_array.npy', allow_pickle=True)
# labels = np.load('labels_array.npy')

face_recognizer = cv.face.LBPHFaceRecognizer_create()
face_recognizer.read('face_trained.yml')


img = cv.imread(r'validation\download (1).jfif')
gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
faces_rect = haar_cascade.detectMultiScale(gray_img, 1.1, 7)
for (x, y, w, h) in faces_rect:
    faces_roi = gray_img[y:y + h, x:x + w]

    label, confidence = face_recognizer.predict(faces_roi)
    print(f'label = {people[label]} with a confidence of {confidence}')

    # writing text on the image
    cv.putText(img, str(people[label]), (20, 20), cv.FONT_HERSHEY_COMPLEX, 1.0, (0, 255, 0), thickness=2)
    cv.rectangle(img, (x,y), (x+w,y+h), (0,255,0), thickness=2)

cv.imshow('Detected face', img)
cv.waitKey(0)

