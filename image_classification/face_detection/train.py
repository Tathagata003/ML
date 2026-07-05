import cv2 as cv
import numpy as np
import os

people = ['shah rukh khan', 'priyanka chopra', 'brad pitt', 'angelina jolie']
DIR = r'D:\python\face_detection\faces'

haar_cascade = cv.CascadeClassifier('haar_face.xml')

# images or the faces
features = []
# name of the face
labels = []

def train_face():
    for person in people:
        path = os.path.join(DIR, person)
        label = people.index(person)

        for img in os.listdir(path):
            img_path = os.path.join(path, img)

            img_array = cv.imread(img_path)
            gray = cv.cvtColor(img_array, cv.COLOR_BGR2GRAY)

            faces_rect = haar_cascade.detectMultiScale(gray, 1.1, 4)
            for (x, y, w, h) in faces_rect:
                faces_roi = gray[y:y+h, x:x+w]
                features.append(faces_roi)
                labels.append(label)

            cv.waitKey(0)

train_face()

# print(f"Length of the featues: {len(features)}")
# print(f"Length of the labels: {len(labels)}")

# using face recognizer function
face_recognizer = cv.face.LBPHFaceRecognizer_create()
features_array = np.array(features, dtype='object')
labels_array = np.array(labels)

face_recognizer.train(features_array, labels_array)


# face recognizer allows you to store the trained data so you dont have to train the data all over again in another .py file
face_recognizer.save('face_trained.yml')
np.save('features_array.npy', features_array)
np.save('labels_array.npy', labels_array)
