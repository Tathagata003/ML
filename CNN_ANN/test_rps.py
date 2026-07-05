import cv2
import numpy as np
import h5py
import tensorflow as tf
from keras.models import load_model
from keras.models import model_from_json
import mediapipe as mp
from google.protobuf import builder

rps_dict = {0: 'paper', 1: 'rock', 2: 'scissor'}

# load json and create model
json_file = open('model.json', 'r')
loaded_model_json = json_file.read()
json_file.close()
model = model_from_json(loaded_model_json)
# load weights into new model
model.load_weights("rps_model_direct.h5")

# installing the mediapipe hands gesture
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

cap = cv2.VideoCapture(0)

framing = True
while framing:
    # Find haar cascade to draw bounding box around face
    ret, frame = cap.read()
    frame = cv2.resize(frame, (1280, 720))
    if not ret:
        break
    # hand_detector = cv2.CascadeClassifier('haar_hand.xml')
    imageRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(imageRGB)

    # checking whether a hand is detected
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            x_min, x_max, y_min, y_max = frame.shape[1], 0, frame.shape[0], 0
            for landmark in hand_landmarks.landmark:
                x, y = int(landmark.x * frame.shape[1]), int(landmark.y * frame.shape[0])
                x_min = min(x_min, x)
                x_max = max(x_max, x)
                y_min = min(y_min, y)
                y_max = max(y_max, y)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)    # take each face available on the camera and Preprocess it
    # for (x, y, w, h) in num_faces:
    #     cv2.rectangle(frame, (x, y-50), (x+w, y+h+10), (0, 255, 0), 4)
    #     roi_gray_frame = gray_frame[y:y + h, x:x + w]
    #     cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray_frame, (48, 48)), -1), 0)

        # predict the emotions
        # emotion_prediction = emotion_model.predict(cropped_img)
        # max_emotion_index = int(np.argmax(emotion_prediction))

        # gender_pred = gender_model.predict(cropped_img)
        # max_gender_index = int(np.argmax(gender_pred[0][0][0]))

        # age_pred = gender_model.predict(cropped_img)
        # max_age_index = int(round(age_pred[1][0][0]))
        # cv2.putText(frame, f'Emotion: {emotion_dict[max_emotion_index]},Gender:{gender_dict[max_gender_index]},Age: {max_age_index}', (x-5, y-20), cv2.FONT_HERSHEY_COMPLEX_SMALL , 1, (255, 0, 0), 2, cv2.LINE_4)

    cv2.imshow('Detection', frame)

    # Stop if escape key is pressed
    k = cv2.waitKey(1) & 0xff
    if k == 27:
        break

cap.release()
cv2.destroyAllWindows()


