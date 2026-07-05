import cv2 as cv
import mediapipe as mp
import time
import numpy as np
import os

cap = cv.VideoCapture(0)
mpHands = mp.solutions.hands
mpDraw = mp.solutions.drawing_utils
hands = mpHands.Hands()
arr = np.array([])
img_counter = 0

save_dir = r'D:\python\handDetection\dataset'

X = []
Y = []
Z = []
def save_numpy(img, imgRGB, img_counter, x):
    results = hands.process(imgRGB)
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
            for id, lm in enumerate(handLms.landmark):
                print(id, lm)
                print(np.array([lm]))
                np.save(os.path.join(save_dir, x), f'{np.array([lm])}_{img_counter}')


while True:
    success, img = cap.read()
    frame = cv.resize(img, (1280, 720))
    imgRGB = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

    cv.imshow("image", img)
    k = cv.waitKey(1)
    if k % 256 == 27:
        # ESC pressed
        print("Escape hit, closing...")
        break
    elif k % 256 == 32:
        # SPACE pressed
        # img_name = "opencv_frame_{}.png".format(img_counter)
        # cv.imwrite(img_name, frame)
        # print("{} written!".format(img_name))
        img_counter += 1
        # save_numpy(img, imgRGB, img_counter, x)
        results = hands.process(imgRGB)
        if results.multi_hand_landmarks:
            for i in range(0, 20):
                X.append(results.multi_hand_world_landmarks[0].landmark[i].x)
                Y.append(results.multi_hand_world_landmarks[0].landmark[i].y)
                Z.append(results.multi_hand_world_landmarks[0].landmark[i].z)

            print(X)
            arr = np.array([X, Y, Z])
            print(arr)
            np.save(os.path.join(f'{save_dir}/2', f'2.{img_counter}'), f'{arr}_{img_counter}')

            # for handLms in results.multi_hand_landmarks:
            #     mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
            #     dic = {}
            #     for id, lm in enumerate(handLms.landmark):
            #         print(lm)




                    # np.save(os.path.join(f'{save_dir}/9', f'9.{img_counter}'), f'{np.array([lm])}_{img_counter}')

        # coz the mp takes only rgb


cap.release()

cv.destroyAllWindows()
