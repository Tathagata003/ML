import cv2 as cv
import face_recognition_models


# initialize the face detector
haar_cascade = cv.CascadeClassifier('haar_face.xml')

# create a new cam object
cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")

    exit()

while True:
    ret, frame = cap.read()

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    faces_rect = haar_cascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces_rect:
        cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv.imshow("frame", frame)
    print(f"number of faces detected: {len(faces_rect)}")
    if cv.waitKey(0):
        break


cap.release()

cv.destroyAllWindows()

# cap= cv.VideoCapture("video/meme.mp4")
# face_locations = []
# while True:
#     # Grab a single frame of video
#     ret, frame = cap.read()
#     # Convert the image from BGR color (which OpenCV uses) to RGB
#     # color (which face_recognition uses)
#     rgb_frame = frame[:, :, ::-1]
#     # Find all the faces in the current frame of video
#     face_locations = face_recognition_models.face_locations(rgb_frame)
#     for top, right, bottom, left in face_locations:
#         # Draw a box around the face
#         cv.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
#     # Display the resulting image
#     cv.imshow('Video', frame)
#
#     # Wait for Enter key to stop
#     if cv.waitKey(25) == 13:
#         break