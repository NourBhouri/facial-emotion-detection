import cv2
import numpy as np
from keras.models import load_model

# Load the emotion prediction model
model = load_model('model_file_30epochs.h5')

# Detect faces using Haar cascades
faceDetect = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Define emotion labels
labels_dict = {0: 'Angry', 1: 'Disgust', 2: 'Fear', 3: 'Happy', 4: 'Neutral', 5: 'Sad', 6: 'Surprise'}

# Initialize dictionary to store emotion counts
emotion_counts = {label: 0 for label in labels_dict.values()}

# Read the image
frame = cv2.imread("faces.jpg")
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# Detect faces in the image
faces = faceDetect.detectMultiScale(gray, 1.3, 3)

# For each detected face, predict the emotion and update the emotion count
for x, y, w, h in faces:
    sub_face_img = gray[y:y + h, x:x + w]
    resized = cv2.resize(sub_face_img, (48, 48))
    normalize = resized / 255.0
    reshaped = np.reshape(normalize, (1, 48, 48, 1))
    result = model.predict(reshaped)

    # Get the predicted emotion label index
    label_idx = np.argmax(result, axis=1)[0]
    label = labels_dict[label_idx]

    # Update emotion count
    emotion_counts[label] += 1

    # Draw rectangles and emotion labels on the image
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)  # face rectangle
    cv2.rectangle(frame, (x, y - 40), (x + w, y), (50, 50, 255), -1)  # background for text
    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)  # emotion text

# Display the emotion counts
for emotion, count in emotion_counts.items():
    print(f"{emotion}: {count}")

# Show the image with face rectangles and emotion labels
cv2.imshow("Frame", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
