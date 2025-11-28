from flask import Flask, Response, render_template, request, send_from_directory
import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
from collections import deque
import os

app = Flask(__name__)

# ================= Hand Detection Setup =================
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=2)
classifier = Classifier("D:/converted_keras/keras_model.h5",
                        "D:/converted_keras/labels.txt")

offset = 20
imgSize = 300
labels = open("D:/converted_keras/labels.txt").read().splitlines()

buffer_left = deque(maxlen=15)
buffer_right = deque(maxlen=15)

def generate_frames():
    while True:
        success, img = cap.read()
        if not success:
            break

        imgOutput = img.copy()
        hands, img = detector.findHands(img)

        if hands:
            for hand in hands:
                handType = hand["type"]
                x, y, w, h = hand['bbox']

                imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

                y1 = max(0, y - offset)
                y2 = min(img.shape[0], y + h + offset)
                x1 = max(0, x - offset)
                x2 = min(img.shape[1], x + w + offset)

                imgCrop = img[y1:y2, x1:x2]

                if imgCrop.size != 0:
                    aspectRatio = h / w
                    if aspectRatio > 1:
                        k = imgSize / h
                        new_w = int(w * k)
                        imgResize = cv2.resize(imgCrop, (new_w, imgSize))
                        x_gap = (imgSize - new_w) // 2
                        imgWhite[:, x_gap:x_gap + new_w] = imgResize
                    else:
                        k = imgSize / w
                        new_h = int(h * k)
                        imgResize = cv2.resize(imgCrop, (imgSize, new_h))
                        y_gap = (imgSize - new_h) // 2
                        imgWhite[y_gap:y_gap + new_h, :] = imgResize

                    prediction, index = classifier.getPrediction(imgWhite)

                    if handType == "Left":
                        buffer_left.append(index)
                        stable_idx = max(set(buffer_left), key=buffer_left.count)
                    else:
                        buffer_right.append(index)
                        stable_idx = max(set(buffer_right), key=buffer_right.count)

                    cv2.putText(imgOutput, f"{labels[stable_idx]}",
                                (x, y - 20),
                                cv2.FONT_HERSHEY_COMPLEX,
                                1.5, (0, 0, 0), 2)
                    cv2.rectangle(imgOutput, (x, y), (x + w, y + h), (0, 255, 0), 3)

        ret, buffer = cv2.imencode('.jpg', imgOutput)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ================= Routes for Camera =================
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ================= Routes for Sign Videos =================
SIGN_FOLDER = "sign_language"

@app.route('/get_video', methods=['POST'])
def get_video():
    word = request.form.get("word", "").lower().replace(" ", "_") + ".mp4"
    video_path = os.path.join(SIGN_FOLDER, word)
    if not os.path.exists(video_path):
        return "❌ Sign video not found", 404
    return send_from_directory(SIGN_FOLDER, word, mimetype="video/mp4")

# ================= Main Page =================
@app.route("/")
def index():
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
