import threading
import time
import os
import cv2
import pyautogui
import numpy as np
from tensorflow.keras.models import load_model

from data_collection.face_capture import detect_face


# LOAD MODEL
model = load_model("model/activity_model.h5")
class_names = ['gaming', 'idle', 'social', 'study']


# CONTROL FLAG
running = True

def is_running():
    return running



# SCREEN + CLASSIFICATION THREAD
def capture_and_classify(running):
    os.makedirs("classified", exist_ok=True)

    print("[SYSTEM] Classification started")

    while running():
        screenshot = pyautogui.screenshot()
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # preprocess
        resized = cv2.resize(img, (224, 224))
        normalized = resized / 255.0
        input_img = np.expand_dims(normalized, axis=0)

        # prediction
        pred = model.predict(input_img, verbose=0)
        label = class_names[np.argmax(pred)]

        # save in class folder
        folder = f"classified/{label}"
        os.makedirs(folder, exist_ok=True)

        filename = f"{folder}/{int(time.time())}.png"
        cv2.imwrite(filename, img)

        print(f"[SCREEN] {label}")

        time.sleep(5)

    print("[SYSTEM] Classification stopped")


# THREADS

t1 = threading.Thread(target=capture_and_classify, args=(is_running,))
t2 = threading.Thread(target=detect_face, args=(is_running,))

t1.start()
t2.start()

print("System running... Press Ctrl+C to stop")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("Stopping system...")
    running = False

t1.join()
t2.join()

print("System stopped cleanly")
# import threading
# import time

# from data_collection.screen_capture import capture_screen
# from data_collection.face_capture import detect_face

# # control flag
# running = True

# def is_running():
#     return running


# # threads
# t1 = threading.Thread(target=capture_screen, args=(is_running,))
# t2 = threading.Thread(target=detect_face, args=(is_running,))

# t1.start()
# t2.start()

# print("System running... Press Ctrl+C to stop")

# try:
#     while True:
#         time.sleep(1)
# except KeyboardInterrupt:
#     print("Stopping system...")
#     running = False

# t1.join()
# t2.join()

# print("System stopped cleanly")