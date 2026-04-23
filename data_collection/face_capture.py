def detect_face(running):
    import cv2
    import time
    import os

    os.makedirs("faces", exist_ok=True)

    cap = cv2.VideoCapture(0)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    print("[FACE] Started")

    while running():
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(30, 30)
        )

        if len(faces) > 0:
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            filename = f"faces/frame_{int(time.time())}.png"
            cv2.imwrite(filename, frame)

            print("[FACE] Saved")

        time.sleep(5)

    cap.release()
    print("[FACE] Stopped")