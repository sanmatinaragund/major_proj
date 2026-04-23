def capture_screen(running):
    import pyautogui
    import numpy as np
    import cv2
    import time
    import os

    os.makedirs("screenshots", exist_ok=True)

    print("[SCREEN] Started")

    while running():
        screenshot = pyautogui.screenshot()
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        filename = f"screenshots/screenshot_{int(time.time())}.png"
        cv2.imwrite(filename, img)

        print("[SCREEN] Saved")

        time.sleep(5)

    print("[SCREEN] Stopped")