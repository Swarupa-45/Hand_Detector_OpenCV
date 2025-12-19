import numpy as np
import math
import cv2

def dist(cx, cy, x1, y1, x2, y2):
    if x1 <= cx <= x2 and y1 <= cy <= y2:
        return 0

    dx = max(x1 - cx, 0, cx - x2)
    dy = max(y1 - cy, 0, cy - y2)

    return math.sqrt(dx*dx + dy*dy)

cam = cv2.VideoCapture(0)

x1, y1 = 200, 100
x2, y2 = 440, 380

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    l_color = np.array([0, 20, 70])
    u_color = np.array([20, 255, 255])
    skin_color = cv2.inRange(hsv, l_color, u_color)

    skin_color = cv2.GaussianBlur(skin_color, (5, 5), 0)
    skin_color = cv2.erode(skin_color, None, iterations=2)
    skin_color = cv2.dilate(skin_color, None, iterations=2)

    '''
    We use _ because we don't need the second output of findContours.
    OpenCV returns two things:

    This function needs only binary image(Black White image)
    contours → list of all detected contours
    hierarchy → relationship between contours

    But in our project, we only need contours, so we write _ to ignore the second value.
    This is a common Python convention meaning:

    👉 “I don’t care about this value.”
    '''


    contours, _ = cv2.findContours(skin_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cx, cy = 0, 0
    distance = -1

    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)

    contours, _ = cv2.findContours(skin_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cx, cy = 0, 0
    distance = -1

    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)

        cv2.drawContours(frame, [c], -1, (255, 0, 0), 2)

        M = cv2.moments(c)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            cv2.circle(frame, (cx, cy), 7, (0, 255, 255), -1)
            distance = dist(cx, cy, x1, y1, x2, y2)


    if distance == -1:
        color = (0, 255, 255)
        state = "SHOW HAND"
    else:
        if distance > 80:
            color = (0, 255, 0)
            state = "SAFE"
        elif distance > 40:
            color = (0, 255, 255)
            state = "WARNING"
        else:
            color = (0, 0, 255)
            state = "DANGER"

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

    cv2.putText(frame, f"State: {state}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    if distance != -1:
        cv2.putText(frame, f"Dist: {int(distance)}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    # Show
    cv2.imshow("Safety System", frame)
    cv2.imshow("Mask", skin_color)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

cam.release()
cv2.destroyAllWindows()
