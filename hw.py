import cv2
import numpy as np

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam could not be opened")
    exit()

shape_x, shape_y, shape_size = 200, 200, 50

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture image.")
        break

    # Convert to HSV for color filtering
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define the range for skin in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    # Create a mask to detect the skin color
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # Apply mask to frame
    result = cv2.bitwise_and(frame, frame, mask=mask)

    # Find contours/hand shape in masked image
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # If contours are found draw them
    if contours:
        # Find largest contour
        max_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(max_contour) > 500:    # Ignore small contours
            # Draw bounding box near detected hand
            x, y, w, h = cv2.boundingRect(max_contour)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            # Get center of hand for further tracking or interaction
            center_x = int(x+w/2)
            center_y = int(y+h/2)
            cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)

            shape_x = center_x
            shape_y = center_y
    cv2.circle(frame, (shape_x, shape_y), shape_size, (0, 0, 255), -1)
    # Display orignal and result frames
    cv2.imshow('Orignal Frame', frame)
    cv2.imshow('Result Frame', result)

    # Break the loop when q is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
