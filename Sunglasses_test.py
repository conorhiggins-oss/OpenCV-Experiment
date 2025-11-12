import cv2

# load the pre trained face detection model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# load sunglasses with alpha channel
sunglasses = cv2.imread("sunglasses2.png", cv2.IMREAD_UNCHANGED)
if sunglasses is None:
    raise ValueError("Could not load sunglasses.png")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # convert to gray for detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # resize sunglasses to match face width
        sg_w = w
        sg_h = int(sunglasses.shape[0] * (sg_w / sunglasses.shape[1]))
        sg_resized = cv2.resize(sunglasses, (sg_w, sg_h), interpolation=cv2.INTER_AREA)

        # split into BGR and alpha
        sg_bgr = sg_resized[:, :, :3]
        sg_alpha = sg_resized[:, :, 3] / 255.0

        # pick position
        y1 = y + int(h * 0.12)
        y2 = y1 + sg_h
        x1 = x
        x2 = x1 + sg_w

        # check bounds
        if x1 < 0:
            x1 = 0
        if y1 < 0:
            y1 = 0
        if x2 > frame.shape[1]:
            x2 = frame.shape[1]
        if y2 > frame.shape[0]:
            y2 = frame.shape[0]

        # adjust sunglasses size if clipping happened
        sg_bgr = sg_bgr[0:(y2 - y1), 0:(x2 - x1)]
        sg_alpha = sg_alpha[0:(y2 - y1), 0:(x2 - x1)]

        roi = frame[y1:y2, x1:x2]

        # blend
        for c in range(3):
            roi[:, :, c] = (sg_alpha * sg_bgr[:, :, c] + (1.0 - sg_alpha) * roi[:, :, c])

        frame[y1:y2, x1:x2] = roi

    cv2.imshow("Live Sunglasses", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()