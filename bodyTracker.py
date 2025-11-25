import cv2
import mediapipe as mp
import time
import csv

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=10, min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# Load face detection model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initialize webcam
cap = cv2.VideoCapture(0)

# Set smaller resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Load known face
known_face = cv2.imread("known_face.jpg", cv2.IMREAD_GRAYSCALE)

# Open CSV file for writing
with open("human_data.csv", mode="w", newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Timestamp", "Hand_Count", "Fingertip_X", "Fingertip_Y", "Face_Detected", "Face_Recognized", "Body_Count"])

    frame_counter = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_counter += 1
        if frame_counter % 2 != 0:  # Skip every other frame
            continue

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Process hands and body
        hands_results = hands.process(frame_rgb)
        pose_results = pose.process(frame_rgb)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        face_detected = bool(len(faces))
        face_recognized = False

        if face_detected:
            for (x, y, w, h) in faces:
                face_roi = gray[y:y + h, x:x + w]
                match = cv2.compareHist(cv2.calcHist([known_face], [0], None, [256], [0, 256]),
                                        cv2.calcHist([face_roi], [0], None, [256], [0, 256]),
                                        cv2.HISTCMP_CORREL)
                if match > 0.8:
                    face_recognized = True

        # Process hands
        hand_count = 0
        fingertip_x = fingertip_y = -1
        if hands_results.multi_hand_landmarks:
            hand_count = len(hands_results.multi_hand_landmarks)
            for hand_landmarks in hands_results.multi_hand_landmarks:
                fingertip_x = int(hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].x * frame.shape[1])
                fingertip_y = int(hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y * frame.shape[0])
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Process body (one person)
        body_count = 0
        if pose_results.pose_landmarks:
            body_count = 2
            mp_draw.draw_landmarks(frame, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Write data to CSV
        writer.writerow([time.time(), hand_count, fingertip_x, fingertip_y, face_detected, face_recognized, body_count])

        # Display video feed
        cv2.imshow("Human Detection", frame)

        if cv2.waitKey(1) == 27:
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()