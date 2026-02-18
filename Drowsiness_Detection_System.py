import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist
from playsound import playsound
import threading
import pyttsx3
import geopy.distance
import geocoder
import math
import os
import time
import tensorflow as tf
import queue
import math
import requests

# Initialize MediaPipe Face Mesh and Face Detection
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

# Constants
EYE_ASPECT_RATIO_CONSEC_FRAMES = 30  # ~2 seconds at 30 FPS
HEAD_TILT_THRESHOLD = 20  # Degrees
YAWN_CONSEC_FRAMES = 30  # ~3 seconds at 30 FPS
SUNGLASSES_CONFIDENCE_THRESHOLD = 0.7  # Confidence for sunglasses announcement
alert_thread_running = False
img_size = (224, 224)
labels = ['sunglasses', 'with_glasses', 'without_glasses']
MESSAGE_DURATION = 5  # Duration in seconds for temporary messages

# Facial landmarks
LEFT_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]
MOUTH_LANDMARKS = [61, 291, 185, 40, 39, 37, 0, 17, 13, 14, 178]
NOSE_TIP_LANDMARK = 1
CHIN_LANDMARK = 199
FOREHEAD_CENTER_LANDMARK = 10

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# Audio queue for thread-safe announcements
audio_queue = queue.Queue()
audio_thread_running = False

# List to store temporary announcement messages with timestamps
announcement_messages = []  # Format: [(message, timestamp), ...]

# Load glasses detection model
try:
    model = tf.keras.models.load_model('mobilenetv2_glasses_model.h5')
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Nearby rest areas
nearby_rest_areas = [
    {"name": "Cafe Coffee Day, Lonavala", "coords": (18.5216, 73.8567)},
    {"name": "Local Bakery, Pune", "coords": (18.5185, 73.8550)},
    {"name": "Express Cafe, Wakad", "coords": (18.5203, 73.8572)},
    {"name": "Dhabha Junction, NH48 near Kolhapur", "coords": (16.7050, 74.2433)},
    {"name": "Highway King, Nashik", "coords": (19.9975, 73.7898)},
]

# Function to calculate Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C) if C > 0 else 0

# Function to calculate Mouth Aspect Ratio (MAR)
def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[2], mouth[10])
    B = dist.euclidean(mouth[4], mouth[8])
    C = dist.euclidean(mouth[0], mouth[6])
    return (A + B) / (2.0 * C) if C > 0 else 0

# Function to calculate head tilt angle
def head_tilt_angle(nose_tip, chin, forehead):
    vector1 = np.array(nose_tip) - np.array(forehead)
    vector2 = np.array(chin) - np.array(nose_tip)
    angle = math.degrees(math.atan2(vector2[1], vector2[0]) - math.atan2(vector1[1], vector1[0]))
    return abs(angle)

# Your gomaps.pro API key (NOT a Google API key)
API_KEY = 'AlzaSyYwOHviQs1pG1Ctec5Ea7QBsAqJIRnOKgY'

def get_current_location():
    g = geocoder.ip('me')
    if g.ok:
        return g.latlng
    else:
        raise Exception("Could not determine current location.")

# Function to find nearest rest area
def find_nearest_rest_area(lat, lng):
    keywords = "tea stall|hotel|cafe|dhaba|restaurant"

    url = (
        f"https://maps.gomaps.pro/maps/api/place/nearbysearch/json?"
        f"location={lat},{lng}"
        #f"&radius=10000"
        f"&keyword={keywords}"
        f"&rankby=distance"
        f"&key={API_KEY}"
    )

    response = requests.get(url)
    data = response.json()

    if data.get("status") != "OK":
        raise Exception(f"GoMaps API error: {data.get('status')} - {data.get('error_message')}")

    results = data.get("results", [])
    if not results:
        raise Exception("No suitable places found within 10 km.")

    return results[0]

# Function to play alert sound
def play_alert_sound():
    global alert_thread_running, drowsiness_detected
    alert_thread_running = True
    while drowsiness_detected:
        # Using absolute path as per the original script's comment
        playsound('D:/MY FILES/Python DS/Drowsiness_Detection_System/alert_sound/alert.wav')
        time.sleep(1)
    alert_thread_running = False

# Function to handle audio announcements
def audio_handler():
    global audio_thread_running
    audio_thread_running = True
    while audio_thread_running:
        try:
            message = audio_queue.get(timeout=1)
            print(f"Playing audio: {message}")
            engine.say(message)
            engine.runAndWait()
            audio_queue.task_done()
            time.sleep(0.5)
        except queue.Empty:
            continue
    audio_thread_running = False

def calculate_distance_km(lat1, lon1, lat2, lon2):
    # Radius of Earth in kilometers
    R = 6371.0

    # Convert degrees to radians
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    # Haversine formula
    a = math.sin(delta_phi / 2)**2 + \
        math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    distance = R * c
    return distance    

# Function to announce recovery or rest area message
def announce_recovery_message():
    print("Fetching your current location...")
    lat, lng = 17.363373,78.475346

    place = find_nearest_rest_area(lat, lng)

    name = place.get("name", "Rest Place")
    location = place["geometry"]["location"]
    place_id = place.get("place_id")

    current_location = (location['lat'], location['lng'])

    distance_km = calculate_distance_km(lat, lng, location['lat'], location['lng'])

    if location != (0.0, 0.0):
        message = f"Hey, you are looking drowsy. Please take rest. The nearest rest stop is {name}, approximately {distance_km:.2f} kilometers away."
    else:
        message = "No rest area found within 10 kilometers."
    print(f"Queueing message from announce_recovery_message: {message}")
    audio_queue.put(message)
    # Add message to temporary display list with timestamp
    announcement_messages.append((message, time.time()))
    print(f"Added to announcement_messages: {message}")

# Function to announce sunglasses removal
def announce_sunglasses_removal():
    global sunglasses_detected
    while sunglasses_detected:
        message = "Please remove your sunglasses"
        print(f"Queueing message from announce_sunglasses_removal: {message}")
        audio_queue.put(message)
        # Add message to temporary display list with timestamp
        announcement_messages.append((message, time.time()))
        print(f"Added to announcement_messages: {message}")
        time.sleep(3)

# Start video capture
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Unable to access the camera.")
    exit()

# Set lower resolution for low-quality cameras
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Start audio handler thread
audio_thread = threading.Thread(target=audio_handler, daemon=True)
audio_thread.start()

# Initialize variables
frame_counter = 0
yawn_counter = 0
drowsiness_detected = False
yawn_detected = False
recovery_announced = False
sunglasses_detected = False
sunglasses_thread = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Unable to access the camera.")
        break

    # Preprocess frame for face mesh (drowsiness detection)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enhanced_frame = cv2.equalizeHist(gray_frame)
    rgb_frame_mesh = cv2.cvtColor(enhanced_frame, cv2.COLOR_GRAY2RGB)

    # Calculate brightness
    brightness = np.mean(gray_frame)
    # Adjust thresholds based on brightness
    if brightness < 50:
        EYE_ASPECT_RATIO_THRESHOLD = 0.20
        YAWN_THRESHOLD = 0.55
    else:
        EYE_ASPECT_RATIO_THRESHOLD = 0.25
        YAWN_THRESHOLD = 0.6

    # Process frame for face mesh (drowsiness)
    results_mesh = face_mesh.process(rgb_frame_mesh)
    # Process frame for face detection (glasses)
    rgb_frame_detection = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results_detection = face_detection.process(rgb_frame_detection)

    # Glasses detection
    if results_detection.detections:
        for detection in results_detection.detections:
            bboxC = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x = int(bboxC.xmin * w)
            y = int(bboxC.ymin * h)
            box_width = int(bboxC.width * w)
            box_height = int(bboxC.height * h)
            x, y = max(0, x), max(0, y)
            face = frame[y:y+box_height, x:x+box_width]

            try:
                face_resized = cv2.resize(face, img_size)
                lab = cv2.cvtColor(face_resized, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                cl = clahe.apply(l)
                enhanced_lab = cv2.merge((cl, a, b))
                face_clahe = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
                gamma = 1.5
                invGamma = 1.0 / gamma
                table = np.array([(i / 255.0) ** invGamma * 255 for i in np.arange(0, 256)]).astype("uint8")
                face_enhanced = cv2.LUT(face_clahe, table)

                input_img = face_enhanced / 255.0
                input_img = np.expand_dims(input_img, axis=0)
                pred = model.predict(input_img, verbose=0)
                class_idx = np.argmax(pred)
                confidence = np.max(pred)
                label = labels[class_idx]

                # Log prediction for debugging
                print(f"Glasses prediction: {label}, Confidence: {confidence:.2f}")

                # Draw rectangle and label
                cv2.rectangle(frame, (x, y), (x + box_width, y + box_height), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} ({confidence:.2f})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

                # Trigger sunglasses announcement
                if label == 'sunglasses' and confidence >= SUNGLASSES_CONFIDENCE_THRESHOLD and not sunglasses_detected:
                    sunglasses_detected = True
                    if sunglasses_thread is None or not sunglasses_thread.is_alive():
                        sunglasses_thread = threading.Thread(target=announce_sunglasses_removal, daemon=True)
                        sunglasses_thread.start()
                elif (label != 'sunglasses' or confidence < SUNGLASSES_CONFIDENCE_THRESHOLD) and sunglasses_detected:
                    sunglasses_detected = False
                    if sunglasses_thread and sunglasses_thread.is_alive():
                        sunglasses_thread.join(timeout=0.5)
            except Exception as e:
                print(f"Error in glasses detection: {e}")
    else:
        cv2.putText(frame, "No face detected", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        if sunglasses_detected:
            sunglasses_detected = False
            if sunglasses_thread and sunglasses_thread.is_alive():
                sunglasses_thread.join(timeout=0.5)

    # Drowsiness detection
    if results_mesh.multi_face_landmarks:
        for face_landmarks in results_mesh.multi_face_landmarks:
            # Relaxed visibility: accept if at least 3/6 landmarks are valid
            left_eye_visible = sum(1 for idx in LEFT_EYE_LANDMARKS if 0 <= face_landmarks.landmark[idx].x <= 1 and 
                                   0 <= face_landmarks.landmark[idx].y <= 1) >= 3
            right_eye_visible = sum(1 for idx in RIGHT_EYE_LANDMARKS if 0 <= face_landmarks.landmark[idx].x <= 1 and 
                                    0 <= face_landmarks.landmark[idx].y <= 1) >= 3

            leftEAR, rightEAR = None, None
            if left_eye_visible:
                left_eye = [(int(face_landmarks.landmark[idx].x * frame.shape[1]), 
                             int(face_landmarks.landmark[idx].y * frame.shape[0])) for idx in LEFT_EYE_LANDMARKS]
                leftEAR = eye_aspect_ratio(left_eye)
            if right_eye_visible:
                right_eye = [(int(face_landmarks.landmark[idx].x * frame.shape[1]), 
                              int(face_landmarks.landmark[idx].y * frame.shape[0])) for idx in RIGHT_EYE_LANDMARKS]
                rightEAR = eye_aspect_ratio(right_eye)

            ear = (leftEAR + rightEAR) / 2.0 if leftEAR and rightEAR else leftEAR or rightEAR or 0
            mouth = [(int(face_landmarks.landmark[idx].x * frame.shape[1]), 
                      int(face_landmarks.landmark[idx].y * frame.shape[0])) for idx in MOUTH_LANDMARKS]
            mar = mouth_aspect_ratio(mouth)
            nose_tip = (int(face_landmarks.landmark[NOSE_TIP_LANDMARK].x * frame.shape[1]), 
                        int(face_landmarks.landmark[NOSE_TIP_LANDMARK].y * frame.shape[0]))
            chin = (int(face_landmarks.landmark[CHIN_LANDMARK].x * frame.shape[1]), 
                    int(face_landmarks.landmark[CHIN_LANDMARK].y * frame.shape[0]))
            forehead = (int(face_landmarks.landmark[FOREHEAD_CENTER_LANDMARK].x * frame.shape[1]), 
                        int(face_landmarks.landmark[FOREHEAD_CENTER_LANDMARK].y * frame.shape[0]))
            tilt_angle = head_tilt_angle(nose_tip, chin, forehead)

            # Log metrics for debugging
            if ear >= EYE_ASPECT_RATIO_THRESHOLD and tilt_angle <= HEAD_TILT_THRESHOLD and mar <= YAWN_THRESHOLD:
                print(f"No drowsiness: EAR={ear:.2f}, Tilt={tilt_angle:.1f}, MAR={mar:.2f}")
            elif ear == 0:
                print("No valid eye landmarks detected")

            # Drowsiness and yawn logic
            if (ear < EYE_ASPECT_RATIO_THRESHOLD and ear > 0) or tilt_angle > HEAD_TILT_THRESHOLD:
                frame_counter += 1
                yawn_detected = False
            else:
                frame_counter = 0
                if drowsiness_detected and not recovery_announced:
                    print("Drowsiness recovered, resetting state")
                    drowsiness_detected = False
                    recovery_announced = True
                    message = "Drowsiness no longer detected"
                    print(f"Queueing message from main loop (recovery): {message}")
                    audio_queue.put(message)
                    # Add message to temporary display list with timestamp
                    announcement_messages.append((message, time.time()))
                    print(f"Added to announcement_messages: {message}")
                    threading.Thread(target=announce_recovery_message, daemon=True).start()

            if mar > YAWN_THRESHOLD:
                yawn_counter += 1
            else:
                yawn_counter = 0

            if yawn_counter >= YAWN_CONSEC_FRAMES and not yawn_detected and not drowsiness_detected:
                yawn_detected = True
                message = "Yawn detected, consider taking a break"
                print(f"Queueing message from main loop (yawn): {message}")
                audio_queue.put(message)
                # Add message to temporary display list with timestamp
                announcement_messages.append((message, time.time()))
                print(f"Added to announcement_messages: {message}")
                threading.Thread(target=announce_recovery_message, daemon=True).start()

            if frame_counter >= EYE_ASPECT_RATIO_CONSEC_FRAMES or yawn_counter >= YAWN_CONSEC_FRAMES:
                if not drowsiness_detected:
                    print("Drowsiness detected, starting alert")
                    drowsiness_detected = True
                    yawn_detected = False
                    recovery_announced = False
                    message = "Drowsiness detected, stay alert"
                    print(f"Queueing message from main loop (drowsiness): {message}")
                    audio_queue.put(message)
                    # Add message to temporary display list with timestamp
                    announcement_messages.append((message, time.time()))
                    print(f"Added to announcement_messages: {message}")
                    threading.Thread(target=play_alert_sound, daemon=True).start()

            # Debugging overlays
            color = (0, 100, 0)
            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(frame, f"Tilt: {tilt_angle:.1f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(frame, f"Brightness: {brightness:.2f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(frame, f"Drowsy: {drowsiness_detected}", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    else:
        print("No face landmarks detected")

    # Display temporary announcement messages
    current_time = time.time()
    # Remove expired messages
    announcement_messages[:] = [(msg, ts) for msg, ts in announcement_messages if current_time - ts < MESSAGE_DURATION]
    # Display remaining messages on the right side
    if announcement_messages:
        print(f"Displaying messages: {[msg for msg, _ in announcement_messages]}")
    
    y_position = 30 # Start from top
    for message, _ in announcement_messages:
        # Split long messages into multiple lines if necessary
        max_width = 200  # Maximum width in pixels for each line
        words = message.split()
        lines = []
        current_line = []
        for word in words:
            current_line.append(word)
            test_line = " ".join(current_line)
            (text_width, _), _ = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            if text_width > max_width:
                current_line.pop()  # Remove the last word
                lines.append(" ".join(current_line))
                current_line = [word]
        if current_line:
            lines.append(" ".join(current_line))
        # Display each line
        for line in lines:
            cv2.putText(frame, line, (450, y_position), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            y_position += 20 # Move down for next line
        y_position += 10 # Extra spacing between messages

    # Display the video feed
    cv2.imshow("Drowsiness and Glasses Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
if cv2.getWindowProperty("Drowsiness and Glasses Detection", cv2.WND_PROP_VISIBLE) >= 0:
    cv2.destroyAllWindows()
face_mesh.close()
face_detection.close()
audio_thread_running = False
audio_thread.join(timeout=1)