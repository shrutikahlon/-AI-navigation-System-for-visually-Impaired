from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
import pyttsx3
import threading
import time
import numpy as np
import logging
from collections import defaultdict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 24
MIN_CONFIDENCE = 0.5
MAX_DISTANCE = 10.0
SPEECH_COOLDOWN = 3.0
FOCAL_LENGTH = 800
DANGER_ZONE_DISTANCE = 200  # 2 meters in cm
WARNING_ZONE_DISTANCE = 300  # 3 meters in cm
WALL_THRESHOLD = 0.7  # Confidence threshold for wall detection
NAVIGATION_UPDATE_INTERVAL = 2.0  # Update navigation every 2 seconds

# Complete object dimensions (cm) for all YOLOv8 classes
OBJECT_WIDTHS = {
    # Person and vehicles
    "person": 50, "bicycle": 100, "car": 180, "motorcycle": 120,
    "airplane": 3000, "bus": 300, "train": 300, "truck": 250,
    "boat": 400, 
    
    # Traffic objects
    "traffic light": 30, "fire hydrant": 60, "stop sign": 60, 
    "parking meter": 30, "bench": 120,
    
    # Animals
    "bird": 20, "cat": 30, "dog": 40, "horse": 200,
    "sheep": 100, "cow": 200, "elephant": 350, "bear": 200,
    "zebra": 200, "giraffe": 300,
    
    # Sports equipment
    "frisbee": 30, "skis": 180, "snowboard": 150, "sports ball": 20,
    "kite": 80, "baseball bat": 90, "baseball glove": 30, 
    "skateboard": 80, "surfboard": 180, "tennis racket": 70,
    
    # Kitchen items
    "bottle": 8, "wine glass": 8, "cup": 10, "fork": 2,
    "knife": 2, "spoon": 2, "bowl": 15,
    
    # Food
    "banana": 15, "apple": 8, "sandwich": 12, "orange": 8,
    "broccoli": 15, "carrot": 20, "hot dog": 15, "pizza": 30,
    "donut": 10, "cake": 25,
    
    # Furniture
    "chair": 45, "couch": 200, "potted plant": 30, "bed": 200,
    "dining table": 90, "toilet": 50,
    
    # Electronics
    "tv": 100, "laptop": 40, "mouse": 10, "remote": 15,
    "keyboard": 45, "cell phone": 15, "microwave": 50,
    "oven": 60, "toaster": 30, "sink": 50, "refrigerator": 70,
    
    # Miscellaneous
    "book": 20, "clock": 30, "vase": 25, "scissors": 2,
    "teddy bear": 30, "hair drier": 20, "toothbrush": 2,
    "backpack": 40, "umbrella": 80, "handbag": 30, "tie": 10,
    "suitcase": 50
}

# Default widths for object categories
DEFAULT_WIDTHS = {
    "vehicle": 200, "animal": 50, "food": 15, "furniture": 100,
    "electronic": 40, "kitchenware": 30, "sports": 50, "other": 30
}

# Global variables
current_frame = None
frame_ready = threading.Event()
detection_results = None
audio_enabled = True
last_frame_time = time.time()
last_speech_time = time.time()
last_navigation_update = time.time()
last_navigation_command = ""

# Initialize TTS engine
def init_tts():
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 160)
        engine.setProperty('volume', 1.0)
        logger.info("TTS engine initialized")
        return engine
    except Exception as e:
        logger.error(f"TTS initialization failed: {e}")
        return None

# Camera thread with stabilization
def camera_thread():
    global current_frame, last_frame_time
    
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    
    while True:
        try:
            ret, frame = cap.read()
            if ret:
                current_frame = frame
                frame_ready.set()
                last_frame_time = time.time()
            else:
                logger.error("Failed to read frame")
                time.sleep(0.1)
        except Exception as e:
            logger.error(f"Camera error: {e}")
            time.sleep(0.1)

# Helper functions
def calculate_distance(box_width, object_width):
    """Calculate distance to object using perspective geometry"""
    if box_width == 0:
        return float('inf')
    return (FOCAL_LENGTH * object_width) / box_width

def is_wall_detected(frame):
    """Detect walls using edge detection"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Check for large vertical edges
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w > FRAME_WIDTH * 0.8 and h > FRAME_HEIGHT * 0.2:
            return True
    return False

def get_navigation_command(detections):
    """Determine navigation command based on object positions"""
    if not detections:
        return "clear"
    
    left_count = 0
    right_count = 0
    
    for detection in detections:
        box = detection.boxes[0]
        x_center = (box.x1 + box.x2) / 2
        
        if x_center < FRAME_WIDTH / 3:  # Left side
            left_count += 1
        elif x_center > (2 * FRAME_WIDTH) / 3:  # Right side
            right_count += 1
    
    if left_count > right_count:
        return "left"
    elif right_count > left_count:
        return "right"
    else:
        return "stop"

# Detection thread
def detection_thread():
    global detection_results, last_speech_time, last_navigation_update, last_navigation_command
    
    try:
        # Download model if not present
        try:
            model = YOLO("yolov8n.pt")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            model = YOLO("yolov8n.pt")  # Try downloading from hub
            
        tts_engine = init_tts()
        detection_history = defaultdict(float)
        logger.info("Model and TTS initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        return

    while True:
        try:
            if frame_ready.is_set() and current_frame is not None:
                frame_ready.clear()
                
                frame = current_frame.copy()
                results = model(frame, verbose=False)
                
                # Process detections and calculate distances
                for box in results[0].boxes:
                    obj_name = model.names[int(box.cls[0])]
                    confidence = float(box.conf[0])
                    
                    if confidence > MIN_CONFIDENCE:
                        # Get object width
                        if obj_name in OBJECT_WIDTHS:
                            obj_width = OBJECT_WIDTHS[obj_name]
                        else:
                            obj_width = DEFAULT_WIDTHS["other"]
                        
                        # Calculate distance
                        box_coords = box.xyxy[0].cpu().numpy()
                        width_px = box_coords[2] - box_coords[0]
                        distance = calculate_distance(width_px, obj_width)
                        
                        # Check danger zone
                        if distance < DANGER_ZONE_DISTANCE:
                            if audio_enabled and time.time() - last_speech_time > SPEECH_COOLDOWN:
                                tts_engine.say(f"Warning! {obj_name} is too close! Distance: {distance/100:.1f} meters")
                                last_speech_time = time.time()
                        
                        # Draw detection
                        x1, y1, x2, y2 = map(int, box_coords)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"{obj_name} {distance/100:.1f}m", (x1, y1 - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Wall detection
                if is_wall_detected(frame):
                    if audio_enabled and time.time() - last_speech_time > SPEECH_COOLDOWN:
                        tts_engine.say("Wall detected ahead! Be cautious!")
                        last_speech_time = time.time()
                
                # Navigation guidance
                current_time = time.time()
                if current_time - last_navigation_update > NAVIGATION_UPDATE_INTERVAL:
                    navigation_command = get_navigation_command(results[0])
                    if navigation_command != last_navigation_command:
                        if audio_enabled:
                            if navigation_command == "clear":
                                tts_engine.say("Path is clear ahead")
                            else:
                                tts_engine.say(f"Turn {navigation_command}")
                        last_navigation_command = navigation_command
                        last_navigation_update = current_time
                
                detection_results = frame
                frame_ready.set()
                
                # Process announcements
                announcements = []
                detected_objects = defaultdict(list)
                
                for box in results[0].boxes:
                    obj_name = model.names[int(box.cls[0])]
                    confidence = float(box.conf[0])
                    
                    if confidence > MIN_CONFIDENCE:
                        # Get object width
                        if obj_name in OBJECT_WIDTHS:
                            obj_width = OBJECT_WIDTHS[obj_name]
                        else:
                            obj_width = DEFAULT_WIDTHS["other"]
                        
                        # Calculate distance
                        box_coords = box.xyxy[0].cpu().numpy()
                        width_px = box_coords[2] - box_coords[0]
                        distance = calculate_distance(width_px, obj_width)
                        detected_objects[obj_name].append(distance)
                
                # Format announcements
                for obj_name, distances in detected_objects.items():
                    avg_distance = sum(distances) / len(distances)
                    
                    # Only announce if not recently announced
                    if time.time() - detection_history[obj_name] > SPEECH_COOLDOWN * 2:
                        count = len(distances)
                        if count > 1:
                            announcements.append(f"{count} {obj_name}s at {avg_distance:.1f} meters")
                        else:
                            announcements.append(f"{obj_name} at {avg_distance:.1f} meters")
                        detection_history[obj_name] = time.time()
                
                # Make announcements
                if announcements and audio_enabled and tts_engine:
                    announcement = ", ".join(announcements[:3])  # Limit to 3
                    tts_engine.say(announcement)
                    tts_engine.runAndWait()
                    last_spoken = time.time()
                
        except Exception as e:
            logger.error(f"Detection error: {e}")
            time.sleep(1)  # Add small delay on error to prevent CPU spike
            continue

# Video feed generator
def generate_frames():
    placeholder = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    cv2.putText(placeholder, "Camera Initializing...", (50, 240), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    
    last_good_frame = None
    frame_interval = 1.0 / TARGET_FPS
    last_time = time.time()
    
    while True:
        try:
            # Precise frame timing
            elapsed = time.time() - last_time
            sleep_time = max(0, frame_interval - elapsed)
            time.sleep(sleep_time)
            
            if detection_results is not None:
                frame = detection_results
                last_good_frame = frame
            elif last_good_frame is not None:
                frame = last_good_frame
            else:
                frame = placeholder
            
            ret, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                  b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            
            last_time = time.time()
            
        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield (b'--frame\r\n'
                  b'Content-Type: image/jpeg\r\n\r\n' + cv2.imencode('.jpg', placeholder)[1].tobytes() + b'\r\n')

# Flask routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                  mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/toggle_audio', methods=['POST'])
def toggle_audio():
    global audio_enabled
    audio_enabled = not audio_enabled
    return jsonify({'audio_enabled': audio_enabled})

@app.route('/status')
def status():
    return jsonify({
        'status': 'active',
        'camera': 'connected',
        'detection': 'running',
        'fps': TARGET_FPS
    })

if __name__ == '__main__':
    # Start threads
    threading.Thread(target=camera_thread, daemon=True).start()
    threading.Thread(target=detection_thread, daemon=True).start()
    
    # Run Flask
    app.run(host='0.0.0.0', port=5000, threaded=True)