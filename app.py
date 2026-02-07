from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
import pyttsx3
import threading
import time
import numpy as np
import logging
from easyocr import Reader
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 15  # Reduced FPS for better performance
MIN_CONFIDENCE = 0.5
MAX_DISTANCE = 10.0
SPEECH_COOLDOWN = 3.0
FOCAL_LENGTH = 800
MIN_TEXT_READ_INTERVAL = 2.0  # Minimum interval between text readings in seconds


OBJECT_WIDTHS = {
   
    "person": 50, "bicycle": 100, "car": 180, "motorcycle": 120,
    "airplane": 3000, "bus": 300, "train": 300, "truck": 250,
    "boat": 400, 
    

    "traffic light": 30, "fire hydrant": 60, "stop sign": 60, 
    "parking meter": 30, "bench": 120,
    
    "bird": 20, "cat": 30, "dog": 40, "horse": 200,
    "sheep": 100, "cow": 200, "elephant": 350, "bear": 200,
    "zebra": 200, "giraffe": 300,
    
   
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
last_text_read_time = time.time()
MIN_TEXT_READ_INTERVAL = 1.0  # Reduced interval for faster response

# Initialize TTS engine
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 160)
tts_engine.setProperty('volume', 1.0)

# Initialize TTS engine
def init_tts():
    try:
        # Initialize engine with specific driver
        engine = pyttsx3.init()
        
        # Get available voices
        voices = engine.getProperty('voices')
        logger.info(f"Available voices: {[v.name for v in voices]}")
        
        # Set properties
        engine.setProperty('rate', 160)
        engine.setProperty('volume', 1.0)
        
        # Test the engine
        test_text = "Test initialization"
        engine.say(test_text)
        engine.runAndWait()
        
        logger.info("TTS engine initialized successfully")
        return engine
    except Exception as e:
        logger.error(f"TTS initialization failed: {e}")
        return None

# Initialize global engines
last_text_read_time = time.time()
tts_engine = init_tts()

# Initialize EasyOCR reader
reader = Reader(['en'])

# Camera thread with stabilization
def camera_thread():
    global current_frame, last_frame_time, last_text_read_time
    
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    def process_text(frame):
        try:
            # Resize frame for faster processing
            small_frame = cv2.resize(frame, (320, 240))
            
            # Convert frame to RGB for EasyOCR
            rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Use EasyOCR to detect text
            results = reader.readtext(rgb_frame, detail=0)
            
            if results:
                text = ' '.join(results)
                if text.strip() and time.time() - last_text_read_time > MIN_TEXT_READ_INTERVAL:
                    last_text_read_time = time.time()
                    if tts_engine:
                        tts_engine.say(f"I see: {text.strip()}")
                        tts_engine.runAndWait()
                        logger.info(f"Read text: {text.strip()}")
        except Exception as e:
            logger.error(f"Error processing text: {e}")

    while True:
        try:
            ret, frame = cap.read()
            if not ret:
                continue

            # Process frame for text
            process_text(frame)
        
            # Store frame for other threads
            current_frame = frame
            frame_ready.set()
            
            # Add debug logging
            if tts_engine:
                logger.info("TTS engine is active")
            else:
                logger.error("TTS engine is not initialized")
        
            # Control frame rate
            time.sleep(0.05)  # Reduced sleep time for faster processing
        except Exception:
            continue
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    frame_counter = 0
    process_every_n_frames = 2  # Process every 2nd frame
    
    while True:
        ret, frame = cap.read()
        if not ret:
            logger.error("Failed to capture frame")
            continue
            
        frame_counter += 1
        if frame_counter % process_every_n_frames != 0:
            continue  # Skip processing this frame
            
        # Update frame and signal detection thread
        current_frame = frame
        frame_ready.set()
        
        # Maintain target FPS
        current_time = time.time()
        time_diff = current_time - last_frame_time
        if time_diff < 1.0/TARGET_FPS:
            time.sleep(1.0/TARGET_FPS - time_diff)
        last_frame_time = current_time

def detection_thread():
    global detection_results
    
    model = YOLO('yolov8n.pt')  # Using small model for better performance
    
    # Performance monitoring
    process_time = 0
    frame_count = 0
    start_time = time.time()
    
    while True:
        # Wait for new frame
        frame_ready.wait()
        frame_ready.clear()
        
        if current_frame is None:
            continue
            
        # Process frame
        try:
            # Start timing
            start_process = time.time()
            
            # Process frame in smaller chunks
            height, width = current_frame.shape[:2]
            chunk_size = 200
            detections = []
            
            # Process frame in chunks
            for y in range(0, height, chunk_size):
                for x in range(0, width, chunk_size):
                    chunk = current_frame[y:y+chunk_size, x:x+chunk_size]
                    if chunk.size == 0:
                        continue
                        
                    # Only run detection if chunk has significant content
                    if np.mean(chunk) > 10:  # Skip mostly black chunks
                        chunk_results = model(chunk)[0]
                        
                        for box in chunk_results.boxes:
                            if box.conf[0] < MIN_CONFIDENCE:
                                continue
                                
                            cls = int(box.cls[0])
                            class_name = model.names[cls]
                            
                            # Get object width from dictionary
                            object_width = OBJECT_WIDTHS.get(class_name, DEFAULT_WIDTHS.get("other", 30))
                            
                            # Calculate distance
                            box_width = box.xywh[0][2]
                            distance = (object_width * FOCAL_LENGTH) / (box_width * 100)
                            distance = min(distance, MAX_DISTANCE)
                            
                            if distance <= MAX_DISTANCE:
                                # Adjust coordinates based on chunk position
                                box_xywh = box.xywh[0].tolist()
                                box_xywh[0] += x  # Add x offset
                                box_xywh[1] += y  # Add y offset
                                
                                detections.append({
                                    'class': class_name,
                                    'distance': distance,
                                    'x': box_xywh[0],
                                    'y': box_xywh[1],
                                    'confidence': float(box.conf[0])
                                })
            
            # Update detection results
            detection_results = {
                'detections': detections,
                'timestamp': time.time()
            }
            
            # Update performance monitoring
            process_time += time.time() - start_process
            frame_count += 1
            
            if frame_count % 10 == 0:  # Log performance every 10 frames
                avg_time = process_time / 10
                fps = 10 / process_time
                logger.info(f"Performance: FPS={fps:.1f}, Avg time={avg_time*1000:.1f}ms")
                process_time = 0
                frame_count = 0
                
        except Exception as e:
            logger.error(f"Detection error: {e}")
            time.sleep(0.1)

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