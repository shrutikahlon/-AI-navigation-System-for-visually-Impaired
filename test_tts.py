import pyttsx3
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    # Initialize TTS engine
    engine = pyttsx3.init()
    
    # Get available voices
    voices = engine.getProperty('voices')
    logger.info(f"Available voices: {[v.name for v in voices]}")
    
    # Set properties
    engine.setProperty('rate', 160)
    engine.setProperty('volume', 1.0)
    
    # Test the engine
    test_text = "This is a test of the text-to-speech engine."
    logger.info("Speaking test text...")
    engine.say(test_text)
    engine.runAndWait()
    
    logger.info("TTS test completed successfully")
    
except Exception as e:
    logger.error(f"Error in TTS test: {e}")
