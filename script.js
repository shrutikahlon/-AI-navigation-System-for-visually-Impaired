document.addEventListener('DOMContentLoaded', () => {
    const voiceToggle = document.getElementById('voice-toggle');
    const restartCameraBtn = document.getElementById('restart-camera');
    const cameraView = document.getElementById('camera-view');
    const cameraStatus = document.getElementById('camera-status');
    const detectionStatus = document.getElementById('detection-status');
    const detectionsList = document.getElementById('detections-list');
    const systemStatus = document.getElementById('status');
    
    let voiceEnabled = true;
    let cameraCheckInterval;
    
  
    function initCameraFeed() {
        cameraView.src = "/video_feed";
        updateCameraStatus();
    }
    
    function checkCameraStatus() {
        fetch('/camera_status')
            .then(response => response.json())
            .then(data => {
                if (data.status === 'active') {
                    cameraStatus.textContent = 'LIVE';
                    cameraStatus.className = 'status-badge status-active';
                } else {
                    cameraStatus.textContent = 'OFFLINE';
                    cameraStatus.className = 'status-badge status-inactive';
                    detectionStatus.textContent = data.message || "Camera issue detected";
                }
            })
            .catch(error => {
                console.error('Camera status check failed:', error);
                cameraStatus.textContent = 'ERROR';
                cameraStatus.className = 'status-badge status-inactive';
            });
    }
    
    // Toggle voice feedback
    voiceToggle.addEventListener('click', async () => {
        voiceToggle.disabled = true;
        try {
            const response = await fetch('/toggle_voice', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
            });
            
            const data = await response.json();
            voiceEnabled = data.status.includes('enabled');
            voiceToggle.textContent = voiceEnabled ? "🔊 Voice ON" : "🔇 Voice OFF";
            voiceToggle.classList.toggle('btn-primary', voiceEnabled);
            voiceToggle.classList.toggle('btn-outline', !voiceEnabled);
            
            // Announce status change if voice is enabled
            if (voiceEnabled) {
                speak(data.status);
            }
        } catch (error) {
            console.error('Voice toggle error:', error);
        } finally {
            voiceToggle.disabled = false;
        }
    });
    
    // Restart camera
    restartCameraBtn.addEventListener('click', async () => {
        restartCameraBtn.disabled = true;
        restartCameraBtn.textContent = "Restarting...";
        
        try {
            const response = await fetch('/restart_camera', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
            });
            
            const data = await response.json();
            if (data.status === 'success') {
                // Refresh the video feed
                cameraView.src = "";
                setTimeout(() => {
                    cameraView.src = "/video_feed";
                    checkCameraStatus();
                }, 500);
                
                speak("Camera restarted");
            } else {
                speak("Camera restart failed");
            }
        } catch (error) {
            console.error('Camera restart error:', error);
        } finally {
            restartCameraBtn.disabled = false;
            restartCameraBtn.textContent = "🔄 Restart Camera";
        }
    });
    
    // Text-to-speech function
    function speak(text) {
        if ('speechSynthesis' in window && voiceEnabled) {
            const utterance = new SpeechSynthesisUtterance(text);
            utterance.rate = 0.9;
            window.speechSynthesis.speak(utterance);
            
            // Add to detection log
            addDetectionLog(text);
        }
    }
    
    // Add to detection log
    function addDetectionLog(text) {
        const now = new Date();
        const timeString = now.toLocaleTimeString();
        const logItem = document.createElement('div');
        logItem.className = 'detection-item';
        logItem.innerHTML = `<strong>[${timeString}]</strong> ${text}`;
        detectionsList.prepend(logItem);
        
        // Limit log items
        if (detectionsList.children.length > 20) {
            detectionsList.removeChild(detectionsList.lastChild);
        }
    }
    
    // Handle camera feed errors
    cameraView.onerror = () => {
        cameraStatus.textContent = 'ERROR';
        cameraStatus.className = 'status-badge status-inactive';
        detectionStatus.textContent = "Camera feed error";
    };
    
    // Initialize everything
    initCameraFeed();
    cameraCheckInterval = setInterval(checkCameraStatus, 3000);
    
    // Initial announcement
    setTimeout(() => {
        speak("Vision Assistant is ready. Detection is active.");
    }, 1000);
    
    // Clean up on page unload
    window.addEventListener('beforeunload', () => {
        clearInterval(cameraCheckInterval);
    });
});