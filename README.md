
# Drowsiness Detection System

## Overview
The Drowsiness Detection System is a real-time application designed to monitor driver alertness using computer vision and machine learning techniques. By analyzing facial landmarks, the system can detect signs of drowsiness, such as eye closure, yawning, head tilt, and whether the driver is wearing sunglasses. It also provides audio alerts and information about nearby rest areas to encourage safe driving practices.

## Features
- **Real-time Drowsiness Detection**: Monitors the driver's eye aspect ratio (EAR) and mouth aspect ratio (MAR) to assess drowsiness.
- **Yawn Detection**: Identifies yawning behavior as a sign of drowsiness.
- **Head Tilt Detection**: Monitors head position to detect potential drowsiness based on head tilt angles.
- **Sunglasses Detection**: Identifies if the driver is wearing sunglasses and prompts for their removal.
- **Audio Alerts**: Provides audio notifications when drowsiness, yawning, or sunglasses are detected.
- **Nearby Rest Area Suggestions**: Uses geolocation to suggest nearby rest areas for the driver to take a break.

## Technologies Used
- **Python**: The programming language used for the implementation.
- **OpenCV**: For real-time computer vision tasks.
- **MediaPipe**: For facial landmark detection.
- **TensorFlow**: For machine learning model inference.
- **Pyttsx3**: For text-to-speech functionality.
- **Geopy & Geocoder**: For location services.

## Model Files
- **Glasses Detection Model**: `mobilenetv2_glasses_model.h5` (used for detecting whether the driver is wearing sunglasses).
- **Drowsiness Detection Model**: Pre-trained model used for detecting drowsiness based on facial landmarks.

## Requirements
To run this project, you need the following software installed:
- Python (version 3.8 to 3.10)
- A webcam for real-time video capture (recommended for accurate classification results, as MediaPipe may not perform well in low-light conditions).

### Python Packages
The following Python packages are required:
- `opencv-python`
- `mediapipe`
- `numpy`
- `scipy`
- `playsound`
- `tensorflow`
- `pyttsx3`
- `geopy`
- `geocoder`

```bash
pip install -r requirements.md
```

## Usage
Run the main detection script:

```bash
python Drowsiness_Detection_System.py
```
- The script will open a video window showing the live camera feed.
- When drowsiness is detected, it will play an alert sound and announce a message via text-to-speech.
- Press Ctrl+C to stop the program.

## License
This project is provided as-is without any warranty. You may use and modify it according to your needs.

# Driver-Drowsiness-Detection-System
Driver Drowsiness Detection System using Computer Vision and Deep Learning. It monitors eye closure, yawning, head tilt, and sunglasses detection in real time using MediaPipe and TensorFlow. If fatigue is detected, it triggers voice alerts and suggests nearby rest areas to enhance road safety and prevent accidents.

