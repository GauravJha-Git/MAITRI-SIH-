# Emotion Detection System

## Overview
This project is a real-time emotion detection system developed for the Smart India Hackathon (SIH). It captures facial expressions and audio from a webcam, extracts relevant features, and predicts emotions using machine learning models. The system is designed for applications in mental health monitoring, human-computer interaction, and affective computing.

## Features
- **Real-time Face Detection**: Uses MTCNN for accurate face detection from webcam feed.
- **Audio Recording and Feature Extraction**: Records audio snippets and extracts MFCC (Mel-Frequency Cepstral Coefficients) for emotion analysis.
- **Emotion Prediction**: Currently uses a dummy predictor; can be integrated with trained models for emotions like happy, sad, angry, neutral.
- **Data Storage**: Stores captured samples (faces, audio, features) in a SQLite database for further processing.
- **Model Training**: Includes a trainer script for fine-tuning TensorFlow models with new labeled data.
- **Modular Design**: Easy to extend and integrate with web interfaces or other systems.

## Installation
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/emotion-detection-system.git
   cd emotion-detection-system
   ```

2. **Install Dependencies**:
   Ensure you have Python 3.8+ installed. Install required packages:
   ```bash
   pip install opencv-python mtcnn sounddevice soundfile librosa tensorflow numpy sqlite3
   ```

3. **Setup Folders**:
   The script automatically creates necessary directories (`blobs/frames`, `blobs/audio`, `blobs/audio_features`, `model/`).

## Running the Project
Follow these steps to set up and run the emotion detection system:

### Prerequisites
- Python 3.8 or higher
- Webcam connected to your system
- Microphone for audio recording
- Ensure all dependencies are installed (see Installation section)

### Step-by-Step Execution
1. **Prepare the Environment**:
   - Ensure you are in the project root directory.
   - Confirm that folders `blobs/frames`, `blobs/audio`, `blobs/audio_features`, and `model/` exist (created automatically if not).

2. **Run the Capture Pipeline**:
   - Execute the main script to start real-time emotion detection:
     ```bash
     python capture_pipeline.py
     ```
   - **What happens**:
     - Opens your webcam feed.
     - Detects faces using MTCNN.
     - Records 2 seconds of audio when a face is detected.
     - Extracts MFCC features from the audio.
     - Runs a dummy emotion prediction (replace with trained model).
     - Saves face image, audio file, features, and metadata to the database.
     - Displays the webcam feed in a window.
   - **Controls**: Press 'q' in the webcam window to stop the capture.
   - **Output**: Console logs each stored sample with ID and prediction.

3. **Train the Model (Optional)**:
   - After collecting labeled data (implement `load_new_labeled()` and `load_replay_samples()` in `trainer.py`):
     ```bash
     python trainer.py
     ```
   - **What happens**:
     - Loads the existing model from `model/latest.h5`.
     - Fine-tunes it with new and replay samples.
     - Saves the updated model back to `model/latest.h5`.

4. **View and Analyze Data**:
   - Open `data.db` with a SQLite browser to view stored samples.
   - Check generated files in `blobs/` directories.
   - For demo purposes, run the capture pipeline and observe the real-time detection.

### Expected Behavior
- The system runs continuously until interrupted.
- Samples are captured approximately every 0.2 seconds when a face is detected.
- Audio recording is 2 seconds at 16kHz.
- MFCC features are extracted and saved as NumPy arrays.
- Predictions are logged and stored (currently random for demo).

## Technologies Used
- **Python**: Core programming language.
- **OpenCV**: For webcam capture and image processing.
- **MTCNN**: Face detection.
- **Librosa**: Audio feature extraction (MFCC).
- **Sounddevice & Soundfile**: Audio recording and saving.
- **TensorFlow/Keras**: Machine learning for emotion prediction and training.
- **SQLite**: Data storage.
- **NumPy**: Numerical computations.

## Project Structure
```
.
├── capture_pipeline.py      # Main script for real-time capture and processing
├── preprocess.py            # MFCC extraction from audio
├── trainer.py               # Model training and fine-tuning
├── data.db                  # SQLite database for samples
├── blobs/
│   ├── frames/              # Saved face crops (JPG)
│   ├── audio/               # Recorded audio files (WAV)
│   └── audio_features/      # Extracted MFCC features (NPY)
├── model/
│   └── latest.h5            # Trained TensorFlow model
└── README.md                # This file
```

## Future Improvements
- Integrate a trained emotion recognition model instead of the dummy predictor.
- Add web interface using Flask/Django for remote monitoring.
- Implement real-time emotion feedback and analytics.
- Support for multiple emotions and multi-modal fusion (face + audio).
- Deploy on edge devices for offline use.

## Hackathon Context
This project was developed as part of the Smart India Hackathon (SIH), focusing on innovative solutions for emotion detection to aid in mental health and user experience enhancement. It demonstrates the integration of computer vision and audio processing for affective computing.

## Contributors
- [Your Name] - Developer

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments
- MTCNN for face detection.
- Librosa for audio processing.
- TensorFlow community for ML frameworks.
