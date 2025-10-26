# preprocess.py
import librosa
import numpy as np

def extract_mfcc(audio_path, sr=16000, n_mfcc=40, max_len=100):
    """
    Load an audio file and extract MFCC features.

    Parameters:
        audio_path: str - path to .wav file
        sr: int - sample rate
        n_mfcc: int - number of MFCC coefficients
        max_len: int - number of time frames to pad/truncate to

    Returns:
        np.ndarray of shape (n_mfcc, max_len)
    """
    y, _ = librosa.load(audio_path, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    
    # Pad or truncate for uniform input length
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    
    return mfcc
