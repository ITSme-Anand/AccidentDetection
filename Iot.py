import numpy as np
import soundfile as sf
import tflite_runtime.interpreter as tflite
from python_speech_features import mfcc, delta
import time

# ✅ Function to load and process audio (no librosa)
def load_and_process_audio(file_path, sr=16000, target_seconds=5):
    try:
        # Load the audio file using soundfile
        y, sr = sf.read(file_path)

        # Resample if necessary to match the target sample rate
        if sr != 16000:
            # Resample the audio if the sample rate is different from 16000
            import scipy.signal
            y = scipy.signal.resample(y, int(target_seconds * sr))
            sr = 16000

        # Calculate the target number of samples for 5 seconds of audio
        target_samples = target_seconds * sr

        # If the audio is shorter than 5 seconds, pad it
        if len(y) < target_samples:
            y = np.pad(y, (0, target_samples - len(y)))  # Pad with zeros (silence)

        # If the audio is longer than 5 seconds, truncate it
        elif len(y) > target_samples:
            y = y[:target_samples]  # Truncate the audio to the desired length

        # Return the processed audio
        return y

    except Exception as e:
        print(f"Error processing audio file {file_path}: {e}")
        return None

def extract_features(file_path, n_mfcc=13, sr=16000, target_seconds=5):
    try:
        # Load and process the audio file to a uniform length of 5 seconds
        y = load_and_process_audio(file_path, sr, target_seconds)  # Trim or pad to 5 secs

        if y is None:
            return None

        # Compute MFCC features using python_speech_features
        mfcc_features = mfcc(y, sr, numcep=n_mfcc)
        
        # Compute Delta (first derivative) of MFCC
        delta_mfcc = delta(mfcc_features, N=2)  # N is the number of delta coefficients
        
        # Stack MFCC and Delta together
        features = np.vstack((mfcc_features, delta_mfcc))

        # Flatten the features into a 1D array for model input
        feature_vector = features.flatten()

        return feature_vector
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None


# Measure the execution time
start_time = time.time()  # Record the start time

# Example audio file path (replace with your actual file)
audio_file = "recorded_audio.wav"

# Extract features from the audio file
feature_vector = extract_features(audio_file)

end_time = time.time()  # Record the end time

# Calculate and print the duration
execution_time = end_time - start_time
print(f"Feature extraction took {execution_time:.2f} seconds.")
print(len(feature_vector))

# Optionally, if the feature extraction fails
if feature_vector is None:
    print("Feature extraction failed.")
    
# Assuming feature_vector is already extracted and has length 12974
if feature_vector is not None:
    try:
        # Load the TensorFlow Lite model
        interpreter = tflite.Interpreter(model_path="model_v2.tflite")
        interpreter.allocate_tensors()

        # Get input and output tensor details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Check input tensor shape
        input_shape = input_details[0]['shape']
        print(f"Input tensor shape: {input_shape}")

        # Prepare input data (reshape to match model input shape if necessary)
        input_data = np.expand_dims(feature_vector, axis=0)  # Add batch dimension
        print(f"Input data shape: {input_data.shape}")

        # Ensure the input data is in FLOAT32 format
        interpreter.set_tensor(input_details[0]['index'], input_data.astype(np.float32))

        # Run inference
        interpreter.invoke()

        # Get the output tensor (model's prediction)
        output_data = interpreter.get_tensor(output_details[0]['index'])

        # Print the output
        print("Model Output:", output_data)

        # If it's a classification task, you might want to interpret the output
        predicted_class = np.argmax(output_data, axis=-1)  # Assuming softmax output
        print(f"Predicted class: {predicted_class}")

    except Exception as e:
        print(f"Error during inference: {e}")
else:
    print("Feature extraction failed. Please check the audio file.")
