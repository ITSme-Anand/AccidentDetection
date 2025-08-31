import numpy as np
import soundfile as sf
import tflite_runtime.interpreter as tflite
from python_speech_features import mfcc, delta
import time
import mpu6050
import pyaudio
import threading
import wave
import math
import subprocess
import gps

# Initialize sensor
sensor = mpu6050.mpu6050(0x68)

# === Sensor Reading ===
def read_sensor_data():
    accelerometer_data = sensor.get_accel_data()
    gyroscope_data = sensor.get_gyro_data()
    temperature = sensor.get_temp()
    return accelerometer_data, gyroscope_data, temperature

def compute_acceleration_magnitude(accel_data):
    x, y, z = accel_data['x'], accel_data['y'], accel_data['z']
    return math.sqrt(x ** 2 + y ** 2 + z ** 2)

# === Audio Recording ===
def record_audio():
    RATE = 16000
    CHANNELS = 1
    FORMAT = pyaudio.paInt16
    CHUNK = 1024
    RECORD_SECONDS = 5
    OUTPUT_FILENAME = "recorded_audio.wav"

    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
    print("🎙️ Recording...")

    frames = []
    for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
        data = stream.read(CHUNK)
        frames.append(data)

    print("✅ Recording finished.")
    stream.stop_stream()
    stream.close()
    p.terminate()

    with wave.open(OUTPUT_FILENAME, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(p.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))

    print(f"🔊 Audio saved to {OUTPUT_FILENAME}")

# === Feature Extraction ===
def load_and_process_audio(file_path, sr=16000, target_seconds=5):
    try:
        y, sr = sf.read(file_path)
        target_samples = target_seconds * sr
        if len(y) < target_samples:
            y = np.pad(y, (0, target_samples - len(y)))
        elif len(y) > target_samples:
            y = y[:target_samples]
        return y
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None

def extract_features(file_path, n_mfcc=13, sr=16000, target_seconds=5):
    try:
        y = load_and_process_audio(file_path, sr, target_seconds)
        if y is None:
            return None
        mfcc_features = mfcc(y, sr, numcep=n_mfcc)
        delta_mfcc = delta(mfcc_features, N=2)
        features = np.vstack((mfcc_features, delta_mfcc))
        return features.flatten()
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

# === GPS Functions ===
def get_gps_text():
    session = gps.gps(mode=gps.WATCH_ENABLE | gps.WATCH_NEWSTYLE)
    while True:
        try:
            report = session.next()
            if report['class'] == 'TPV':
                lat = getattr(report, 'lat', None)
                lon = getattr(report, 'lon', None)
                if lat is not None and lon is not None:
                    lat_str = f"{lat:.4f}"
                    lon_str = f"{lon:.4f}"
                    gps_string = f"{lat_str},{lon_str}"
                    if len(gps_string.encode('utf-8')) <= 22:
                        return gps_string
        except (KeyError, StopIteration, KeyboardInterrupt):
            print("GPS-text is not obtainable!")
            break
    return None

# === BLE Advertisement ===
def advertise_text(text):
    data_bytes = text.encode('utf-8')
    if len(data_bytes) > 22:
        print("Text too long for BLE advertisement.")
        return

    manufacturer_id = "FF FF"
    text_payload = ' '.join(f'{b:02x}' for b in data_bytes)
    payload_length = len(data_bytes) + 3
    full_payload = f"{payload_length:02x} FF {manufacturer_id} {text_payload}"
    full_cmd = f"sudo hcitool -i hci0 cmd 0x08 0x0008 {payload_length+1:02x} {full_payload}"

    try:
        subprocess.run("sudo hciconfig hci0 noleadv", shell=True, check=False)
        subprocess.run("sudo hciconfig hci0 up", shell=True, check=True)
        subprocess.run("sudo hciconfig hci0 leadv 3", shell=True, check=True)
        subprocess.run(full_cmd, shell=True, check=True)

        print(f"📡 Advertising BLE message: '{text}'")
    except subprocess.CalledProcessError as e:
        print(f"Error during BLE advertisement: {e}")

def ble_advertising_loop(text, repeat=1, interval=3):
    "Hello! I am inside the function of ble_advertisement"
    for _ in range(repeat):
        advertise_text(text)
        time.sleep(interval)

def start_ble_thread_with_gps():
    gps_data = get_gps_text()
    print('received the gps_data from the get_gps_text function:')
    print('I am going to start the thread of ble_advertising loop')
    if gps_data:
        ble_thread = threading.Thread(target=ble_advertising_loop, args=(gps_data,))
        ble_thread.start()

# === Model Prediction + Logic ===
def use_model_for_detection():
    audio_file = "recorded_audio.wav"
    feature_vector = extract_features(audio_file)

    if feature_vector is None:
        print("❌ Feature extraction failed.")
        return

    try:
        interpreter = tflite.Interpreter(model_path="model_v2.tflite")
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        input_data = np.expand_dims(feature_vector, axis=0).astype(np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()

        output_data = interpreter.get_tensor(output_details[0]['index'])
        predicted_class = (output_data > 0.5).astype(int)  # Threshold at 0.5

        accelerometer_data, _, _ = read_sensor_data()
        accel_magnitude = compute_acceleration_magnitude(accelerometer_data)

        print(f"📊 Model predicted class: {predicted_class}")
        print(f"📈 Acceleration magnitude: {accel_magnitude:.2f} m/s²")

        ACCEL_THRESHOLD = 0

        if predicted_class == 1 and accel_magnitude > ACCEL_THRESHOLD:
            print("🚨 Accident Detected! Launching GPS + BLE broadcast...")
            start_ble_thread_with_gps()
        else:
            print("✅ No accident detected.")

    except Exception as e:
        print(f"⚠️ Error during inference: {e}")

# === Threading + Main Loop ===
stop_flag = False

def run_sensor_continuously():
    while not stop_flag:
        accelerometer_data, gyroscope_data, temperature = read_sensor_data()
        print("📟 Sensor Readings -> Accel:", accelerometer_data, "| Gyro:", gyroscope_data, "| Temp:", temperature)
        time.sleep(4)

def run_model_async():
    model_thread = threading.Thread(target=use_model_for_detection)
    model_thread.start()

def main_loop():
    while not stop_flag:
        record_audio()
        run_model_async()
        time.sleep(1)  # Ensure model runs fully before next audio capture

# === Entry Point ===
if __name__ == "__main__":
    try:
        sensor_thread = threading.Thread(target=run_sensor_continuously)
        sensor_thread.daemon = True
        sensor_thread.start()
        main_loop()
    except KeyboardInterrupt:
        print("🛑 Interrupted by user. Exiting cleanly...")
        stop_flag = True
