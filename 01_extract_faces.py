import os
import cv2
from mtcnn import MTCNN
import numpy as np
from tqdm import tqdm
import random
from sklearn.model_selection import train_test_split

# Initialize the MTCNN detector
detector = MTCNN()

def extract_faces_from_video(video_path, output_dir, frame_interval=10, label='real'):
    """
    Extracts faces from a video file and saves them to an output directory.
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % frame_interval == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = detector.detect_faces(rgb_frame)
            
            if detections:
                best_detection = max(detections, key=lambda x: x['confidence'])
                if best_detection['confidence'] > 0.9:
                    x, y, width, height = best_detection['box']
                    x, y = max(0, x), max(0, y)
                    face = frame[y:y+height, x:x+width]
                    
                    if face.size > 0:
                        face_resized = cv2.resize(face, (224, 224))
                        output_path = os.path.join(output_dir, f"{video_name}_f{frame_count:06d}.jpg")
                        cv2.imwrite(output_path, face_resized)
                        saved_count += 1
                    
        frame_count += 1
        
    cap.release()
    return saved_count

def create_train_val_split(input_dir, output_base_dir, test_size=0.2):
    """
    Creates train/validation split from processed images
    """
    real_dir = os.path.join(input_dir, 'real')
    fake_dir = os.path.join(input_dir, 'fake')
    
    real_images = [os.path.join(real_dir, f) for f in os.listdir(real_dir) if f.endswith('.jpg')]
    fake_images = [os.path.join(fake_dir, f) for f in os.listdir(fake_dir) if f.endswith('.jpg')]
    
    # Split real images
    real_train, real_val = train_test_split(real_images, test_size=test_size, random_state=42)
    fake_train, fake_val = train_test_split(fake_images, test_size=test_size, random_state=42)
    
    # Create directories
    train_real_dir = os.path.join(output_base_dir, 'train', 'real')
    train_fake_dir = os.path.join(output_base_dir, 'train', 'fake')
    val_real_dir = os.path.join(output_base_dir, 'val', 'real')
    val_fake_dir = os.path.join(output_base_dir, 'val', 'fake')
    
    for dir_path in [train_real_dir, train_fake_dir, val_real_dir, val_fake_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Move files to appropriate directories
    def move_files(file_list, destination_dir):
        for file_path in file_list:
            os.rename(file_path, os.path.join(destination_dir, os.path.basename(file_path)))
    
    move_files(real_train, train_real_dir)
    move_files(real_val, val_real_dir)
    move_files(fake_train, train_fake_dir)
    move_files(fake_val, val_fake_dir)
    
    print(f"Train/Validation split created:")
    print(f"Train Real: {len(real_train)}, Train Fake: {len(fake_train)}")
    print(f"Val Real: {len(real_val)}, Val Fake: {len(fake_val)}")

if __name__ == "__main__":
    base_dir = r"C:\Users\samal\Downloads\Deep_fake"
    
    # Input directories
    original_videos_root = os.path.join(base_dir, "DFD_original sequences")
    manipulated_videos_root = os.path.join(base_dir, "DFD_manipulated_sequences")
    
    # Output directories
    processed_dir = os.path.join(base_dir, "processed_data")
    output_real = os.path.join(processed_dir, "real")
    output_fake = os.path.join(processed_dir, "fake")
    
    # Find all video files
    video_extensions = ('.avi', '.mp4', '.mov', '.mkv')
    
    original_videos = []
    for root, dirs, files in os.walk(original_videos_root):
        for file in files:
            if file.lower().endswith(video_extensions):
                original_videos.append(os.path.join(root, file))
                
    manipulated_videos = []
    for root, dirs, files in os.walk(manipulated_videos_root):
        for file in files:
            if file.lower().endswith(video_extensions):
                manipulated_videos.append(os.path.join(root, file))
    
    print(f"Found {len(original_videos)} original videos")
    print(f"Found {len(manipulated_videos)} manipulated videos")
    
    # Process Real Videos
    total_real_faces = 0
    for video_path in tqdm(original_videos, desc="Processing REAL videos"):
        total_real_faces += extract_faces_from_video(video_path, output_real, frame_interval=15, label='real')
    
    # Process Fake Videos
    total_fake_faces = 0
    for video_path in tqdm(manipulated_videos, desc="Processing FAKE videos"):
        total_fake_faces += extract_faces_from_video(video_path, output_fake, frame_interval=15, label='fake')
    
    print(f"Total Real faces extracted: {total_real_faces}")
    print(f"Total Fake faces extracted: {total_fake_faces}")
    
    # Create train/validation split
    create_train_val_split(processed_dir, os.path.join(base_dir, "dataset"))
    
    print("Data preprocessing complete!")