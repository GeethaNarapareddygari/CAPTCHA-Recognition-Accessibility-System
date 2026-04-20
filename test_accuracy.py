import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import os

# --- Configuration ---
MODEL_FILENAME = "captcha_model.h5"
LABEL_BINARIZER_FILENAME = "label_binarizer.pkl"
TEST_DATA_FOLDER = "test_captchas"  # <-- NEW: Point to your test folder
CAPTCHA_LENGTH = 5                  # <-- NEW: Set expected CAPTCHA length

# These values MUST match your training scripts
IMAGE_WIDTH = 20
IMAGE_HEIGHT = 20
MAX_CHAR_WIDTH_RATIO = 1.5 
MIN_CHAR_WIDTH = 15

# --- Load Model and Binarizer ---
print("Loading model and label binarizer...")
try:
    model = load_model(MODEL_FILENAME)
    with open(LABEL_BINARIZER_FILENAME, "rb") as f:
        lb = pickle.load(f)
except IOError:
    print(f"Error: Could not find '{MODEL_FILENAME}' or '{LABEL_BINARIZER_FILENAME}'.")
    print("Please make sure you have run train_model.py successfully.")
    exit()

# --- Preprocessing Function (Identical to solve_captcha.py) ---
def segment_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: Could not read image {image_path}. Skipping.")
        return []
        
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.copyMakeBorder(gray, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=[255, 255, 255])
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    letter_bounding_boxes = []
    for contour in contours:
        (x, y, w, h) = cv2.boundingRect(contour)
        if w / h > MAX_CHAR_WIDTH_RATIO and w > MIN_CHAR_WIDTH:
            half_width = w // 2
            letter_bounding_boxes.append((x, y, half_width, h))
            letter_bounding_boxes.append((x + half_width, y, half_width, h))
        else:
            letter_bounding_boxes.append((x, y, w, h))

    letter_bounding_boxes = sorted(letter_bounding_boxes, key=lambda x: x[0])
    
    character_images = []
    for (x, y, w, h) in letter_bounding_boxes:
        letter_image = gray[y-2:y+h+2, x-2:x+w+2]
        try:
            letter_image = cv2.resize(letter_image, (IMAGE_WIDTH, IMAGE_HEIGHT))
        except cv2.error:
            continue
            
        letter_image = np.expand_dims(letter_image, axis=2)
        letter_image = letter_image / 255.0
        character_images.append(letter_image)
        
    return character_images

# --- Main Testing Loop ---
print(f"Starting accuracy test on folder: '{TEST_DATA_FOLDER}'")

total_captchas = 0
correct_predictions = 0

# Loop over all images in the test folder
for filename in os.listdir(TEST_DATA_FOLDER):
    if not filename.endswith(".png"):
        continue

    total_captchas += 1
    
    # The correct answer is the filename
    correct_label = os.path.splitext(filename)[0]
    image_path = os.path.join(TEST_DATA_FOLDER, filename)
    
    # 1. Segment the image
    character_images = segment_image(image_path)

    # 2. Check if segmentation was successful
    if len(character_images) != len(correct_label):
        print(f"FAILED (Seg): {filename} -> Expected {len(correct_label)} chars, found {len(character_images)}")
        continue  # Mark as wrong and go to next image

    # 3. If segmentation is OK, predict
    X = np.array(character_images)
    predictions = model.predict(X, verbose=0) # verbose=0 makes it silent
    
    predicted_text = ""
    for pred in predictions:
        char_index = np.argmax(pred)
        predicted_char = lb.classes_[char_index]
        predicted_text += predicted_char
        
    # 4. Compare prediction to the correct label
    if predicted_text == correct_label:
        correct_predictions += 1
        print(f"  OK  : {filename} -> {predicted_text}")
    else:
        print(f"FAILED (Pred): {filename} -> {predicted_text} (Expected: {correct_label})")

# --- Final Accuracy Report ---
if total_captchas > 0:
    accuracy = (correct_predictions / total_captchas) * 100
    print("\n--- Test Complete ---")
    #print(f"Total Images:    {total_captchas}")
    #print(f"Correct:         {correct_predictions}")
    print(f"Accuracy:        {accuracy:.2f}%")
else:
    print(f"No test images found in '{TEST_DATA_FOLDER}'.")