import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import pyttsx3  # For text-to-speech
import os
import random  # To pick a random image

# --- Configuration ---
MODEL_FILENAME = "captcha_model.h5"
LABEL_BINARIZER_FILENAME = "label_binarizer.pkl" # <-- Fixed typo
TEST_DATA_FOLDER = "test"  # Point to the test folder

# These values MUST match train_model.py
IMAGE_WIDTH = 20
IMAGE_HEIGHT = 20

# These values MUST match prepare_data.py (the simple contour split)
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

# --- Preprocessing Function (MODIFIED) ---
def segment_image(image_path):
    # Read the image in grayscale
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: Could not read image {image_path}. Skipping.")
        return [], [] # <-- MODIFIED: Return two empty lists
        
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Add padding (same as in prepare_data.py)
    gray = cv2.copyMakeBorder(gray, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=[255, 255, 255])

    # Threshold (same as in prepare_data.py)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

    # Find contours
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    letter_bounding_boxes = []
    
    for contour in contours:
        (x, y, w, h) = cv2.boundingRect(contour)
        
        # Apply split logic (same as in prepare_data.py)
        if w / h > MAX_CHAR_WIDTH_RATIO and w > MIN_CHAR_WIDTH:
            half_width = w // 2
            letter_bounding_boxes.append((x, y, half_width, h))
            letter_bounding_boxes.append((x + half_width, y, half_width, h))
        else:
            letter_bounding_boxes.append((x, y, w, h))

    # Sort by x-coordinate
    letter_bounding_boxes = sorted(letter_bounding_boxes, key=lambda x: x[0])
    
    # Extract, pad, and resize each character for prediction
    character_images = []
    display_crops = [] # <-- NEW: List to hold images for display
    
    for (x, y, w, h) in letter_bounding_boxes:
        # Get letter from original grayscale image (with padding)
        letter_image = gray[y-2:y+h+2, x-2:x+w+2]
        
        # --- NEW: Save the original crop for display ---
        if letter_image.size > 0:
             display_crops.append(letter_image)
        # --- END NEW ---
        
        # Resize to standard model input size
        try:
            letter_image = cv2.resize(letter_image, (IMAGE_WIDTH, IMAGE_HEIGHT))
        except cv2.error:
            print(f"Warning: Skipping invalid contour fragment.")
            continue
            
        # Add channel dimension (for Keras)
        letter_image = np.expand_dims(letter_image, axis=2)
        
        # Rescale to [0, 1] (same as in train_model.py)
        letter_image = letter_image / 255.0
        
        character_images.append(letter_image)
        
    return character_images, display_crops # <-- MODIFIED: Return both lists

# --- Solve the CAPTCHA ---

# --- Get 5 random images from the test folder ---
try:
    test_images = [f for f in os.listdir(TEST_DATA_FOLDER) if f.endswith(".png")]
    if not test_images:
        print(f"Error: No .png files found in '{TEST_DATA_FOLDER}'.")
        exit()
        
    # Pick 5 random images
    num_to_sample = min(len(test_images), 5)
    images_to_solve = random.sample(test_images, num_to_sample)
    
except FileNotFoundError:
    print(f"Error: Test folder '{TEST_DATA_FOLDER}' not found.")
    exit()
# --- END OF SECTION ---


print(f"--- Solving {len(images_to_solve)} random CAPTCHAs ---")

# --- Loop over the 5 images ---
for image_name in images_to_solve:
    
    image_path_to_solve = os.path.join(TEST_DATA_FOLDER, image_name)
    correct_label = os.path.splitext(image_name)[0]
    
    print("\n---------------------------------")
    print(f"Solving: {image_name}")
    print(f"(Correct Answer is: {correct_label})")

    # 1. Get the list of preprocessed character images
    # --- MODIFIED: Get both lists back from the function ---
    character_images, display_crops = segment_image(image_path_to_solve)

    # --- Create a new engine for this loop iteration ---
    engine = pyttsx3.init()

    if not character_images:
        print("No characters were detected.")
        engine.say("No characters were detected.")
        engine.runAndWait()
        del engine # <-- Destroy this engine
        continue # Move to the next image in the loop
    
    # --- NEW: Display the segmented characters ---
    if display_crops:
        # Resize all crops to a standard height for easy viewing
        std_height = 40
        resized_crops = []
        for crop in display_crops:
            if crop.size == 0: continue
            r = std_height / float(crop.shape[0])
            dim = (int(crop.shape[1] * r), std_height)
            resized_crops.append(cv2.resize(crop, dim, interpolation=cv2.INTER_AREA))
        
        # Stitch all character images horizontally
        if resized_crops:
            stitched_image = np.hstack(resized_crops)
            cv2.imshow(f"Segmented: {image_name}", stitched_image)
            print(">>> Displaying segmented characters. Press any key to continue... <<<")
            cv2.waitKey(0) # Wait for you to press a key
            cv2.destroyAllWindows() # Close the image window
    # --- END NEW ---

    # 2. Convert list to a NumPy array for batch prediction
    X = np.array(character_images)
    
    # 3. Get predictions from the model
    predictions = model.predict(X, verbose=0)
    
    # 4. Decode the predictions
    predicted_text = ""
    for pred in predictions:
        # Get the index of the highest probability
        char_index = np.argmax(pred)
        # Convert index back to character label
        predicted_char = lb.classes_[char_index]
        predicted_text += predicted_char
        
    # 5. Print and speak the final result
    print(f"Predicted Text: {predicted_text}")
    
    # --- SPEECH FIX (with "capital" logic) ---
    speech_words = []
    for char in predicted_text:
        if char == "0":
            speech_words.append("zero")
        elif char.isupper():
            speech_words.append(f"capital {char}")
        elif char.islower():
            speech_words.append(char)
        else:
            speech_words.append(char) # For digits 1-9
    
    speech_text = ", ".join(speech_words) 
    # --- END OF FIX ---
    
    engine.say(f"The predicted text is {speech_text}")
    engine.runAndWait() # This waits for the audio to finish
    
    # --- NEW FIX: Force-delete the engine object ---
    del engine

print("\n---------------------------------")
print("Demo complete.")