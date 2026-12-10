import cv2
import numpy as np
from tensorflow.keras.models import model_from_json

# Load the emotion detection model
def load_model():
    with open('emotion_model.json', 'r') as json_file:
        loaded_model_json = json_file.read()
    emotion_model = model_from_json(loaded_model_json)
    emotion_model.load_weights('emotion_model.weights.h5')
    return emotion_model

# Emotion labels
emotion_dict = {
    0: "Angry",
    1: "Disgusted",
    2: "Fearful",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprised"
}

# Function to detect emotion from an image
def detect_emotion_from_image(image_path):
    # Load the pre-trained model
    emotion_model = load_model()

    # Load the image and preprocess it
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Detect faces in the image
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    # Process each face found
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
        
        # Predict the emotion
        emotion_prediction = emotion_model.predict(cropped_img)
        maxindex = int(np.argmax(emotion_prediction))
        detected_emotion = emotion_dict[maxindex]
        
        # Print the detected emotion
        print(f"Detected emotion: {detected_emotion}")

        # Draw rectangle around the face and put the predicted emotion
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(image, detected_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

    # Show the image with detected emotions
    cv2.imshow('Emotion Detection', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Main function to run the emotion detection
if __name__ == "__main__":
    # Path to the image file
    image_path = r"C:\Users\umash\Downloads\cry.jpg"  # Replace with your image path
    detect_emotion_from_image(image_path)

