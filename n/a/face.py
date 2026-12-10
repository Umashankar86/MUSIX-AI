import nltk
import speech_recognition as sr
import cv2
import numpy as np
import re
from collections import Counter
from tensorflow.keras.models import model_from_json
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
import time

# NLTK data download
nltk.download("punkt_tab")
nltk.download('punkt')
nltk.download('stopwords')

# Initialize Spotify API client
sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials())

# List of unwanted words (stopwords)
UNWANTED_WORDS = set(nltk.corpus.stopwords.words('english') + 
                     ['the', 'is', 'in', 'on', 'at', 'to', 'a', 'of', 'and', 'with'])

# Load emotion detection model
with open('emotion_model.json', 'r') as json_file:
    loaded_model_json = json_file.read()
emotion_model = model_from_json(loaded_model_json)
emotion_model.load_weights('emotion_model.weights.h5')

# Emotion labels
emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful",
                3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}

# Function to tokenize and filter sentence
def tokenize_and_filter(sentence):
    tokens = nltk.word_tokenize(sentence.lower())
    tokens = [re.sub(r'\W+', '', token) for token in tokens if token.isalnum()]
    tokens = [token for token in tokens if token not in UNWANTED_WORDS]
    return tokens

# Function to extract important words
def extract_important_words(sentence):
    tokens = tokenize_and_filter(sentence)
    if not tokens:
        return ["No valid words"]

    word_counts = Counter(tokens)
    total_words = len(tokens)
    word_scores = {word: count / total_words for word, count in word_counts.items()}

    # Sort words by their score and return the list of important words
    important_words = sorted(word_scores, key=word_scores.get, reverse=True)
    return important_words

# Function to detect face and predict emotion (over 10 seconds)
def detect_face_and_emotion():
    cap = cv2.VideoCapture(0)  # Open camera feed
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    emotions_over_time = []  # To store detected emotions over 10 seconds

    print("Face detection started... You have 10 seconds to show your face.")
    time.sleep(2)  # Initial delay to adjust yourself in front of the camera

    start_time = time.time()  # Track 10 seconds

    while time.time() - start_time < 10:
        ret, frame = cap.read()  # Capture frame-by-frame
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            # Draw rectangle around the face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            # Preprocess the face region for emotion detection
            roi_gray = gray[y:y+h, x:x+w]
            cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)

            # Predict emotion
            emotion_prediction = emotion_model.predict(cropped_img)
            maxindex = int(np.argmax(emotion_prediction))
            detected_emotion = emotion_dict[maxindex]
            
            # Append detected emotion to list
            emotions_over_time.append(detected_emotion)

            # Display emotion on the screen
            cv2.putText(frame, detected_emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        # Show the resulting frame
        cv2.imshow('Emotion Detector', frame)

        # Break if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()  # Release the camera
    cv2.destroyAllWindows()  # Close the window

    # Find the most frequent emotion over the 10-second period
    if emotions_over_time:
        most_frequent_emotion = Counter(emotions_over_time).most_common(1)[0][0]
        print(f"Most frequent emotion detected: {most_frequent_emotion}")
    else:
        most_frequent_emotion = "Neutral"

    return most_frequent_emotion

# Function to recognize speech and transcribe to text
def speech_to_text():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Please speak now...")
        audio = recognizer.listen(source)
    try:
        print("Recognizing speech...")
        text = recognizer.recognize_google(audio)
        print(f"Transcribed Text: {text}")
        return text
    except sr.UnknownValueError:
        print("Sorry, I could not understand the audio.")
        return ""
    except sr.RequestError:
        print("API request error.")
        return ""

# Function to search for playlists on Spotify based on emotion and keywords
def search_playlists_on_spotify(emotion, keywords):
    query = emotion + ' ' + ' '.join(keywords)
    results = sp.search(q=query, type='playlist', limit=5)
    print(f"Playlists based on emotion '{emotion}' and keywords '{keywords}':")
    for idx, playlist in enumerate(results['playlists']['items']):
        print(f"{idx + 1}. {playlist['name']} by {playlist['owner']['display_name']} - {playlist['external_urls']['spotify']}")

# Main function integrating all components
# Main function integrating all components
def main():
    print("Choose input methods (enter comma-separated values):")
    print("1. Face detection")
    print("2. Text input")
    print("3. Voice input")

    options = input("Enter your choices (e.g., '1,2' for Face detection and Text input): ")
    options = set(options.strip().split(','))

    emotion = ""
    keywords = []

    if '1' in options:
        print("Using face detection...")
        emotion = detect_face_and_emotion()

    if '2' in options:
        transcribed_text = input("Enter a sentence or phrase: ")
        if transcribed_text:
            keywords = extract_important_words(transcribed_text)
            print(f"Important words: {keywords}")

    if '3' in options:
        transcribed_text = speech_to_text()
        if transcribed_text:
            keywords = extract_important_words(transcribed_text)
            print(f"Important words: {keywords}")

    if not keywords:
        keywords = [""]

    if not emotion or emotion=='Neutral':
        emotion = ""  # Default emotion if not detected

    # Search for playlists on Spotify based on emotion and keywords
    search_playlists_on_spotify(emotion, keywords)


if __name__ == "__main__":
    main()
