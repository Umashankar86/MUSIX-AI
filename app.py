from flask import Flask, render_template, request, jsonify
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
nltk.download('punkt')
nltk.download('stopwords')

# Initialize Flask app
app = Flask(__name__)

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

    important_words = sorted(word_scores, key=word_scores.get, reverse=True)
    return important_words


# Function to detect face and predict emotion
# Function to detect face and predict emotion
def detect_face_and_emotion():
    cap = cv2.VideoCapture(0)  # Open the camera
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    emotions_over_time = []
    start_time = time.time()

    while time.time() - start_time < 10:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)

            emotion_prediction = emotion_model.predict(cropped_img)
            maxindex = int(np.argmax(emotion_prediction))
            detected_emotion = emotion_dict[maxindex]
            emotions_over_time.append(detected_emotion)

            # Draw a rectangle around the detected face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, detected_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        # Show the frame with the detected face
        cv2.imshow('Face Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to exit
            break

    cap.release()
    cv2.destroyAllWindows()

    if emotions_over_time:
        most_frequent_emotion = Counter(emotions_over_time).most_common(1)[0][0]
    else:
        most_frequent_emotion = ""  # Return empty string if no emotion is detected

    return most_frequent_emotion

# Function to recognize speech and transcribe to text
def speech_to_text():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        audio = recognizer.listen(source)
    try:
        text = recognizer.recognize_google(audio)
        return text
    except sr.UnknownValueError:
        return ""
    except sr.RequestError:
        return ""


# Modified function to search for playlists on Spotify based on emotion and keywords
# Modified function to search for playlists on Spotify based on emotion and keywords
# Modified function to search for playlists on Spotify based on emotion and keywords
def search_playlists_on_spotify(emotion, keywords):
    # Construct the query based on whether emotion is detected
    if emotion!="Not detected":
        query = emotion + ' ' + ' '.join(keywords)
    else:
        query = ' '.join(keywords)  # Only use keywords if no emotion

    # Print the constructed query before searching
    print(f"Constructed query for Spotify: '{query}'")
    
    results = sp.search(q=query, type='playlist', limit=5)
    print(f"Playlists based on emotion '{emotion if emotion else 'N/A'}' and keywords '{keywords}':")
    
    playlist_info = []
    for idx, playlist in enumerate(results['playlists']['items']):
        print(f"{idx + 1}. {playlist['name']} by {playlist['owner']['display_name']} - {playlist['external_urls']['spotify']}")
        playlist_info.append({
            'name': playlist['name'],
            'owner': playlist['owner']['display_name'],
            'link': playlist['external_urls']['spotify']
        })
        
    return playlist_info



# API to handle Spotify playlist search
@app.route('/search_playlists', methods=['POST'])
def search_playlists():
    data = request.json
    emotion = data.get('emotion', '')
    keywords = data.get('keywords', [])
    playlists = search_playlists_on_spotify(emotion, keywords)
    return jsonify({'playlists': playlists})


# API to handle face emotion detection
@app.route('/detect_emotion', methods=['POST'])
def detect_emotion():
    emotion = detect_face_and_emotion()
    return jsonify({'emotion': emotion})


# API to handle text input for keyword extraction
@app.route('/extract_keywords', methods=['POST'])
def extract_keywords():
    # Check if the request is JSON
    if not request.is_json:
        return jsonify({'error': 'Invalid content type, must be application/json'}), 415

    data = request.get_json()
    sentence = data.get('sentence', '')

    if not sentence:  # Ensure that sentence is provided
        return jsonify({'error': 'No sentence provided'}), 400

    keywords = extract_important_words(sentence)
    return jsonify({'keywords': keywords})


# API to handle voice input for keyword extraction
@app.route('/voice_to_keywords', methods=['POST'])
def voice_to_keywords():
    text = speech_to_text()
    keywords = extract_important_words(text) if text else []
    return jsonify({'keywords': keywords, 'text': text})


# Route for the home page
@app.route('/')
def index():
    return render_template('index.html')


# Run the app
if __name__ == "__main__":
    app.run(debug=True)
