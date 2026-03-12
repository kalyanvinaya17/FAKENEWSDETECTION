from flask import Flask, render_template, request
import pickle
import re
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Load known news dataset
df = pd.read_csv("news.csv")

# Clean text function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # keep letters and spaces only
    return text

# Clean known news and vectorize
df['cleaned_text'] = df['text'].apply(clean_text)
known_vectors = vectorizer.transform(df['cleaned_text'])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    news_text = request.form['news']
    cleaned_input = clean_text(news_text)
    vector_input = vectorizer.transform([cleaned_input])

    # Compute cosine similarity with known news
    similarities = cosine_similarity(vector_input, known_vectors)
    max_similarity = similarities.max()

    threshold = 0.7  # adjust for fuzzy matching
    prediction = "Data not found"
    confidence = "N/A"

    if max_similarity >= threshold:
        # Known news → predict REAL/FAKE
        prediction = model.predict(vector_input)[0]
        # Confidence based on similarity
        confidence = round(max_similarity * 100, 2)

    return render_template('index.html', prediction=prediction, confidence=confidence)

if __name__ == '__main__':
    app.run(debug=True)