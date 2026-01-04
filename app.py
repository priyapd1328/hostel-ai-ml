from flask import Flask, request, jsonify
from flask_cors import CORS  # Import CORS
import joblib

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load models
category_model = joblib.load("category_model.pkl")
urgency_model = joblib.load("urgency_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        text = data.get("text", "")
        
        if not text:
            return jsonify({"error": "No text provided"}), 400

        vec = vectorizer.transform([text])
        category = category_model.predict(vec)[0]
        urgency = urgency_model.predict(vec)[0]

        return jsonify({
            "category": category,
            "urgency": urgency
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(port=5001, debug=True)