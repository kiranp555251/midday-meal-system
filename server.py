from flask import Flask, request, jsonify
from flask_cors import CORS
import face_recognition
import numpy as np
import base64
from PIL import Image
import io
from datetime import datetime
import os

app = Flask(__name__)
CORS(app)

known_students = {}
total_meals_served = 0


# -----------------------------------------
# Convert Base64 to Image
# -----------------------------------------
def base64_to_image(base64_string):
    try:
        if "," in base64_string:
            base64_string = base64_string.split(",")[1]

        image_bytes = base64.b64decode(base64_string)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return np.array(image)

    except Exception as e:
        print("Image conversion error:", e)
        return None


# -----------------------------------------
# REGISTER STUDENT
# -----------------------------------------
@app.route("/register", methods=["POST"])
def register_student():
    try:
        data = request.json

        student_id = data.get("student_id")
        name = data.get("name")
        image_data = data.get("image")

        if not student_id or not name or not image_data:
            return jsonify({"message": "Missing required fields"}), 400

        image = base64_to_image(image_data)
        if image is None:
            return jsonify({"message": "Invalid image"}), 400

        face_locations = face_recognition.face_locations(image)

        if len(face_locations) == 0:
            return jsonify({"message": "No face detected"}), 400

        face_encoding = face_recognition.face_encodings(image, face_locations)[0]

        known_students[student_id] = {
            "name": name,
            "encoding": face_encoding,
            "last_meal_date": None
        }

        print(f"✅ Student Registered: {name}")

        return jsonify({
            "message": "Student registered successfully"
        }), 200

    except Exception as e:
        print("Register error:", e)
        return jsonify({"message": "Server error"}), 500


# -----------------------------------------
# VERIFY STUDENT
# -----------------------------------------
@app.route("/verify", methods=["POST"])
def verify_student():
    global total_meals_served

    try:
        data = request.json
        image_data = data.get("image")

        if not image_data:
            return jsonify({"message": "No image provided"}), 400

        image = base64_to_image(image_data)
        if image is None:
            return jsonify({"message": "Invalid image"}), 400

        face_locations = face_recognition.face_locations(image)

        if len(face_locations) == 0:
            return jsonify({"message": "No face detected"}), 400

        face_encoding = face_recognition.face_encodings(image, face_locations)[0]

        for student_id, student_data in known_students.items():

            distance = face_recognition.face_distance(
                [student_data["encoding"]], face_encoding
            )[0]

            if distance < 0.5:

                today = datetime.now().strftime("%Y-%m-%d")

                if student_data["last_meal_date"] == today:
                    print(f"⚠ Already Taken: {student_data['name']}")
                    return jsonify({
                        "message": "Meal already taken today",
                        "status": "already_taken",
                        "name": student_data["name"]
                    }), 200

                student_data["last_meal_date"] = today
                total_meals_served += 1

                print(f"🍽 Meal Allowed: {student_data['name']}")

                return jsonify({
                    "message": "Meal allowed",
                    "status": "allowed",
                    "name": student_data["name"]
                }), 200

        print("❌ Not Registered")

        return jsonify({
            "message": "Student not registered",
            "status": "not_registered"
        }), 200

    except Exception as e:
        print("Verify error:", e)
        return jsonify({"message": "Server error"}), 500


# -----------------------------------------
# STATUS API
# -----------------------------------------
@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "registered_students": len(known_students),
        "total_meals_served": total_meals_served
    })


# -----------------------------------------
# PRODUCTION SERVER (IMPORTANT FOR RENDER)
# -----------------------------------------
if __name__ == "__main__":
    print("🚀 Midday Meal System Started")

    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)