import os
import json
import time
from flask import Flask, request, jsonify, render_template
from google import genai
import pdfplumber
from dotenv import load_dotenv  # <--- NEW IMPORT

# ==============================
# CONFIG
# ==============================
# Load environment variables from .env file
load_dotenv()  # <--- THIS LOADS THE .ENV FILE

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Get the key securely from the environment
api_key = os.getenv("API_KEY") 

if not api_key:
    raise ValueError("No API key found! Please check your .env file.")

client = genai.Client(api_key=api_key)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ==============================
# PDF PARSING
# ==============================
# ==============================
# PDF PARSING (Updated with pdfplumber)
# ==============================
def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return ""

    # DEBUG: Print the first 500 characters to the terminal to check if it worked
    print("\n--- EXTRACTED RESUME TEXT (Preview) ---")
    print(text[:500]) 
    print("---------------------------------------\n")
    
    return text

# ==============================
# ATS MATCHING (Consolidated)
# ==============================
def analyze_documents(resume_text, jd_text):
    prompt = f"""
    You are an expert ATS (Applicant Tracking System) scanner. 
    Analyze the following Resume and Job Description.

    Resume Text:
    {resume_text}

    Job Description:
    {jd_text}

    Return a valid JSON object strictly with this structure:
    {{
        "match_percentage": "85", 
        "matching_skills": ["Skill1", "Skill2"],
        "missing_skills": ["Skill3", "Skill4"],
        "summary_analysis": "Brief explanation of the match.",
        "improvement_suggestions": ["Tip 1", "Tip 2"]
    }}
    """

    # Retry Configuration
    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            # Try using the standard Flash model
            response = client.models.generate_content(
                model="gemini-2.5-flash", 
                contents=prompt,
                config={
                    'response_mime_type': 'application/json'
                }
            )
            return json.loads(response.text)
            
        except Exception as e:
            error_msg = str(e)
            
            # If server is busy (503) or rate limited (429), wait and retry
            if "503" in error_msg or "429" in error_msg:
                print(f"⚠️ Server busy (Attempt {attempt+1}/{max_retries}). Retrying in 2 seconds...")
                time.sleep(3) # Wait 3 seconds before trying again
            else:
                # If it's a different error (like 404 or invalid key), fail immediately
                return {"error": f"Detailed Error: {error_msg}"}

    return {"error": "Server is too busy. Please try again in a minute."}

# ==============================
# ROUTES
# ==============================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    if "resume" not in request.files:
        return jsonify({"error": "Resume PDF is required"}), 400

    resume_file = request.files["resume"]
    jd_text = request.form.get("job_description")

    if not jd_text:
        return jsonify({"error": "Job description is required"}), 400

    # Save PDF
    pdf_path = os.path.join(app.config["UPLOAD_FOLDER"], resume_file.filename)
    resume_file.save(pdf_path)

    # Process
    resume_text = extract_text_from_pdf(pdf_path)
    analysis_result = analyze_documents(resume_text, jd_text)

    # Clean up (optional: delete file after processing)
    # os.remove(pdf_path)

    return jsonify(analysis_result)

if __name__ == "__main__":
    app.run(debug=True, port=8080)