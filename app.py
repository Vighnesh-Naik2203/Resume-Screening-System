"""
import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def extract_text_from_pdf(file):
    pdf = PdfReader(file)
    text = ""
    for page in pdf.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\\n"
    return text.strip() if text else "No readable text found."

def rank_resumes(job_description, resumes):
    documents = [job_description] + resumes
    vectorizer = TfidfVectorizer().fit_transform(documents)
    vectors = vectorizer.toarray()
    
    job_description_vector = vectors[0]
    resume_vectors = vectors[1:]
    cosine_similarities = cosine_similarity([job_description_vector], resume_vectors).flatten()
    
    return cosine_similarities

st.title("AI Resume Screening & Ranking System")
job_description = st.text_area("Enter the job description")
uploaded_files = st.file_uploader("Upload PDF resumes", type=["pdf"], accept_multiple_files=True)

if uploaded_files and job_description:
    resumes = [extract_text_from_pdf(file) for file in uploaded_files]
    scores = rank_resumes(job_description, resumes)

    ranked_resumes = sorted(zip(uploaded_files, scores), key=lambda x: x[1], reverse=True)
    
    st.subheader("Ranked Resumes")
    for i, (file, score) in enumerate(ranked_resumes, start=1):
        st.write(f"{i}. {file.name} - Score: {score:.2f}")
"""
import streamlit as st
import pandas as pd
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------- PDF TEXT EXTRACTION --------
def extract_text_from_pdf(file):
    pdf = PdfReader(file)
    text = ""
    for page in pdf.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip() if text else "No readable text found."

# -------- RESUME RANKING FUNCTION --------
def rank_resumes(job_description, resumes):
    documents = [job_description] + resumes
    vectorizer = TfidfVectorizer().fit_transform(documents)
    vectors = vectorizer.toarray()
    
    job_vector = vectors[0]
    resume_vectors = vectors[1:]
    cosine_similarities = cosine_similarity([job_vector], resume_vectors).flatten()
    
    return cosine_similarities

# -------- STREAMLIT UI --------
st.title("AI Resume Screening & Ranking System")

job_description = st.text_area("Enter the Job Description")
uploaded_files = st.file_uploader("Upload PDF Resumes", type=["pdf"], accept_multiple_files=True)

if uploaded_files and job_description:
    resumes = [extract_text_from_pdf(file) for file in uploaded_files]
    scores = rank_resumes(job_description, resumes)

    # Create DataFrame for Ranking
    df = pd.DataFrame({
        "Resume Name": [file.name for file in uploaded_files],
        "Score": scores
    })

    # Sort by Score
    df = df.sort_values(by="Score", ascending=False).reset_index(drop=True)

    st.subheader("📋 Ranked Resumes Table")
    st.dataframe(df)

    st.subheader("📊 Resume Ranking Bar Chart")
    st.bar_chart(df.set_index("Resume Name"))