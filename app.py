import streamlit as st
import requests
import pandas as pd
import json

st.set_page_config(page_title="Resume Screening System", page_icon="📄", layout="wide")

st.title("Intelligent Resume Screening and Ranking System")
st.markdown("Upload resumes and enter a job description to find the best matching candidates.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Job Description")
    job_description = st.text_area("Paste the job description here:", height=300)

with col2:
    st.subheader("Upload Resumes")
    uploaded_files = st.file_uploader("Upload PDF, DOCX, or TXT files", type=["pdf", "docx", "txt"], accept_multiple_files=True)

if st.button("Rank Candidates", type="primary"):
    if not job_description:
        st.warning("Please enter a job description.")
    elif not uploaded_files:
        st.warning("Please upload at least one resume.")
    else:
        with st.spinner("Processing resumes and calculating scores using local AI models..."):
            try:
                # Prepare files for request
                files = []
                for file in uploaded_files:
                    files.append(("resumes", (file.name, file.getvalue(), file.type)))
                
                data = {"job_description": job_description}
                
                # Make request to FastAPI backend
                response = requests.post("http://localhost:8001/rank_resumes", data=data, files=files)
                
                if response.status_code == 200:
                    results = response.json()
                    
                    if results:
                        st.success(f"Successfully processed {len(results)} candidates!")
                        
                        # Convert to DataFrame for display
                        df = pd.DataFrame(results)
                        
                        # Reorder columns for better UI
                        df = df[['rank', 'name', 'final_score', 'similarity_score', 'skill_score', 'experience_score', 'experience_years', 'skills']]
                        
                        st.subheader("Ranking Results")
                        st.dataframe(df.style.background_gradient(subset=['final_score'], cmap='Greens'))
                        
                        # Bar chart
                        st.subheader("Top Candidates Final Score")
                        chart_data = df[['name', 'final_score']].set_index('name')
                        st.bar_chart(chart_data)
                        
                        # CSV Download
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download Results as CSV",
                            data=csv,
                            file_name='ranked_candidates.csv',
                            mime='text/csv',
                        )
                        
                    else:
                        st.warning("No successful parses. Please check the uploaded files.")
                else:
                    st.error(f"Error from API: {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to the backend API. Is FastAPI running? (uvicorn api:app --reload --port 8001)")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")
