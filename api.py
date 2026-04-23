from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from typing import List
from pydantic import BaseModel
import uvicorn
import sys
import os

# Ensure the root directory is in the Python path to fix FastAPI import errors
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.parser import parse_file
from utils.preprocessing import preprocess_text, remove_bias_indicators
from utils.skill_extraction import extract_skills, extract_experience
from utils.scoring import calculate_similarity, calculate_skill_match_score, calculate_experience_score, calculate_final_score
from models.embedding_model import embedding_model

app = FastAPI(title="Resume Screening API", description="AI API to rank resumes against a Job Description")

class CandidateResult(BaseModel):
    name: str
    skills: List[str]
    experience_years: int
    similarity_score: float
    skill_score: float
    experience_score: float
    final_score: float
    rank: int = 0

@app.post("/rank_resumes", response_model=List[CandidateResult])
async def rank_resumes(
    job_description: str = Form(...),
    resumes: List[UploadFile] = File(...)
):
    if not resumes:
        raise HTTPException(status_code=400, detail="No resumes uploaded")
        
    # Process JD
    jd_clean = preprocess_text(job_description)
    jd_skills = extract_skills(jd_clean)
    jd_exp = extract_experience(jd_clean)
    jd_embedding = embedding_model.get_embedding(jd_clean)
    
    results = []
    
    for resume in resumes:
        try:
            # Read file bytes
            file_bytes = await resume.read()
            filename = resume.filename
            
            # Use filename (without extension) as a rough candidate name if not parsable
            # In a real app, we'd use NER to find the name in the text
            candidate_name = filename.rsplit('.', 1)[0].replace('_', ' ').replace('-', ' ').title()
            
            # Parse text
            raw_text = parse_file(file_bytes, filename)
            
            # Preprocess and remove bias
            clean_text = preprocess_text(raw_text)
            unbiased_text = remove_bias_indicators(clean_text)
            
            # Extract features
            res_skills = extract_skills(unbiased_text)
            res_exp = extract_experience(unbiased_text)
            
            # Calculate embedding
            res_embedding = embedding_model.get_embedding(unbiased_text)
            
            # Scoring
            similarity = calculate_similarity(jd_embedding, res_embedding)
            skill_score = calculate_skill_match_score(res_skills, jd_skills)
            exp_score = calculate_experience_score(res_exp, jd_exp)
            
            final_score = calculate_final_score(similarity, skill_score, exp_score)
            
            results.append(CandidateResult(
                name=candidate_name,
                skills=res_skills,
                experience_years=res_exp,
                similarity_score=round(similarity * 100, 2),
                skill_score=round(skill_score * 100, 2),
                experience_score=round(exp_score * 100, 2),
                final_score=final_score
            ))
            
        except Exception as e:
            print(f"Error processing {resume.filename}: {e}")
            # Skip failed resumes
            continue
            
    # Sort by final score descending
    results.sort(key=lambda x: x.final_score, reverse=True)
    
    # Assign rank
    for i, res in enumerate(results):
        res.rank = i + 1
        
    return results

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8001, reload=True)
