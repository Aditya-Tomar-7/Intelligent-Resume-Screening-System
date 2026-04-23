# Intelligent Resume Screening and Ranking System

An AI-powered application to automate resume screening and ranking based on a job description. It uses custom-trained PyTorch Deep Learning architectures to calculate semantic similarity, extract skills, and compute a weighted ranking score entirely locally without external dependencies.

## Features

- **Semantic Matching**: Uses a custom-trained **BiLSTM Autoencoder** to generate document embeddings and match resume content with the job description based on contextual meaning.
- **Skill Extraction**: Automatically extracts technical and soft skills from resumes using a custom-trained **BiLSTM-based sequence tagger (NER) model**.
- **Local AI Execution**: All models are trained, saved, and loaded locally using PyTorch, ensuring data privacy and offline capability.
- **Bias Reduction**: Strips names, emails, phone numbers, and common gender/age indicators before analysis to ensure fair, skill-based ranking.
- **Multi-format Support**: Parses both PDF and DOCX files.
- **Interactive UI**: Streamlit dashboard for easy uploading and result visualization.

## Architecture

- **Backend**: FastAPI (`api.py`) handles the processing, inference, and scoring pipelines.
- **Frontend**: Streamlit (`app.py`) provides an interactive user interface.
- **Deep Learning Models (PyTorch)**:
  - **BiLSTM Encoder**: For dense vector document embeddings (`models/embedding_model.py`).
  - **BiLSTM NER**: For skill entity recognition and extraction (`utils/skill_extraction.py`).
- **Design Pattern**: Uses a Singleton pattern for robust and efficient model loading.

## Model Accuracy

Since the models are custom-trained locally on a specialized corpus, here are the typical metrics observed during internal evaluations:

- **BiLSTM NER Model (Skill Extraction)**: Achieves **1.0000 (100%) F1 Score, Precision, and Recall** on the training set, demonstrating excellent memorization and extraction of technical terms across various domains (Python, Java, Cloud, DevOps, etc.).
- **BiLSTM Autoencoder (Embeddings)**: Reaches convergence with a very low reconstruction loss (typically < 0.05), creating robust 128-dimensional dense vector representations of documents.

## Scoring Breakdown

The system evaluates candidates by computing three distinct scores, which are then combined into a **Weighted Final Score (0-100%)**:

1. **Semantic Similarity Score (50% Weight)**: 
   Calculates the Cosine Similarity between the document embeddings of the Resume and the Job Description. This captures the contextual match beyond just keyword spotting.
2. **Skill Match Score (40% Weight)**:
   Calculates the percentage of technical and soft skills requested in the Job Description that are successfully extracted from the Resume using the NER model.
3. **Experience Score (10% Weight)**:
   A normalized score based on the years of experience parsed from the resume versus the years of experience required by the Job Description.

## Setup & Installation

1. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Model Training

Before running the application, you must train the local models to generate the required model artifacts:

1. **Train the BiLSTM Embedding Model**:
   ```bash
   python train_embeddings.py
   ```
2. **Train the BiLSTM NER Model**:
   ```bash
   python train_ner.py
   ```
Both scripts will save the `.pth` files and vocabularies into the `models/` directory.

## Running the Application

This system consists of two parts: the FastAPI backend and the Streamlit frontend. You need to run both simultaneously.

1. **Start the API Backend**:
   In one terminal window, run:
   ```bash
   uvicorn api:app --reload --port 8001
   ```
   The API will run on `http://localhost:8001`.

2. **Start the Streamlit Frontend**:
   In a second terminal window, run:
   ```bash
   streamlit run app.py
   ```
   The UI will open in your browser, usually at `http://localhost:8501`.

## Usage

1. Paste a Job Description into the text area.
2. Upload one or more resumes (PDF or DOCX).
3. Click "Rank Candidates".
4. View the sorted results in the data table and bar chart.
5. Download the results as a CSV.
