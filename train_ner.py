import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import spacy
import os
import json
import random

TRAIN_DATA = [
    # ── Python ────────────────────────────────────────────────────────────────
    ("Experience with Python and Django.", {"entities": [(16, 22, "SKILL"), (27, 33, "SKILL")]}),
    ("Proficient in Python for data analysis and automation.", {"entities": [(14, 20, "SKILL")]}),
    ("Built REST APIs using Python and Flask.", {"entities": [(22, 28, "SKILL"), (33, 38, "SKILL")]}),
    ("Python developer with 4 years of backend experience.", {"entities": [(0, 6, "SKILL")]}),
    ("Wrote automation scripts in Python and Bash.", {"entities": [(27, 33, "SKILL"), (38, 42, "SKILL")]}),

    # ── Java ──────────────────────────────────────────────────────────────────
    ("Proficient in Java, Spring Boot, and SQL.", {"entities": [(14, 18, "SKILL"), (20, 31, "SKILL"), (37, 40, "SKILL")]}),
    ("Java developer experienced in Spring Boot microservices.", {"entities": [(0, 4, "SKILL"), (26, 37, "SKILL")]}),
    ("Built scalable applications using Java and Hibernate.", {"entities": [(30, 34, "SKILL"), (39, 48, "SKILL")]}),
    ("Backend development with Java, Maven, and JUnit.", {"entities": [(22, 26, "SKILL"), (28, 33, "SKILL"), (39, 44, "SKILL")]}),

    # ── JavaScript / TypeScript / Frontend ───────────────────────────────────
    ("Skilled in React, Node.js, and TypeScript.", {"entities": [(11, 16, "SKILL"), (18, 25, "SKILL"), (31, 41, "SKILL")]}),
    ("Frontend developer with expertise in React and Angular.", {"entities": [(37, 42, "SKILL"), (47, 54, "SKILL")]}),
    ("Strong JavaScript and TypeScript skills with Vue.js.", {"entities": [(7, 17, "SKILL"), (22, 32, "SKILL"), (44, 50, "SKILL")]}),
    ("Built SPAs using React and integrated with Node.js backend.", {"entities": [(16, 21, "SKILL"), (43, 50, "SKILL")]}),
    ("Experience in HTML, CSS, and JavaScript development.", {"entities": [(14, 18, "SKILL"), (20, 23, "SKILL"), (29, 39, "SKILL")]}),
    ("Developed web apps with Vue.js and Nuxt.", {"entities": [(24, 29, "SKILL"), (34, 38, "SKILL")]}),
    ("Full-stack developer using Next.js and Express.", {"entities": [(22, 29, "SKILL"), (34, 41, "SKILL")]}),

    # ── ML / AI / Data Science ────────────────────────────────────────────────
    ("Familiar with Machine Learning and Deep Learning.", {"entities": [(14, 30, "SKILL"), (35, 48, "SKILL")]}),
    ("Strong knowledge of PyTorch and TensorFlow.", {"entities": [(20, 27, "SKILL"), (32, 42, "SKILL")]}),
    ("Worked on computer vision and NLP projects.", {"entities": [(10, 25, "SKILL"), (30, 33, "SKILL")]}),
    ("Built NLP pipelines using spaCy and NLTK.", {"entities": [(6, 9, "SKILL"), (26, 31, "SKILL"), (36, 40, "SKILL")]}),
    ("Trained deep learning models with Keras and PyTorch.", {"entities": [(34, 39, "SKILL"), (44, 51, "SKILL")]}),
    ("Data Scientist specializing in NLP and computer vision.", {"entities": [(0, 14, "SKILL"), (31, 34, "SKILL"), (39, 54, "SKILL")]}),
    ("Experience with scikit-learn for classification tasks.", {"entities": [(16, 28, "SKILL")]}),
    ("Applied reinforcement learning and generative AI models.", {"entities": [(8, 30, "SKILL"), (35, 49, "SKILL")]}),
    ("Used Pandas, NumPy, and Matplotlib for data analysis.", {"entities": [(5, 11, "SKILL"), (13, 18, "SKILL"), (24, 34, "SKILL")]}),
    ("Worked with Hugging Face Transformers for text classification.", {"entities": [(12, 35, "SKILL")]}),

    # ── Databases ─────────────────────────────────────────────────────────────
    ("Can write complex SQL queries for PostgreSQL.", {"entities": [(18, 21, "SKILL"), (34, 44, "SKILL")]}),
    ("Experience with MongoDB and Redis for caching.", {"entities": [(16, 23, "SKILL"), (28, 33, "SKILL")]}),
    ("Designed schemas for MySQL and PostgreSQL databases.", {"entities": [(22, 27, "SKILL"), (32, 42, "SKILL")]}),
    ("Used Cassandra and Elasticsearch for large-scale data.", {"entities": [(5, 14, "SKILL"), (19, 32, "SKILL")]}),
    ("Strong skills in SQL, NoSQL, and Oracle databases.", {"entities": [(17, 20, "SKILL"), (22, 27, "SKILL"), (33, 39, "SKILL")]}),
    ("Implemented data pipelines using Apache Spark and Hive.", {"entities": [(35, 47, "SKILL"), (52, 56, "SKILL")]}),

    # ── Cloud ─────────────────────────────────────────────────────────────────
    ("I have 5 years of experience in AWS and GCP.", {"entities": [(32, 35, "SKILL"), (40, 43, "SKILL")]}),
    ("Deployed microservices on AWS using ECS and Lambda.", {"entities": [(27, 30, "SKILL"), (37, 40, "SKILL"), (45, 51, "SKILL")]}),
    ("Certified Azure developer with hands-on cloud experience.", {"entities": [(10, 15, "SKILL")]}),
    ("Migrated on-premise infrastructure to GCP and AWS.", {"entities": [(39, 42, "SKILL"), (47, 50, "SKILL")]}),
    ("Experience with AWS S3, EC2, and CloudFormation.", {"entities": [(16, 22, "SKILL"), (24, 27, "SKILL"), (33, 47, "SKILL")]}),

    # ── DevOps / Infrastructure ───────────────────────────────────────────────
    ("Used Docker and Kubernetes for deployment.", {"entities": [(5, 11, "SKILL"), (16, 26, "SKILL")]}),
    ("Set up CI/CD pipelines using Jenkins and GitLab CI.", {"entities": [(28, 35, "SKILL"), (40, 49, "SKILL")]}),
    ("Infrastructure as code using Terraform and Ansible.", {"entities": [(29, 38, "SKILL"), (43, 50, "SKILL")]}),
    ("Managed Kubernetes clusters on AWS EKS.", {"entities": [(8, 18, "SKILL"), (30, 33, "SKILL")]}),
    ("Built Docker images and published to container registries.", {"entities": [(6, 12, "SKILL")]}),
    ("Experience with Prometheus and Grafana for monitoring.", {"entities": [(16, 26, "SKILL"), (31, 38, "SKILL")]}),
    ("Used Nginx and Apache for load balancing.", {"entities": [(5, 10, "SKILL"), (15, 21, "SKILL")]}),

    # ── FastAPI / Flask / Django / APIs ───────────────────────────────────────
    ("Experience building APIs with FastAPI and Flask.", {"entities": [(30, 37, "SKILL"), (42, 47, "SKILL")]}),
    ("Developed RESTful APIs using Django REST Framework.", {"entities": [(23, 29, "SKILL"), (30, 44, "SKILL")]}),
    ("Backend APIs built with FastAPI and SQLAlchemy.", {"entities": [(22, 29, "SKILL"), (34, 45, "SKILL")]}),
    ("Experience with GraphQL and REST API design.", {"entities": [(16, 23, "SKILL"), (28, 36, "SKILL")]}),

    # ── Version Control / Agile ───────────────────────────────────────────────
    ("Familiar with Git, GitHub, and Bitbucket for version control.", {"entities": [(14, 17, "SKILL"), (19, 25, "SKILL"), (31, 40, "SKILL")]}),
    ("Worked in Agile and Scrum teams using Jira.", {"entities": [(10, 15, "SKILL"), (20, 25, "SKILL"), (38, 42, "SKILL")]}),
    ("Experience with Kanban boards and sprint planning.", {"entities": [(16, 22, "SKILL")]}),
    ("Used Confluence for documentation and Jira for tracking.", {"entities": [(5, 15, "SKILL"), (39, 43, "SKILL")]}),

    # ── Systems / OS ──────────────────────────────────────────────────────────
    ("Proficient in Linux, Unix, and shell scripting.", {"entities": [(14, 19, "SKILL"), (21, 25, "SKILL"), (31, 45, "SKILL")]}),
    ("Wrote automation scripts using Bash and PowerShell.", {"entities": [(31, 35, "SKILL"), (40, 50, "SKILL")]}),
    ("Strong understanding of Linux internals and networking.", {"entities": [(24, 29, "SKILL")]}),

    # ── C / C++ / Go / Rust ───────────────────────────────────────────────────
    ("Systems programmer with C++ and Rust experience.", {"entities": [(24, 27, "SKILL"), (32, 36, "SKILL")]}),
    ("Developed low-latency systems in Go and C.", {"entities": [(32, 34, "SKILL"), (39, 40, "SKILL")]}),
    ("Embedded C developer with RTOS experience.", {"entities": [(9, 10, "SKILL")]}),
    ("Familiar with Golang and concurrency patterns.", {"entities": [(14, 20, "SKILL")]}),

    # ── Mobile / Other ────────────────────────────────────────────────────────
    ("Android developer using Kotlin and Java.", {"entities": [(18, 24, "SKILL"), (29, 33, "SKILL")]}),
    ("iOS development with Swift and Objective-C.", {"entities": [(22, 27, "SKILL"), (32, 43, "SKILL")]}),
    ("Cross-platform mobile development using Flutter and Dart.", {"entities": [(39, 46, "SKILL"), (51, 55, "SKILL")]}),

    # ── Soft Skills ───────────────────────────────────────────────────────────
    ("Excellent communication and leadership skills.", {"entities": [(10, 23, "SKILL"), (28, 38, "SKILL")]}),
    ("Strong problem solving and teamwork abilities.", {"entities": [(7, 21, "SKILL"), (26, 34, "SKILL")]}),
    ("Good at time management and project coordination.", {"entities": [(8, 23, "SKILL")]}),
    ("Effective communicator with strong analytical thinking.", {"entities": [(22, 35, "SKILL"), (42, 60, "SKILL")]}),

    # ── Mixed / Real Resume Style ─────────────────────────────────────────────
    ("Developed microservices with Spring Boot, Docker, and Kubernetes.", {"entities": [(25, 36, "SKILL"), (38, 44, "SKILL"), (50, 60, "SKILL")]}),
    ("Full-stack engineer: React frontend, Python backend, PostgreSQL.", {"entities": [(18, 23, "SKILL"), (33, 39, "SKILL"), (49, 59, "SKILL")]}),
    ("Data engineer using Apache Spark, Airflow, and BigQuery.", {"entities": [(19, 31, "SKILL"), (33, 40, "SKILL"), (46, 54, "SKILL")]}),
    ("Machine Learning engineer with TensorFlow, Keras, and scikit-learn.", {"entities": [(0, 16, "SKILL"), (31, 41, "SKILL"), (43, 48, "SKILL"), (54, 66, "SKILL")]}),
    ("Cloud-native developer skilled in AWS, Terraform, and Docker.", {"entities": [(35, 38, "SKILL"), (40, 49, "SKILL"), (55, 61, "SKILL")]}),
    ("Senior DevOps engineer proficient in Jenkins, Ansible, and Kubernetes.", {"entities": [(37, 44, "SKILL"), (46, 53, "SKILL"), (59, 69, "SKILL")]}),
    ("Backend engineer with Node.js, Express, MongoDB, and Redis.", {"entities": [(19, 26, "SKILL"), (28, 35, "SKILL"), (37, 44, "SKILL"), (50, 55, "SKILL")]}),
    ("NLP researcher using BERT, GPT, and Hugging Face Transformers.", {"entities": [(0, 3, "SKILL"), (21, 25, "SKILL"), (27, 30, "SKILL"), (36, 59, "SKILL")]}),
    ("Android developer with Kotlin, Jetpack Compose, and Firebase.", {"entities": [(18, 24, "SKILL"), (26, 42, "SKILL"), (48, 56, "SKILL")]}),
    ("Experienced in React Native for cross-platform mobile apps.", {"entities": [(14, 26, "SKILL")]}),
    ("Database administrator managing Oracle, MySQL, and Redis.", {"entities": [(33, 39, "SKILL"), (41, 46, "SKILL"), (52, 57, "SKILL")]}),
    ("Implemented ETL pipelines using Python, Airflow, and BigQuery.", {"entities": [(31, 37, "SKILL"), (39, 46, "SKILL"), (52, 60, "SKILL")]}),
]

class BiLSTM_NER(nn.Module):
    def __init__(self, vocab_size, num_tags, embed_dim=100, hidden_dim=64):
        super(BiLSTM_NER, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_tags)
        
    def forward(self, x):
        embedded = self.embedding(x)
        output, _ = self.lstm(embedded)
        logits = self.fc(output)
        return logits

def convert_offsets_to_bio(text, annotations, nlp):
    doc = nlp(text)
    labels = ["O"] * len(doc)
    
    for start, end, label in annotations.get("entities", []):
        span = doc.char_span(start, end, alignment_mode="contract")
        if span is not None:
            for i, token in enumerate(span):
                if i == 0:
                    labels[token.i] = f"B-{label}"
                else:
                    labels[token.i] = f"I-{label}"
    
    tokens = [token.text for token in doc]
    return tokens, labels

class NERDataset(Dataset):
    def __init__(self, sentences, tags_list, word2idx, tag2idx):
        self.sentences = sentences
        self.tags_list = tags_list
        self.word2idx = word2idx
        self.tag2idx = tag2idx
        
    def __len__(self):
        return len(self.sentences)
        
    def __getitem__(self, idx):
        words = self.sentences[idx]
        tags = self.tags_list[idx]
        
        x = [self.word2idx.get(w, self.word2idx["<UNK>"]) for w in words]
        y = [self.tag2idx[t] for t in tags]
        
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

def collate_fn(batch):
    xs, ys = zip(*batch)
    max_len = max([len(x) for x in xs])
    
    x_padded = []
    y_padded = []
    for x, y in zip(xs, ys):
        x_padded.append(torch.cat([x, torch.zeros(max_len - len(x), dtype=torch.long)]))
        # pad tags with index 3 (<PAD_TAG>)
        y_padded.append(torch.cat([y, torch.ones(max_len - len(y), dtype=torch.long) * 3]))
        
    return torch.stack(x_padded), torch.stack(y_padded)

def train_ner():
    nlp = spacy.blank("en")
    print(f"Processing {len(TRAIN_DATA)} examples for PyTorch NER...")
    
    sentences = []
    tags_list = []
    
    for text, annotations in TRAIN_DATA:
        tokens, labels = convert_offsets_to_bio(text, annotations, nlp)
        sentences.append(tokens)
        tags_list.append(labels)
        
    # Build vocabs
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for seq in sentences:
        for word in seq:
            if word not in word2idx:
                word2idx[word] = len(word2idx)
                
    tag2idx = {"O": 0, "B-SKILL": 1, "I-SKILL": 2, "<PAD_TAG>": 3}
    
    dataset = NERDataset(sentences, tags_list, word2idx, tag2idx)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    
    vocab_size = len(word2idx)
    num_tags = len(tag2idx)
    
    model = BiLSTM_NER(vocab_size, num_tags, embed_dim=100, hidden_dim=64)
    criterion = nn.CrossEntropyLoss(ignore_index=3)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    epochs = 60
    for epoch in range(epochs):
        total_loss = 0
        for x, y in dataloader:
            optimizer.zero_grad()
            logits = model(x)
            
            logits = logits.view(-1, num_tags)
            y = y.view(-1)
            
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")
            
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, "ner_vocab.json"), "w") as f:
        json.dump({"word2idx": word2idx, "tag2idx": tag2idx}, f)
        
    torch.save(model.state_dict(), os.path.join(output_dir, "local_bilstm_ner.pth"))
    print("✅ PyTorch NER model saved to models/")

if __name__ == "__main__":
    train_ner()
