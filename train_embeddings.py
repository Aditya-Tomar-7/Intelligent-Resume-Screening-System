import torch
import torch.nn as nn
import torch.optim as optim
import os
import glob
import json
import sys
from collections import Counter
from torch.utils.data import Dataset, DataLoader

# Ensure utils can be imported if running directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.preprocessing import preprocess_text

class BiLSTMEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=64):
        super(BiLSTMEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # bidirectional=True, so hidden_dim=64 gives 128 dim output
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True)
        
    def forward(self, x):
        embedded = self.embedding(x)
        output, (hn, cn) = self.lstm(embedded)
        # hn is (num_layers * num_directions, batch, hidden_size)
        # We want the last layer's forward and backward hidden states
        # hn[-2,:,:] is forward, hn[-1,:,:] is backward
        h_forward = hn[-2, :, :]
        h_backward = hn[-1, :, :]
        # Concatenate to get 128-dim embedding
        encoded = torch.cat((h_forward, h_backward), dim=1)
        return encoded

class BiLSTMDecoder(nn.Module):
    def __init__(self, vocab_size, encoded_dim=128, hidden_dim=64):
        super(BiLSTMDecoder, self).__init__()
        self.lstm = nn.LSTM(encoded_dim, hidden_dim * 2, num_layers=2, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)
        
    def forward(self, x, seq_len):
        # x is (batch, encoded_dim)
        # Repeat it for seq_len times
        x = x.unsqueeze(1).repeat(1, seq_len, 1)
        output, _ = self.lstm(x)
        logits = self.fc(output)
        return logits

class Autoencoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=64):
        super(Autoencoder, self).__init__()
        self.encoder = BiLSTMEncoder(vocab_size, embed_dim, hidden_dim)
        self.decoder = BiLSTMDecoder(vocab_size, hidden_dim * 2, hidden_dim)
        
    def forward(self, x):
        seq_len = x.size(1)
        encoded = self.encoder(x)
        logits = self.decoder(encoded, seq_len)
        return logits

class TextDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences
        
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        return torch.tensor(self.sequences[idx], dtype=torch.long)

def collate_fn(batch):
    # Pad sequences
    max_len = max([len(seq) for seq in batch])
    padded = []
    for seq in batch:
        padded_seq = torch.cat([seq, torch.zeros(max_len - len(seq), dtype=torch.long)])
        padded.append(padded_seq)
    return torch.stack(padded)

def build_vocab(texts, min_freq=1):
    counter = Counter()
    for text in texts:
        counter.update(text.split())
    
    vocab = {"<PAD>": 0, "<UNK>": 1}
    idx = 2
    for word, count in counter.items():
        if count >= min_freq:
            vocab[word] = idx
            idx += 1
    return vocab

def train_autoencoder():
    print("Preparing local corpus from data/ folder...")
    texts = []
    
    data_files = glob.glob("data/*.txt")
    if not data_files:
        print("No data files found in data/. Will rely solely on synthetic data.")
        
    for file_path in data_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            clean_text = preprocess_text(f.read())
            texts.append(clean_text)
                
    synthetic_texts = [
        "Senior Machine Learning Engineer with 5 years experience in Python PyTorch",
        "Frontend Web Developer 3 years React Node.js HTML CSS",
        "Data Scientist NLP Computer Vision Deep Learning TensorFlow",
        "Cloud Engineer AWS GCP Docker Kubernetes Terraform",
        "Java Developer Spring Boot SQL microservices",
        "Data Analyst Excel SQL Tableau Pandas",
        "Experience building APIs with FastAPI and Flask",
        "Strong knowledge of PyTorch and TensorFlow"
    ]
    for text in synthetic_texts:
        texts.append(preprocess_text(text))

    vocab = build_vocab(texts)
    vocab_size = len(vocab)
    print(f"Vocabulary size: {vocab_size}")
    
    sequences = []
    for text in texts:
        seq = [vocab.get(word, vocab["<UNK>"]) for word in text.split()]
        if len(seq) > 0:
            sequences.append(seq)
            
    dataset = TextDataset(sequences)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    
    model = Autoencoder(vocab_size, embed_dim=100, hidden_dim=64)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    epochs = 40
    print(f"Training BiLSTM Autoencoder model on {len(sequences)} documents...")
    
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            optimizer.zero_grad()
            logits = model(batch) # shape: (batch_size, seq_len, vocab_size)
            
            # Reshape for loss calculation: (batch_size * seq_len, vocab_size) and (batch_size * seq_len)
            logits = logits.view(-1, vocab_size)
            targets = batch.view(-1)
            
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")
            
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    os.makedirs(output_dir, exist_ok=True)
    
    # Save vocab
    with open(os.path.join(output_dir, "vocab.json"), "w") as f:
        json.dump(vocab, f)
        
    # Save only the encoder state dict
    torch.save(model.encoder.state_dict(), os.path.join(output_dir, "local_bilstm_encoder.pth"))
    print("Saved vocabulary and BiLSTM Encoder model to models/")

if __name__ == "__main__":
    train_autoencoder()
