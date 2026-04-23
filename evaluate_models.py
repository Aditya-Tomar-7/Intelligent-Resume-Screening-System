import torch
from train_ner import TRAIN_DATA, convert_offsets_to_bio, BiLSTM_NER, NERDataset, collate_fn
from torch.utils.data import DataLoader
import spacy
import json
import os

def evaluate_ner():
    nlp = spacy.blank("en")
    
    with open("models/ner_vocab.json", "r") as f:
        vocab = json.load(f)
        word2idx = vocab["word2idx"]
        tag2idx = vocab["tag2idx"]
        
    vocab_size = len(word2idx)
    num_tags = len(tag2idx)
    
    model = BiLSTM_NER(vocab_size, num_tags, embed_dim=100, hidden_dim=64)
    model.load_state_dict(torch.load("models/local_bilstm_ner.pth"))
    model.eval()
    
    sentences = []
    tags_list = []
    for text, annotations in TRAIN_DATA:
        tokens, labels = convert_offsets_to_bio(text, annotations, nlp)
        sentences.append(tokens)
        tags_list.append(labels)
        
    dataset = NERDataset(sentences, tags_list, word2idx, tag2idx)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    correct = 0
    total = 0
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    idx2tag = {i: t for t, i in tag2idx.items()}
    
    with torch.no_grad():
        for i, (x, y) in enumerate(dataloader):
            logits = model(x)
            preds = torch.argmax(logits, dim=-1).view(-1)
            y = y.view(-1)
            
            for p, t in zip(preds, y):
                if t.item() == 3: # PAD_TAG
                    continue
                total += 1
                if p.item() == t.item():
                    correct += 1
                    
                p_tag = idx2tag[p.item()]
                t_tag = idx2tag[t.item()]
                
                if t_tag != "O" and p_tag == t_tag:
                    true_positives += 1
                elif t_tag == "O" and p_tag != "O":
                    false_positives += 1
                elif t_tag != "O" and p_tag == "O":
                    false_negatives += 1
                    
    accuracy = correct / total
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print("NER Model Evaluation on Training Data:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

if __name__ == '__main__':
    evaluate_ner()
