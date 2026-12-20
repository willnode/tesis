import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm
from config import device

# 2. Load the model and tokenizer (Downloads once on first run, then runs 100% offline)
model_name = "Helsinki-NLP/opus-mt-en-id"
print("Loading local translation model...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

def batch_translate(texts, batch_size=64):
    """Translates a list of texts in batches to maximize speed."""
    translated_texts = []
    
    # Use tqdm to show a visual progress bar
    for i in tqdm(range(0, len(texts), batch_size), desc="Translating batches"):
        batch = texts[i : i + batch_size]
        
        # Clean inputs: replace NaNs or non-strings with empty strings
        batch = [str(text).strip() if pd.notna(text) else "" for text in batch]
        
        # Tokenize inputs
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        
        # Generate translation vectors
        with torch.no_grad():
            translated_tokens = model.generate(**inputs)
            
        # Decode back to clean text strings
        decoded_batch = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)
        translated_texts.extend(decoded_batch)
        
    return translated_texts

# 3. Load configuration and file
input_file = "input.csv"
output_file = "output_indonesian_local.csv"
target_column = "ColumnName"  # <-- Change this to your exact CSV column name

print(f"Reading {input_file}...")
df = pd.read_csv(input_file)

if target_column in df.columns:
    # Convert column to a list for batching
    raw_texts = df[target_column].tolist()
    
    # Adjust batch_size depending on your hardware: 
    # Use 32 or 64 for normal CPUs, 128+ if you have a strong GPU (NVIDIA CUDA)
    print(f"Starting translation of {len(raw_texts)} items...")
    translated_list = batch_translate(raw_texts, batch_size=64)
    
    # Save back to dataframe
    df[f"{target_column}_id"] = translated_list
    
    # Export to new CSV
    print(f"Saving results to {output_file}...")
    df.to_csv(output_file, index=False, encoding="utf-8")
    print("Done!")
else:
    print(f"Error: Column '{target_column}' not found in CSV headers.")
