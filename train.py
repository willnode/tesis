from torch.optim import AdamW
from tqdm import tqdm
import torch
from transformers import AutoTokenizer
from loader import MSCOCOIndonesianDataset, DataLoader
from model import VimIndoBERTCaptioner
from config import device


# 1. Initialization
tokenizer = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
dataset = MSCOCOIndonesianDataset("mscoco/metadata.csv", "mscoco", tokenizer, limit=5)
dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

model = VimIndoBERTCaptioner().to(device)
optimizer = AdamW(model.parameters(), lr=2e-5)

# 2. Training Epoch
epochs = 10
for epoch in range(epochs):
    model.train()
    total_loss = 0
    
    loop = tqdm(dataloader, leave=True)
    for images, input_ids, attention_mask in loop:
        images = images.to(device)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        
        # In causal language modeling, the labels are the same as the input_ids
        # HuggingFace handles shifting the tokens internally
        labels = input_ids.clone()
        # Ignore padding tokens in loss calculation
        labels[labels == tokenizer.pad_token_id] = -100 
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(
            images=images, 
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            labels=labels
        )
        
        loss = outputs.loss
        total_loss += loss.item()
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        loop.set_description(f"Epoch [{epoch+1}/{epochs}]")
        loop.set_postfix(loss=loss.item())

    print(f"Epoch {epoch+1} Average Loss: {total_loss / len(dataloader)}")

print("Saving model weights...")
torch.save(model.state_dict(), "vim_indobert_captioner.pth")
print("Model saved to vim_indobert_captioner.pth")
