from PIL import Image
from torchvision import transforms
import torch
from model import VimIndoBERTCaptioner
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import device

def generate_caption(image_path, model, tokenizer, device):
    model.eval() # Switch model to evaluation mode
    
    # 1. Same image transformations used in your dataset
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load and transform image, then add batch dimension: [1, 3, 224, 224]
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # 2. Extract visual features using Vision Mamba
        visual_features = model.encoder(image_tensor)
        
        # 3. Project to 768 dimensions for IndoBERT
        visual_features = model.bridge(visual_features)
        
        # 4. Generate text using HuggingFace's built-in generate method
        # IndoBERT uses [CLS] token as the start of sequence
        start_token_id = tokenizer.cls_token_id
        input_ids = torch.tensor([[start_token_id]]).to(device)
        
        generated_ids = model.decoder.generate(
            input_ids=input_ids,
            encoder_hidden_states=visual_features,
            max_length=50,
            num_beams=5,             # Uses beam search for better sentence structure
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.sep_token_id, # IndoBERT uses [SEP] as end token
            use_cache=False
        )
        
        # 5. Decode the token IDs back into Indonesian words
        caption = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        return caption

# --- HOW TO RUN THE TEST ---

# If running in a separate file, you must load the saved weights first:
model = VimIndoBERTCaptioner().to(device)
model.load_state_dict(torch.load("vim_indobert_captioner.pth"))

# Pick one image from your mscoco folder to test
tokenizer = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
if __name__ == "__main__":
  test_image_path = "mscoco/COCO_val2014_000000000257.jpg" 
  predicted_caption = generate_caption(test_image_path, model, tokenizer, device)

  print("\n=== TEST RESULT ===")
  print(f"Image: {test_image_path}")
  print(f"Generated Caption: {predicted_caption}")
