import torch
from test import model, device, tokenizer, generate_caption
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider

from loader import MSCOCOIndonesianDataset, DataLoader

def evaluate_model_metrics(dataset, model, tokenizer, device, num_images=5):
    print(f"Generating predictions for {num_images} images...")
    
    gts = {}  # Ground Truths (References)
    res = {}  # Results (Predictions)
    
    # Ensure model is in evaluation mode
    model.eval()
    
    for i in range(num_images):
        # 1. Get raw image and true caption directly from dataset DataFrame
        img_name = dataset.df.iloc[i]['file_name']
        img_path = f"{dataset.img_dir}/{img_name}"
        true_caption = str(dataset.df.iloc[i]['Indonesian'])
        
        # 2. Generate Prediction using your previous function
        # (Assuming generate_caption is defined as in the previous step)
        predicted_caption = generate_caption(img_path, model, tokenizer, device)
        
        # 3. Format dictionaries exactly how pycocoevalcap expects them
        # Both gts and res require lists of dictionaries for each image ID
        image_id = str(i)
        gts[image_id] = [true_caption]      # Must be a list of strings
        res[image_id] = [predicted_caption] # Must be a list of strings
        
        print(f"[{i+1}/{num_images}] True: {true_caption}")
        print(f"[{i+1}/{num_images}] Pred: {predicted_caption}\n")

    print("Calculating Metrics...")
    
    # 4. Initialize Scorers
    scorers = [
        (Bleu(4), ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]),
        #(Meteor(), "METEOR"),
        (Rouge(), "ROUGE-L"),
        (Cider(), "CIDEr")
    ]
    
    # 5. Compute Scores
    final_scores = {}
    for scorer, method in scorers:
        score, scores = scorer.compute_score(gts, res)
        if isinstance(method, list):
            for sc, m in zip(score, method):
                final_scores[m] = sc
        else:
            final_scores[method] = score
            
    # 6. Display Results for your Thesis Table
    print("\n" + "="*30)
    print("FINAL EVALUATION SCORES")
    print("="*30)
    for metric, value in final_scores.items():
        # Multiply by 100 to format exactly like international papers (e.g., 38.4 instead of 0.384)
        print(f"{metric}: {value * 100:.2f}")

# --- Run the Evaluation ---
dataset = MSCOCOIndonesianDataset("mscoco/metadata.csv", "mscoco", tokenizer, limit=5)
evaluate_model_metrics(dataset, model, tokenizer, device, num_images=5)