import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class MSCOCOIndonesianDataset(Dataset):
    def __init__(self, csv_file, img_dir, tokenizer, max_length=50, limit=None):
        self.df = pd.read_csv(csv_file)
        if limit is not None:
            self.df = self.df.head(limit)
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Standard Vision Transformer/Mamba Image Normalization
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 1. Load Image
        img_name = self.df.iloc[idx]['file_name']
        img_path = f"{self.img_dir}/{img_name}"
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        
        # 2. Load and Tokenize Indonesian Caption
        caption = str(self.df.iloc[idx]['Indonesian'])
        encoded = self.tokenizer(
            caption, 
            padding="max_length", 
            truncation=True, 
            max_length=self.max_length, 
            return_tensors="pt"
        )
        
        input_ids = encoded['input_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)
        
        return image, input_ids, attention_mask
