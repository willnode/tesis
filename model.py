import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from vision_mamba.model import Vim

class VimIndoBERTCaptioner(nn.Module):
    def __init__(self, vim_dim=256, bert_dim=768, vocab_size=50000):
        super().__init__()
        
    # 1. The Vision Encoder (Mamba)
        self.encoder = Vim(
            dim=vim_dim, 
            dt_rank=32, 
            dim_inner=vim_dim, 
            d_state=vim_dim,
            num_classes=0, 
            image_size=224, 
            patch_size=16, 
            channels=3, 
            dropout=0.1, 
            depth=12
        )
        
        # 2. The Projection Bridge (Crucial for dimension matching)
        # Vim outputs 256d, but IndoBERT needs 768d
        self.bridge = nn.Linear(vim_dim, bert_dim)
        
        # 3. The Text Decoder (IndoBERT configured for text generation)
        self.decoder = AutoModelForCausalLM.from_pretrained(
            "indobenchmark/indobert-base-p1",
            is_decoder=True,             # Forces BERT to act as a decoder
            add_cross_attention=True     # Turns on the Cross-Attention layer
        )

    def forward(self, images, input_ids, attention_mask, labels=None):
        # 1. Extract visual features
        # Assuming Vim modified to return sequence: (batch_size, num_patches, vim_dim)
        # If your Vim library only returns the pooled vector, you must modify its 
        # internal forward pass to return the full token sequence before pooling.
        visual_features = self.encoder(images) 
        
        # 2. Project dimensions: (batch, patches, 256) -> (batch, patches, 768)
        visual_features = self.bridge(visual_features)
        
        # 3. Generate text using IndoBERT
        outputs = self.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=visual_features, # Cross-attention target
            labels=labels # If labels are provided, HF automatically calculates Cross-Entropy Loss
        )
        
        return outputs
