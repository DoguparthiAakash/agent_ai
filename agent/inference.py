import torch
import torch.nn.functional as F
import os
from model.config import ModelConfig
from model.transformer import GPT
from model.tokenizer import AdvancedTokenizer

class InferenceEngine:
    def __init__(self, model_path='sail.pt'):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        if not os.path.exists(model_path):
            # raise FileNotFoundError(f"Model file {model_path} not found. Train first!")
            print(f"Warning: {model_path} not found. Agent will be uninitialized.")
            self.model = None
            return
            
        print(f"Loading model from {model_path}...")
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Check if it's the new dictionary format
            if isinstance(checkpoint, dict) and 'config' in checkpoint:
                print("Detected Portable Checkpoint (v2).")
                self.config = checkpoint['config']
                self.config.device = self.device
                
                # Reconstruct Tokenizer
                self.tokenizer = AdvancedTokenizer(vocab_size=self.config.vocab_size)
                if 'vocab' in checkpoint:
                    self.tokenizer.word_to_id = checkpoint['vocab']
                    self.tokenizer.id_to_word = {v: k for k, v in self.tokenizer.word_to_id.items()}
                    self.tokenizer.is_trained = True
                    print(f"Tokenizer loaded with {len(self.tokenizer.word_to_id)} words.")
                
                # Load Weights
                self.model = GPT(self.config).to(self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                # Fallback for old format
                print("Detected Legacy Checkpoint (v1).")
                import pickle
                with open('tokenizer.pkl', 'rb') as f:
                    self.tokenizer = pickle.load(f)
                self.config = ModelConfig()
                self.config.vocab_size = self.tokenizer.vocab_size
                self.model = GPT(self.config).to(self.device)
                self.model.load_state_dict(checkpoint)

            self.model.eval()
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None

    def generate(self, prompt, max_new_tokens=200, temperature=0.8, top_k=40, top_p=0.9):
        if not self.model:
            return "Model not loaded."
            
        # Encode
        token_ids = self.tokenizer.encode(prompt)
        idx = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(self.device)
        
        # Generate
        with torch.no_grad():
            out_idx = self.model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p)
        
        # Decode
        result = out_idx[0].tolist()
        return self.tokenizer.decode(result)
