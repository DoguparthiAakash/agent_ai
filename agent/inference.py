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
            raise FileNotFoundError(f"Model file {model_path} not found. Train first!")
            
        print(f"Loading model from {model_path}...")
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
            # Fallback for old format (if any legacy exists, though we are replacing it)
            # Assuming old format was just state_dict and used pickle for tokenizer
            print("Detected Legacy Checkpoint (v1).")
            import pickle
            with open('tokenizer.pkl', 'rb') as f:
                self.tokenizer = pickle.load(f)
            self.config = ModelConfig()
            self.config.vocab_size = self.tokenizer.vocab_size
            self.model = GPT(self.config).to(self.device)
            self.model.load_state_dict(checkpoint)

        self.model.eval()

    def generate(self, prompt, max_new_tokens=100, temperature=0.8):
        # Enhance prompt with basic formatting if needed
        # prompt = prompt.lower() # Tokenizer handles lowercase
        
        # Encode
        token_ids = self.tokenizer.encode(prompt)
        idx = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(self.device)
        
        # Generate
        # We can implement a better generate loop here with temp/top_k if the model class doesn't fully support it
        # But our GPT model.generate is simple. Let's stick to it or wrap it.
        # Ideally, we pass temperature to the model's generate or manual loop.
        # For now, relying on model's internal generate.
        
        out_idx = self.model.generate(idx, max_new_tokens)
        
        # Decode
        # Skip the prompt in the output? Usually users want to see continuation.
        # model.generate returns full sequence including prompt.
        result = out_idx[0].tolist()
        
        # If we want just the new part:
        # result = result[len(token_ids):]
        
        return self.tokenizer.decode(result)
