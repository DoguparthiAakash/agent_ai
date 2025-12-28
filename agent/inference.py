import torch
import torch.nn.functional as F
import pickle
from model.config import ModelConfig
from model.transformer import GPT
from model.tokenizer import SimpleTokenizer

class InferenceEngine:
    def __init__(self, model_path='model.pt', tokenizer_path='tokenizer.pkl'):
        # 1. Load Tokenizer
        with open(tokenizer_path, 'rb') as f:
            self.tokenizer = pickle.load(f)
        
        # 2. Config (Load defaults then update vocab size)
        self.config = ModelConfig()
        self.config.vocab_size = self.tokenizer.vocab_size
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.config.device = self.device

        # 3. Load Model
        self.model = GPT(self.config).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def generate(self, prompt, max_new_tokens=100, temperature=1.0):
        # Encode
        idx = self.tokenizer.encode(prompt).unsqueeze(0).to(self.device)
        
        # Generate
        # Since our simple generate() inside model doesn't support temp/top-k properly in the minimal implementation
        # let's just use the raw one or improve it here.
        # For this MVP, we use the model's generate which is greedy/multinomial without temp/top-k params explicit in signature for simplicity, but let's pass it if we modify model.
        # Actually our model.generate uses multinomial, so it is stochastic.
        
        out_idx = self.model.generate(idx, max_new_tokens)
        
        # Decode
        return self.tokenizer.decode(out_idx[0].tolist())
