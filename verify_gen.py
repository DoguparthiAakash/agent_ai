
import os
import torch
from train.wordnet_loader import WordNetLoader
from model.transformer import GPT
from model.config import ModelConfig

def test_wordnet():
    print("Testing WordNet Loader...")
    loader = WordNetLoader()
    data = loader.generate_instruction_dataset(num_samples=10)
    if len(data) > 0:
        print(f"Success: Generated {len(data)} WordNet samples.")
        print(f"Sample: {data[0]}")
    else:
        print("Error: No WordNet samples generated.")
        raise Exception("WordNet generation failed")

def test_generation():
    print("\nTesting GPT Generation Sampling...")
    config = ModelConfig()
    config.vocab_size = 100 # Tiny vocab for test
    config.block_size = 32
    config.n_embd = 32
    config.n_head = 4
    config.n_layer = 2
    
    model = GPT(config)
    model.eval()
    
    idx = torch.zeros((1, 5), dtype=torch.long)
    
    try:
        # Test with new params
        out = model.generate(idx, max_new_tokens=10, temperature=0.7, top_k=5, top_p=0.9)
        print(f"Success: Generation completed. Output shape: {out.shape}")
    except Exception as e:
        print(f"Error: Generation failed: {e}")
        raise e

if __name__ == "__main__":
    try:
        test_wordnet()
        test_generation()
        print("\nAll verifications passed!")
    except Exception as e:
        print(f"\nVerification FAILED: {e}")
        exit(1)
