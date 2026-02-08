import torch
from model.config import ModelConfig
from model.transformer import GPT
from train.train import train

def test_training():
    print("Testing training loop...")
    try:
        # Create a dummy train call
        train(
            text_content="Hello world " * 100, 
            category="test", 
            continue_learning=False, 
            noise_level=0.1
        )
        print("Training loop test passed!")
    except Exception as e:
        print(f"Training loop failed: {e}")
        raise e

if __name__ == "__main__":
    test_training()
