import torch
import torch.nn as nn
from typing import List, Dict
import nltk
from nltk.stem import WordNetLemmatizer
import os
import json
from collections import Counter

# Ensure dependencies are present
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/wordnet')
except LookupError:
    print("Downloading NLTK data...")
    nltk.download('punkt')
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('punkt_tab')

class AdvancedTokenizer:
    def __init__(self, vocab_size=5000):
        self.vocab_size = vocab_size
        self.lemmatizer = WordNetLemmatizer()
        self.word_to_id = {}
        self.id_to_word = {}
        # Special tokens
        self.unk_token = "<UNK>"
        self.pad_token = "<PAD>"
        self.sos_token = "<SOS>"
        self.eos_token = "<EOS>"
        
        # Initialize with specials
        self.specials = [self.pad_token, self.sos_token, self.eos_token, self.unk_token]
        for i, token in enumerate(self.specials):
            self.word_to_id[token] = i
            self.id_to_word[i] = token
            
        self.is_trained = False

    def train(self, text: str):
        """Builds vocabulary from text."""
        print("Training Tokenizer (Word-Level + Lemmatization)...")
        # 1. Tokenize
        tokens = nltk.word_tokenize(text.lower())
        
        # 2. Lemmatize
        lemmas = [self.lemmatizer.lemmatize(t) for t in tokens]
        
        # 3. Count frequencies
        counts = Counter(lemmas)
        
        # 4. Select top words
        # We reserve spots for specials
        num_specials = len(self.specials)
        most_common = counts.most_common(self.vocab_size - num_specials)
        
        for i, (word, _) in enumerate(most_common):
            idx = i + num_specials
            self.word_to_id[word] = idx
            self.id_to_word[idx] = word
            
        print(f"Tokenizer trained. Vocab size: {len(self.word_to_id)}")
        self.is_trained = True
        self.save("vocab.json")

    def encode(self, text: str) -> List[int]:
        if not self.is_trained:
            # Fallback or error? Let's error to be safe, or auto-train?
            # Ideally load first.
            if os.path.exists("vocab.json"):
                self.load("vocab.json")
            else:
                # Emergency basic training on this text just to work
                # print("Warning: Tokenizer not training. Training on input dynamically.")
                self.train(text)

        tokens = nltk.word_tokenize(text.lower())
        ids = []
        for t in tokens:
            lemma = self.lemmatizer.lemmatize(t)
            ids.append(self.word_to_id.get(lemma, self.word_to_id[self.unk_token]))
        return ids

    def decode(self, ids: List[int]) -> str:
        tokens = [self.id_to_word.get(i, self.unk_token) for i in ids]
        # Simple detokenization (join with spaces)
        # NLTK doesn't have a perfect detokenizer built-in, simple join is okay for now
        return " ".join(tokens).replace(" .", ".").replace(" ,", ",")

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.word_to_id, f)
            
    def load(self, path):
        if not os.path.exists(path):
            return
        with open(path, 'r') as f:
            self.word_to_id = json.load(f)
        self.id_to_word = {v: k for k, v in self.word_to_id.items()}
        self.is_trained = True
        # print(f"Tokenizer loaded. Vocab size: {len(self.word_to_id)}")

# Singleton for easy access if needed, though class is better
tokenizer = AdvancedTokenizer()
