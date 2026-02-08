import nltk
from nltk.corpus import wordnet as wn
import random
import json

class WordNetLoader:
    def __init__(self):
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            print("Downloading WordNet...")
            nltk.download('wordnet')
            nltk.download('omw-1.4')
            
    def generate_instruction_dataset(self, num_samples=1000):
        """
        Generates a dataset of grammar/vocabulary instructions using WordNet.
        """
        samples = []
        all_synsets = list(wn.all_synsets())
        
        print(f"Found {len(all_synsets)} synsets in WordNet.")
        
        # Shuffle to get random coverage
        random.shuffle(all_synsets)
        
        for syn in all_synsets[:num_samples]:
            word = syn.lemmas()[0].name().replace('_', ' ')
            definition = syn.definition()
            pos = syn.pos()
            
            # Map POS to full name
            pos_map = {'n': 'noun', 'v': 'verb', 'a': 'adjective', 'r': 'adverb', 's': 'adjective satellite'}
            pos_full = pos_map.get(pos, 'word')
            
            # 1. Definition Task
            samples.append({
                "instruction": f"Define the {pos_full} '{word}'.",
                "input": "",
                "output": f"The {pos_full} '{word}' means: {definition}"
            })
            
            # 2. Reverse Definition Task
            samples.append({
                "instruction": f"What word corresponds to this definition: {definition}?",
                "input": "",
                "output": f"The word is '{word}' ({pos_full})."
            })
            
            # 3. Synonyms
            synonyms = [l.name().replace('_', ' ') for l in syn.lemmas() if l.name() != word]
            if synonyms:
                samples.append({
                    "instruction": f"Give me a synonym for '{word}'.",
                    "input": "",
                    "output": f"A synonym for '{word}' is '{synonyms[0]}'."
                })
                
            # 4. Antonyms
            for lemma in syn.lemmas():
                if lemma.antonyms():
                    antonym = lemma.antonyms()[0].name().replace('_', ' ')
                    samples.append({
                        "instruction": f"What is the antonym of '{word}'?",
                        "input": "",
                        "output": f"The antonym of '{word}' is '{antonym}'."
                    })
                    break

        print(f"Generated {len(samples)} instruction pairs from WordNet.")
        return samples

if __name__ == "__main__":
    loader = WordNetLoader()
    data = loader.generate_instruction_dataset(100)
    print(json.dumps(data[:3], indent=2))
