import spacy
from typing import List, Dict, Tuple
import os

class GrammarChecker:
    """
    Advanced Grammar Checker using SpaCy for POS tagging and dependency parsing.
    Provides detailed grammar analysis without slowing down training.
    """
    
    def __init__(self):
        """Initialize SpaCy model for grammar analysis."""
        try:
            self.nlp = spacy.load("en_core_web_sm")
            print("SpaCy Grammar Checker: Loaded en_core_web_sm")
        except OSError:
            print("SpaCy model not found. Downloading en_core_web_sm...")
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
    
    def analyze(self, text: str) -> Dict:
        """
        Perform comprehensive grammar analysis on text.
        
        Returns:
            Dictionary containing:
            - pos_tags: Part-of-speech tags for each token
            - dependencies: Dependency parse tree
            - entities: Named entities
            - grammar_issues: Detected grammar problems
        """
        doc = self.nlp(text)
        
        # Extract POS tags
        pos_tags = [(token.text, token.pos_, token.tag_) for token in doc]
        
        # Extract dependencies
        dependencies = [
            {
                'text': token.text,
                'dep': token.dep_,
                'head': token.head.text,
                'children': [child.text for child in token.children]
            }
            for token in doc
        ]
        
        # Extract named entities
        entities = [
            {
                'text': ent.text,
                'label': ent.label_,
                'start': ent.start_char,
                'end': ent.end_char
            }
            for ent in doc.ents
        ]
        
        # Basic grammar issue detection
        grammar_issues = self._detect_issues(doc)
        
        return {
            'pos_tags': pos_tags,
            'dependencies': dependencies,
            'entities': entities,
            'grammar_issues': grammar_issues,
            'sentence_count': len(list(doc.sents)),
            'token_count': len(doc)
        }
    
    def _detect_issues(self, doc) -> List[Dict]:
        """Detect common grammar issues."""
        issues = []
        
        # Check for subject-verb agreement (basic)
        for sent in doc.sents:
            # Find subject and verb
            subject = None
            verb = None
            
            for token in sent:
                if token.dep_ == 'nsubj':
                    subject = token
                if token.pos_ == 'VERB' and token.dep_ == 'ROOT':
                    verb = token
            
            # Basic plural/singular check
            if subject and verb:
                if 'Plur' in subject.morph.get('Number') and 'Sing' in verb.morph.get('Number'):
                    issues.append({
                        'type': 'subject_verb_agreement',
                        'message': f"Possible agreement issue: '{subject.text}' (plural) with '{verb.text}' (singular)",
                        'position': subject.idx
                    })
        
        # Check for missing articles
        for token in doc:
            if token.pos_ == 'NOUN' and token.tag_ == 'NN':  # Singular noun
                # Check if preceded by determiner
                if token.i > 0:
                    prev_token = doc[token.i - 1]
                    if prev_token.pos_ not in ['DET', 'PRON', 'ADJ']:
                        issues.append({
                            'type': 'missing_article',
                            'message': f"Consider adding an article before '{token.text}'",
                            'position': token.idx,
                            'suggestion': f"a/an/the {token.text}"
                        })
        
        return issues
    
    def check_sentence(self, sentence: str) -> str:
        """
        Quick grammar check for a single sentence.
        Returns a formatted string with issues.
        """
        result = self.analyze(sentence)
        
        if not result['grammar_issues']:
            return "✓ No grammar issues detected."
        
        output = f"Found {len(result['grammar_issues'])} potential issue(s):\n"
        for i, issue in enumerate(result['grammar_issues'], 1):
            output += f"{i}. [{issue['type']}] {issue['message']}\n"
            if 'suggestion' in issue:
                output += f"   Suggestion: {issue['suggestion']}\n"
        
        return output
    
    def get_pos_summary(self, text: str) -> Dict[str, int]:
        """Get a summary count of parts of speech in the text."""
        doc = self.nlp(text)
        pos_counts = {}
        
        for token in doc:
            pos = token.pos_
            pos_counts[pos] = pos_counts.get(pos, 0) + 1
        
        return pos_counts

# Singleton instance
_grammar_checker = None

def get_grammar_checker():
    """Get or create the singleton GrammarChecker instance."""
    global _grammar_checker
    if _grammar_checker is None:
        _grammar_checker = GrammarChecker()
    return _grammar_checker
