import spacy
import nltk
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List, Optional
import re

class NLPProcessor:
    """
    Natural Language Processing pipeline for chatbot
    Handles intent classification, entity extraction, and sentiment analysis
    """
    
    def __init__(self):
        # Load spaCy model
        self.nlp = spacy.load("en_core_web_sm")
        
        # Load sentiment analysis model
        self.sentiment_analyzer = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )
        
        # Load intent classification model
        self.intent_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.intent_model = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-uncased",
            num_labels=20  # Number of intent classes
        )
        
        # Intent labels
        self.intent_labels = [
            "greeting", "goodbye", "thanks", "help", "complaint",
            "question", "booking", "cancellation", "information",
            "feedback", "payment", "account", "technical_support",
            "product_inquiry", "order_status", "return", "shipping",
            "pricing", "availability", "other"
        ]
        
    def process(self, text: str, language: str = "en") -> Dict:
        """
        Process text through complete NLP pipeline
        """
        # Clean text
        cleaned_text = self._clean_text(text)
        
        # Extract entities
        entities = self._extract_entities(cleaned_text)
        
        # Classify intent
        intent, confidence = self._classify_intent(cleaned_text)
        
        # Analyze sentiment
        sentiment = self._analyze_sentiment(cleaned_text)
        
        # Extract keywords
        keywords = self._extract_keywords(cleaned_text)
        
        return {
            "original_text": text,
            "cleaned_text": cleaned_text,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "sentiment": sentiment,
            "keywords": keywords,
            "language": language
        }
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        
        return text
    
    def _extract_entities(self, text: str) -> List[Dict]:
        """
        Extract named entities from text
        """
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            })
        
        return entities
    
    def _classify_intent(self, text: str) -> tuple:
        """
        Classify user intent
        """
        # Tokenize input
        inputs = self.intent_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )
        
        # Get predictions
        outputs = self.intent_model(**inputs)
        predictions = outputs.logits.softmax(dim=-1)
        
        # Get top prediction
        confidence, predicted_class = predictions.max(dim=-1)
        intent = self.intent_labels[predicted_class.item()]
        
        return intent, confidence.item()
    
    def _analyze_sentiment(self, text: str) -> Dict:
        """
        Analyze sentiment of text
        """
        result = self.sentiment_analyzer(text)[0]
        
        return {
            "label": result['label'].lower(),
            "score": result['score']
        }
    
    def _extract_keywords(self, text: str) -> List[str]:
        """
        Extract important keywords from text
        """
        doc = self.nlp(text)
        
        # Extract nouns and proper nouns
        keywords = [
            token.text.lower()
            for token in doc
            if token.pos_ in ['NOUN', 'PROPN'] and not token.is_stop
        ]
        
        return list(set(keywords))
    
    def get_language(self, text: str) -> str:
        """
        Detect language of text
        """
        # Simple language detection (can be enhanced with langdetect library)
        doc = self.nlp(text)
        return doc.lang_
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words
        """
        doc = self.nlp(text)
        return [token.text for token in doc]
    
    def lemmatize(self, text: str) -> List[str]:
        """
        Lemmatize text
        """
        doc = self.nlp(text)
        return [token.lemma_ for token in doc]
    
    def get_pos_tags(self, text: str) -> List[tuple]:
        """
        Get part-of-speech tags
        """
        doc = self.nlp(text)
        return [(token.text, token.pos_) for token in doc]