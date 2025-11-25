# src/preprocessor.py

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
import logging
from typing import List, Dict
from config.config import Config

logging.basicConfig(level=Config.LOG_LEVEL, format=Config.LOG_FORMAT)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except Exception as e:
    logger.warning(f"Error downloading NLTK data: {e}")


class TextPreprocessor:
    """Handles text cleaning and preprocessing for sentiment analysis"""
    
    def __init__(self):
        """Initialize preprocessor with required resources"""
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and digits (keep only letters and spaces)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def remove_stopwords(self, text: str) -> str:
        """Remove stopwords from text"""
        words = word_tokenize(text)
        filtered_words = [word for word in words if word not in self.stop_words]
        return ' '.join(filtered_words)
    
    def lemmatize_text(self, text: str) -> str:
        """Lemmatize words in text"""
        words = word_tokenize(text)
        lemmatized_words = [self.lemmatizer.lemmatize(word) for word in words]
        return ' '.join(lemmatized_words)
    
    def preprocess(self, text: str, remove_stopwords: bool = True, 
                   lemmatize: bool = True) -> str:
        """Complete preprocessing pipeline"""
        # Clean text
        text = self.clean_text(text)
        
        # Remove stopwords if requested
        if remove_stopwords:
            text = self.remove_stopwords(text)
        
        # Lemmatize if requested
        if lemmatize:
            text = self.lemmatize_text(text)
        
        return text
    
    def get_basic_statistics(self, text: str) -> Dict:
        """Extract basic text statistics"""
        words = word_tokenize(text)
        sentences = nltk.sent_tokenize(text)
        
        return {
            'word_count': len(words),
            'sentence_count': len(sentences),
            'avg_word_length': sum(len(word) for word in words) / len(words) if words else 0,
            'avg_sentence_length': len(words) / len(sentences) if sentences else 0
        }
    
    def extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """Extract most frequent keywords from text"""
        # Preprocess text
        processed_text = self.preprocess(text)
        words = word_tokenize(processed_text)
        
        # Count word frequencies
        word_freq = {}
        for word in words:
            if len(word) > 3:  # Only consider words longer than 3 characters
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Sort by frequency and return top N
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, freq in sorted_words[:top_n]]
    
    def correct_spelling(self, text: str) -> str:
        """Correct spelling mistakes using TextBlob"""
        try:
            blob = TextBlob(text)
            return str(blob.correct())
        except Exception as e:
            logger.warning(f"Error correcting spelling: {e}")
            return text
    
    def get_text_polarity(self, text: str) -> float:
        """Get basic polarity score using TextBlob"""
        try:
            blob = TextBlob(text)
            return blob.sentiment.polarity
        except Exception as e:
            logger.warning(f"Error calculating polarity: {e}")
            return 0.0
    
    def validate_article(self, article: Dict) -> bool:
        """Validate if article meets minimum requirements"""
        content = article.get('content', '')
        
        if not content:
            return False
        
        word_count = len(content.split())
        
        if word_count < Config.MIN_ARTICLE_LENGTH:
            logger.debug(f"Article too short: {word_count} words")
            return False
        
        if word_count > Config.MAX_ARTICLE_LENGTH:
            logger.debug(f"Article too long: {word_count} words")
            return False
        
        return True
    
    def preprocess_articles(self, articles: List[Dict]) -> List[Dict]:
        """Preprocess a list of articles"""
        processed_articles = []
        
        for article in articles:
            if not self.validate_article(article):
                continue
            
            # Preprocess content
            original_content = article.get('content', '')
            processed_content = self.preprocess(original_content)
            
            # Add preprocessed content to article
            article['processed_content'] = processed_content
            article['statistics'] = self.get_basic_statistics(original_content)
            article['keywords'] = self.extract_keywords(original_content)
            
            processed_articles.append(article)
        
        logger.info(f"Preprocessed {len(processed_articles)} articles")
        return processed_articles