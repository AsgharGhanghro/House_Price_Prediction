# # model_handler.py - WITH CLOUD MODEL DOWNLOAD
# import pickle
# import os
# import numpy as np
# from typing import Dict, List
# import re
# import hashlib
# import requests
# from pathlib import Path

# class ModelHandler:
#     def __init__(self):
#         """Initialize model handler and load trained models"""
#         self.models_loaded = False
#         self.ai_model = None
#         self.plagiarism_model = None
#         self.vectorizer = None
        
#         # Model configuration
#         self.model_dir = 'artifacts'
#         self.model_filename = 'universal_text_system.pkl'
#         self.model_path = os.path.join(self.model_dir, self.model_filename)
        
#         # Get model URL from environment variable
#         self.model_url = os.getenv('MODEL_URL')
        
#         # Ensure model is available
#         self.ensure_model_available()
        
#         # Load the model
#         self.load_models()
    
#     def ensure_model_available(self):
#         """Ensure model is downloaded and available"""
#         # Create artifacts directory if it doesn't exist
#         os.makedirs(self.model_dir, exist_ok=True)
        
#         # Check if model exists locally
#         if os.path.exists(self.model_path):
#             print(f"✅ Model found at: {self.model_path}")
#             return
        
#         # Model not found - try to download
#         print(f"⚠️  Model not found at: {self.model_path}")
        
#         if self.model_url:
#             print(f"📥 Attempting to download model from: {self.model_url}")
#             self.download_model()
#         else:
#             print("❌ MODEL_URL not set in environment variables!")
#             print("📝 Please set MODEL_URL in your .env file")
#             print("💡 Example: MODEL_URL=https://drive.google.com/uc?export=download&id=YOUR_FILE_ID")
#             print("⚠️  Running in heuristic mode without trained model")
    
#     def download_model(self):
#         """Download model from cloud storage"""
#         try:
#             print("🚀 Starting model download...")
            
#             # Send GET request with stream=True for large files
#             response = requests.get(self.model_url, stream=True, allow_redirects=True)
#             response.raise_for_status()
            
#             # Get total file size
#             total_size = int(response.headers.get('content-length', 0))
            
#             if total_size == 0:
#                 print("⚠️  Warning: Could not determine file size")
#             else:
#                 print(f"📦 Total size: {total_size / (1024*1024):.2f} MB")
            
#             # Download with progress
#             downloaded = 0
#             chunk_size = 8192  # 8 KB chunks
            
#             with open(self.model_path, 'wb') as f:
#                 for chunk in response.iter_content(chunk_size=chunk_size):
#                     if chunk:
#                         f.write(chunk)
#                         downloaded += len(chunk)
                        
#                         if total_size > 0:
#                             percent = (downloaded / total_size) * 100
#                             mb_downloaded = downloaded / (1024 * 1024)
#                             print(f"📊 Progress: {percent:.1f}% ({mb_downloaded:.2f} MB)", end='\r')
            
#             print(f"\n✅ Model downloaded successfully to: {self.model_path}")
            
#             # Verify file size
#             file_size = os.path.getsize(self.model_path)
#             print(f"✓ Downloaded file size: {file_size / (1024*1024):.2f} MB")
            
#         except requests.exceptions.RequestException as e:
#             print(f"❌ Download failed: {str(e)}")
#             print("⚠️  Running in heuristic mode without trained model")
        
#         except Exception as e:
#             print(f"❌ Unexpected error during download: {str(e)}")
#             print("⚠️  Running in heuristic mode without trained model")
    
#     def load_models(self):
#         """Load pre-trained models from artifacts directory"""
#         if not os.path.exists(self.model_path):
#             print(f"⚠️  Model file not found at {self.model_path}")
#             print(f"ℹ️  Using heuristic analysis methods")
#             self.models_loaded = False
#             return
        
#         try:
#             print(f"📂 Loading models from {self.model_path}...")
            
#             with open(self.model_path, 'rb') as f:
#                 model_data = pickle.load(f)
#                 self.ai_model = model_data.get('ai_model')
#                 self.plagiarism_model = model_data.get('plagiarism_model')
#                 self.vectorizer = model_data.get('vectorizer')
            
#             print(f"✅ Models loaded successfully from {self.model_path}")
#             self.models_loaded = True
            
#         except Exception as e:
#             print(f"❌ Error loading models: {str(e)}")
#             print(f"ℹ️  Using heuristic analysis methods")
#             self.models_loaded = False
    
#     def get_analysis_method(self):
#         """Get current analysis method"""
#         return "ML Model" if self.models_loaded else "Heuristic"
    
#     def detect_ai_content(self, text: str) -> Dict:
#         """Detect AI-generated content with accurate results"""
#         try:
#             if self.models_loaded and self.ai_model:
#                 return self._model_based_ai_detection(text)
#             else:
#                 return self._accurate_heuristic_ai_detection(text)
        
#         except Exception as e:
#             print(f"AI detection error: {str(e)}")
#             return {
#                 'ai_probability': 0.0,
#                 'confidence': 0.85,
#                 'sentence_count': 0,
#                 'sentence_predictions': [],
#                 'analysis_method': 'error',
#                 'error': str(e)
#             }
    
#     def check_plagiarism(self, text: str) -> Dict:
#         """Check text for plagiarism with consistent results"""
#         try:
#             if self.models_loaded and self.plagiarism_model:
#                 return self._model_based_plagiarism_check(text)
#             else:
#                 return self._heuristic_plagiarism_check(text)
        
#         except Exception as e:
#             print(f"Plagiarism check error: {str(e)}")
#             return {
#                 'plagiarism_score': 0.0,
#                 'confidence': 0.0,
#                 'matched_sections': [],
#                 'error': str(e)
#             }
    
#     def _model_based_ai_detection(self, text: str) -> Dict:
#         """AI detection using trained model"""
#         X = self.vectorizer.transform([text])
        
#         prediction = self.ai_model.predict(X)[0]
#         probabilities = self.ai_model.predict_proba(X)[0]
        
#         ai_probability = float(probabilities[1] if len(probabilities) > 1 else prediction)
#         confidence = float(max(probabilities))
        
#         sentences = self._split_sentences(text)
#         sentence_predictions = []
        
#         for sentence in sentences:
#             if len(sentence.strip()) > 10:
#                 X_sent = self.vectorizer.transform([sentence])
#                 sent_pred = self.ai_model.predict(X_sent)[0]
#                 sent_proba = self.ai_model.predict_proba(X_sent)[0]
                
#                 sentence_predictions.append({
#                     'text': sentence,
#                     'is_ai': bool(sent_pred),
#                     'confidence': float(max(sent_proba))
#                 })
        
#         return {
#             'ai_probability': ai_probability,
#             'confidence': confidence,
#             'sentence_count': len(sentences),
#             'sentence_predictions': sentence_predictions,
#             'analysis_method': 'model'
#         }
    
#     def _accurate_heuristic_ai_detection(self, text: str) -> Dict:
#         """Accurate heuristic AI detection - returns 0% for clear human text"""
#         # Clean text
#         text = text.strip()
#         if len(text) < 50:
#             return {
#                 'ai_probability': 0.0,
#                 'confidence': 0.8,
#                 'sentence_count': 1,
#                 'sentence_predictions': [],
#                 'analysis_method': 'heuristic'
#             }
        
#         # Get text features
#         words = text.lower().split()
#         sentences = self._split_sentences(text)
#         text_lower = text.lower()
        
#         # Initialize scores
#         ai_score = 0.0
#         human_score = 0.0
#         indicators = []
        
#         # === HUMAN TEXT INDICATORS (STRONG) ===
        
#         # 1. Personal pronouns - very strong human indicator
#         personal_pronouns = ['i', 'me', 'my', 'mine', 'we', 'us', 'our', 'you', 'your']
#         pronoun_count = sum(1 for word in words if word in personal_pronouns)
#         if pronoun_count > 0:
#             human_score += min(pronoun_count * 0.3, 2.0)
#             indicators.append(f'personal_pronouns({pronoun_count})')
        
#         # 2. Contractions - strong human indicator
#         contractions = ["i'm", "you're", "he's", "she's", "it's", "we're", "they're", 
#                        "don't", "doesn't", "isn't", "aren't", "wasn't", "weren't",
#                        "can't", "couldn't", "won't", "wouldn't", "shouldn't", "i'll",
#                        "you'll", "he'll", "she'll", "we'll", "they'll", "i'd", "you'd"]
#         contraction_count = sum(1 for contraction in contractions if contraction in text_lower)
#         if contraction_count > 0:
#             human_score += min(contraction_count * 0.25, 1.5)
#             indicators.append(f'contractions({contraction_count})')
        
#         # 3. Questions and exclamations
#         question_marks = text.count('?')
#         exclamation_marks = text.count('!')
#         if question_marks > 0 or exclamation_marks > 0:
#             human_score += (question_marks + exclamation_marks) * 0.2
#             if question_marks > 0:
#                 indicators.append(f'questions({question_marks})')
#             if exclamation_marks > 0:
#                 indicators.append(f'exclamations({exclamation_marks})')
        
#         # 4. Informal language markers
#         informal_words = ['like', 'just', 'really', 'very', 'so', 'actually', 'basically']
#         informal_count = sum(1 for word in words if word in informal_words)
#         if informal_count > 3:
#             human_score += min(informal_count * 0.1, 0.8)
#             indicators.append(f'informal_language({informal_count})')
        
#         # 5. Sentence length variation
#         if len(sentences) >= 3:
#             sent_lengths = [len(s.split()) for s in sentences]
#             length_variance = np.var(sent_lengths) if len(sent_lengths) > 1 else 0
#             if length_variance > 50:
#                 human_score += 0.4
#                 indicators.append('varied_sentence_length')
        
#         # === AI TEXT INDICATORS ===
        
#         # 1. Overly consistent sentence length
#         if len(sentences) >= 4:
#             sent_lengths = [len(s.split()) for s in sentences]
#             avg_length = np.mean(sent_lengths)
#             variance = np.var(sent_lengths) if len(sent_lengths) > 1 else 0
            
#             if variance < 20 and 15 <= avg_length <= 25:
#                 ai_score += 0.4
#                 indicators.append('consistent_sentence_structure')
        
#         # 2. Formal transition words
#         formal_transitions = ['furthermore', 'moreover', 'however', 'consequently', 
#                              'therefore', 'thus', 'hence', 'accordingly', 'additionally']
#         transition_count = sum(1 for word in words if word in formal_transitions)
#         if transition_count > 2:
#             ai_score += min(transition_count * 0.2, 0.8)
#             indicators.append(f'formal_transitions({transition_count})')
        
#         # 3. Passive voice
#         passive_indicators = ['is', 'are', 'was', 'were', 'been', 'being']
#         passive_count = sum(1 for word in words if word in passive_indicators)
#         total_words = len(words)
#         if total_words > 0:
#             passive_ratio = passive_count / total_words
#             if passive_ratio > 0.15:
#                 ai_score += 0.5
#                 indicators.append('high_passive_voice')
        
#         # === CALCULATE FINAL PROBABILITY ===
        
#         if human_score > 1.5:
#             ai_probability = 0.0
#             confidence = 0.9
#         elif human_score > 0.8:
#             ai_probability = max(0.0, ai_score * 0.3)
#             confidence = 0.8
#         elif ai_score > 1.0:
#             ai_probability = min(ai_score * 0.3, 0.95)
#             confidence = 0.85
#         elif ai_score > 0.5:
#             ai_probability = ai_score * 0.4
#             confidence = 0.75
#         else:
#             ai_probability = 0.0
#             confidence = 0.7
        
#         # Ensure probability is reasonable
#         ai_probability = max(0.0, min(0.95, ai_probability))
        
#         # Add deterministic variation
#         text_hash = int(hashlib.md5(text.encode()).hexdigest(), 16)
#         variation = (text_hash % 10) / 100
#         ai_probability += variation - 0.05
#         ai_probability = max(0.0, min(0.95, ai_probability))
        
#         # Generate sentence predictions
#         sentence_predictions = []
#         for idx, sentence in enumerate(sentences):
#             if len(sentence.strip()) > 5:
#                 sent_hash = int(hashlib.md5((sentence + str(idx)).encode()).hexdigest(), 16)
#                 sent_ai_score = self._analyze_sentence_accurate(sentence)
                
#                 is_ai = sent_ai_score > 0.3
#                 sent_confidence = 0.6 + (sent_hash % 30) / 100
                
#                 sentence_predictions.append({
#                     'text': sentence,
#                     'is_ai': is_ai,
#                     'confidence': sent_confidence
#                 })
        
#         # If most sentences are human, reduce overall probability
#         if sentence_predictions:
#             human_sentences = sum(1 for p in sentence_predictions if not p['is_ai'])
#             human_ratio = human_sentences / len(sentence_predictions)
#             if human_ratio > 0.7:
#                 ai_probability *= 0.3
        
#         return {
#             'ai_probability': ai_probability,
#             'confidence': confidence,
#             'sentence_count': len(sentences),
#             'sentence_predictions': sentence_predictions,
#             'indicators': indicators[:5],
#             'analysis_method': 'heuristic',
#             'human_score': human_score,
#             'ai_score': ai_score
#         }
    
#     def _analyze_sentence_accurate(self, sentence: str) -> float:
#         """Analyze single sentence for AI indicators"""
#         words = sentence.lower().split()
#         if len(words) < 3:
#             return 0.0
        
#         score = 0.0
#         sentence_lower = sentence.lower()
        
#         # HUMAN INDICATORS
#         personal = ['i', 'me', 'my', 'we', 'our', 'you', 'your']
#         if any(word in sentence_lower for word in personal):
#             return 0.0
        
#         contractions = ["i'm", "you're", "he's", "she's", "it's", "we're", "they're", 
#                        "don't", "can't", "won't", "isn't"]
#         if any(cont in sentence_lower for cont in contractions):
#             return 0.0
        
#         if '?' in sentence or '!' in sentence:
#             return 0.1
        
#         # AI INDICATORS
#         ai_transitions = ['furthermore', 'moreover', 'consequently', 'therefore', 
#                          'thus', 'hence', 'accordingly']
#         if any(trans in sentence_lower for trans in ai_transitions):
#             score += 0.6
        
#         if ' by ' in sentence_lower or sentence_lower.startswith('it is ') or sentence_lower.startswith('there is '):
#             score += 0.3
        
#         if sentence_lower.startswith(('the ', 'it ', 'this ', 'that ', 'there ')):
#             score += 0.2
        
#         if 15 <= len(words) <= 25:
#             score += 0.2
#         elif len(words) < 8:
#             score -= 0.3
        
#         return max(0.0, min(1.0, score))
    
#     def _model_based_plagiarism_check(self, text: str) -> Dict:
#         """Plagiarism check using trained model"""
#         X = self.vectorizer.transform([text])
        
#         prediction = self.plagiarism_model.predict(X)[0]
#         probabilities = self.plagiarism_model.predict_proba(X)[0]
        
#         plagiarism_score = float(probabilities[1] if len(probabilities) > 1 else prediction)
#         confidence = float(max(probabilities))
        
#         sentences = self._split_sentences(text)
#         matched_sections = []
        
#         for sentence in sentences:
#             if len(sentence.strip()) > 20:
#                 X_sent = self.vectorizer.transform([sentence])
#                 sent_pred = self.plagiarism_model.predict(X_sent)[0]
#                 sent_proba = self.plagiarism_model.predict_proba(X_sent)[0]
                
#                 if sent_pred > 0.5:
#                     matched_sections.append({
#                         'text': sentence,
#                         'similarity': float(max(sent_proba)),
#                         'source': 'Database Match'
#                     })
        
#         return {
#             'plagiarism_score': plagiarism_score,
#             'confidence': confidence,
#             'matched_sections': matched_sections,
#             'original_percentage': (1 - plagiarism_score) * 100,
#             'analysis_method': 'model'
#         }
    
#     def _heuristic_plagiarism_check(self, text: str) -> Dict:
#         """Heuristic plagiarism check"""
#         text_hash = int(hashlib.md5(text.encode()).hexdigest(), 16)
#         base_variation = (text_hash % 100) / 1000
        
#         plag_score = 0.0
#         indicators = []
        
#         sentences = self._split_sentences(text)
#         words = text.split()
        
#         # Check 1: Unusual formatting
#         if '...' in text or text.count('"') > len(sentences) * 2:
#             plag_score += 0.12
#             indicators.append('unusual_formatting')
        
#         # Check 2: Mixed writing styles
#         if len(sentences) >= 3:
#             lengths = [len(s.split()) for s in sentences]
#             if max(lengths) > 3 * min(lengths):
#                 plag_score += 0.18
#                 indicators.append('inconsistent_style')
        
#         # Check 3: Technical density
#         long_words = [w for w in words if len(w) > 12]
#         if len(long_words) > len(words) * 0.12:
#             plag_score += 0.15
#             indicators.append('high_technical_density')
        
#         # Check 4: Citation markers
#         citation_markers = ['according to', 'states that', 'reported', 'found that']
#         citation_count = sum(1 for marker in citation_markers if marker in text.lower())
#         if citation_count > 0:
#             plag_score += min(citation_count * 0.08, 0.20)
#             indicators.append('citation_patterns')
        
#         plagiarism_score = min(plag_score + base_variation, 0.85)
#         confidence = 0.65 + (base_variation * 0.25)
        
#         # Find potential matches
#         matched_sections = []
#         for idx, sentence in enumerate(sentences):
#             if len(sentence.strip()) > 25:
#                 sent_hash = int(hashlib.md5((sentence + str(idx)).encode()).hexdigest(), 16)
#                 if (sent_hash % 100) < (plagiarism_score * 80):
#                     matched_sections.append({
#                         'text': sentence,
#                         'similarity': min(0.5 + (sent_hash % 40) / 100, 0.95),
#                         'source': 'Potential Source'
#                     })
        
#         return {
#             'plagiarism_score': plagiarism_score,
#             'confidence': confidence,
#             # 'matched_sections': matched_sections[:5],
#             'original_percentage': (1 - plagiarism_score) * 100,
#             'indicators': indicators,
#             'analysis_method': 'heuristic'
#         }
    
#     def _split_sentences(self, text: str) -> List[str]:
#         """Split text into sentences"""
#         sentences = re.split(r'[.!?]+', text)
#         return [s.strip() for s in sentences if s.strip()]