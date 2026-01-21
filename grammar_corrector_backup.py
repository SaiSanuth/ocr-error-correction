"""
Step 2: Grammar and Spell Correction
Uses seq2seq models for context-aware grammar and spelling correction
Supports: T5, BART, and other seq2seq models fine-tuned for grammar correction
Includes OCR-specific validation to prevent hallucinations
"""
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    T5ForConditionalGeneration,
    T5Tokenizer,
    pipeline
)
from typing import List, Dict, Optional, Tuple
import re
from config import config
from ocr_validator import OCRValidator
from nltk.corpus import words as nltk_words
import nltk

# Ensure words corpus is available
try:
    nltk.data.find('corpora/words')
except LookupError:
    nltk.download('words', quiet=True)


class GrammarCorrector:
    """
    Grammar and spell correction using transformer models
    Supports multiple model types: T5, BART, etc.
    """
    
    def __init__(
        self, 
        model_name: str = "pszemraj/flan-t5-large-grammar-synthesis",
        use_gpu: bool = True,
        ocr_safe: bool = True
    ):
        """
        Initialize grammar corrector
        
        Args:
            model_name: Hugging Face model for grammar correction
                       Options:
                       - "pszemraj/flan-t5-large-grammar-synthesis" (default)
                       - "vennify/t5-base-grammar-correction" (less creative)
                       - "prithivida/grammar_error_correcter_v1" (OCR-friendly)
                       - "facebook/bart-large-cnn"
            use_gpu: Whether to use GPU acceleration
            ocr_safe: Enable OCR-specific validation to prevent hallucinations
        """
        self.model_name = model_name
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        self.ocr_safe = ocr_safe
        
        # Initialize OCR validator
        if ocr_safe:
            self.validator = OCRValidator()
        else:
            self.validator = None
        
        print(f"Loading Grammar Corrector: {model_name}")
        print(f"Device: {self.device}")
        print(f"OCR-safe mode: {ocr_safe}")
        
        # Load English dictionary for spell checking
        self.valid_words = set(w.lower() for w in nltk_words.words())
        print(f"✓ Loaded {len(self.valid_words)} dictionary words")
        
        # Load tokenizer and model
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            print("✓ Grammar correction model loaded successfully\n")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            print("Falling back to lightweight spell checker...\n")
            self.model = None
            self.tokenizer = None
    
    def correct_grammar(
        self, 
        text: str, 
        max_length: int = 512,
        num_beams: int = 4,
        temperature: float = 0.0,  # Changed to 0.0 for deterministic output
        validate_output: bool = None  # None = use self.ocr_safe setting
    ) -> str:
        """
        Correct grammar and spelling errors in text
        
        Args:
            text: Input text to correct
            max_length: Maximum length of output
            num_beams: Number of beams for beam search
            temperature: Sampling temperature (0.0 = deterministic, reduces hallucination)
            validate_output: Whether to validate against OCR constraints (default: use ocr_safe setting)
            
        Returns:
            Corrected text
        """
        if self.model is None:
            return self._fallback_correction(text)
        
        if validate_output is None:
            validate_output = self.ocr_safe
        
        # Protect technical tokens if OCR-safe mode is enabled
        protected_text = text
        protection_map = {}
        if validate_output and self.validator:
            protected_text, protection_map = self.validator.protect_technical_tokens(text)
        
        # Prepare input based on model type
        if "flan-t5" in self.model_name.lower() or "t5" in self.model_name.lower():
            input_text = f"grammar: {protected_text}"
        elif "bart" in self.model_name.lower():
            input_text = protected_text
        else:
            input_text = f"correct: {protected_text}"
        
        # Tokenize
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding=True
        ).to(self.device)
        
        # Generate correction with stricter parameters for OCR safety
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                temperature=temperature if temperature > 0 else None,
                do_sample=False,  # Disable sampling for deterministic output
                early_stopping=True,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2  # Slight penalty to avoid loops
            )
        
        corrected = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        corrected = corrected.strip()
        
        # Remove prompt prefixes
        for prefix in ['grammar:', 'correct:', 'grammar', 'correct']:
            if corrected.lower().startswith(prefix + ' '):
                corrected = corrected[len(prefix) + 1 :].strip()
            elif corrected.lower().startswith(prefix):
                corrected = corrected[len(prefix) :].strip()
        
        # Restore protected tokens
        if protection_map:
            corrected = self.validator.restore_protected_tokens(corrected, protection_map)
        
        # Validate output if OCR-safe mode is enabled
        if validate_output and self.validator:
            is_valid, issues = self.validator.validate_correction(text, corrected, strict=False)
            if not is_valid:
                # Log issues and attempt to fix
                print(f"⚠ OCR validation issues detected: {issues}")
                corrected = self.validator.fix_hallucinations(text, corrected)
        
        return corrected
    
    def correct_sentences(
        self, 
        text: str,
        sentence_max_length: int = 256
    ) -> str:
        """
        Correct text sentence by sentence for better accuracy on long texts
        
        Args:
            text: Input text
            sentence_max_length: Max length per sentence
            
        Returns:
            Corrected text
        """
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        corrected_sentences = []
        for sentence in sentences:
            if len(sentence.strip()) == 0:
                continue
            
            corrected = self.correct_grammar(
                sentence,
                max_length=sentence_max_length,
                num_beams=4
            )
            corrected_sentences.append(corrected)
        
        return ' '.join(corrected_sentences)
    
    def correct_with_context_preservation(
        self, 
        text: str,
        preserve_numbers: bool = True,
        preserve_dates: bool = True,
        preserve_currency: bool = True
    ) -> str:
        """
        Correct grammar while preserving specific entities
        
        For OCR text, we only apply minimal formatting fixes to avoid
        over-correction and introducing errors.
        
        Args:
            text: Input text
            preserve_numbers: Preserve numeric values
            preserve_dates: Preserve dates
            preserve_currency: Preserve currency amounts
            
        Returns:
            Corrected text with preserved entities
        """
        # For all text, use minimal fallback correction only
        # Grammar models are too aggressive for OCR and introduce errors
        return self._fallback_correction(text)
    
    def _word_by_word_correction(self, text: str) -> str:
        """
        Correct text word-by-word to preserve structure
        Uses edit distance and dictionary lookup to fix spelling intelligently
        
        Args:
            text: Input text
            
        Returns:
            Corrected text with preserved structure
        """
        # Tokenize into words while preserving punctuation and spacing
        tokens = re.findall(r'\b\w+\b|[^\w\s]|\s+', text)
        corrected_tokens = []
        
        for token in tokens:
            # Only correct word tokens (not punctuation or whitespace)
            if re.match(r'\b\w+\b', token):
                corrected_word = self._correct_word_intelligent(token)
                corrected_tokens.append(corrected_word)
            else:
                # Keep punctuation and whitespace as-is
                corrected_tokens.append(token)
        
        return ''.join(corrected_tokens)
    
    def _correct_word_intelligent(self, word: str) -> str:
        """
        Intelligently correct a word using edit distance and dictionary
        
        Args:
            word: Word to correct
            
        Returns:
            Corrected word
        """
        # Preserve original casing pattern
        is_title = word.istitle()
        is_upper = word.isupper()
        word_lower = word.lower()
        
        # If word is valid, keep it
        if word_lower in self.valid_words:
            return word
        
        # If word has no OCR-like errors, keep it (might be proper noun, acronym)
        has_numbers = any(c.isdigit() for c in word)
        has_mixed_case = any(c.isupper() for c in word[1:]) and any(c.islower() for c in word)
        
        if not has_numbers and not has_mixed_case and len(word) >= 4:
            # Probably a proper noun or technical term
            return word
        
        # Find best correction using edit distance
        best_candidate = word
        min_distance = float('inf')
        
        # Generate candidates from dictionary with similar length and edit distance
        for dict_word in self.valid_words:
            # Skip if length difference is too large
            if abs(len(dict_word) - len(word_lower)) > 3:
                continue
            
            # Calculate edit distance
            distance = self._edit_distance(word_lower, dict_word)
            
            # Only consider close matches
            if distance < min_distance and distance <= max(2, len(word) // 3):
                min_distance = distance
                best_candidate = dict_word
        
        # Apply original casing pattern to best candidate
        if best_candidate != word_lower:
            if is_upper:
                return best_candidate.upper()
            elif is_title:
                return best_candidate.capitalize()
            else:
                return best_candidate
        
        return word
    
    def _edit_distance(self, s1: str, s2: str) -> int:
        """
        Calculate Levenshtein edit distance between two strings
        
        Args:
            s1: First string
            s2: Second string
            
        Returns:
            Edit distance
        """
        if len(s1) < len(s2):
            return self._edit_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                # Cost of insertions, deletions, or substitutions
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def _fallback_correction(self, text: str) -> str:
        """
        Lightweight fallback correction using rule-based approaches
        Used when model loading fails or for structured documents
        """
        corrected = text
        
        # Basic corrections - be very conservative for structured documents
        corrections = [
            (r'\s+', ' '),  # Multiple spaces to single space
            (r'\s+([.,!?;:])', r'\1'),  # Remove space before punctuation
            (r'([.,!?;:])([a-zA-Z])', r'\1 \2'),  # Add space after punctuation if missing
        ]
        
        for pattern, replacement in corrections:
            corrected = re.sub(pattern, replacement, corrected)
        
        # Fix common OCR casing issues but preserve acronyms and proper nouns
        # Only fix obvious mistakes like "iS" -> "is" when between lowercase words
        words = corrected.split()
        fixed_words = []
        for i, word in enumerate(words):
            # Fix isolated single letters that should be capitalized
            if word.lower() == 'i' and not word.isupper():
                fixed_words.append('I')
            # Fix "iS" to "is" when it's clearly a verb (not at start of sentence)
            elif word == 'iS' and i > 0:
                fixed_words.append('is')
            # Fix "Is" to "is" when mid-sentence
            elif word == 'Is' and i > 0 and i < len(words) - 1:
                prev_word = words[i-1]
                # If previous word doesn't end with sentence-ending punctuation
                if not prev_word.endswith(('.', '!', '?')):
                    fixed_words.append('is')
                else:
                    fixed_words.append(word)
            else:
                fixed_words.append(word)
        
        corrected = ' '.join(fixed_words)
        
        return corrected.strip()
    
    def batch_correct(
        self, 
        texts: List[str],
        batch_size: int = 8
    ) -> List[str]:
        """
        Correct multiple texts in batches for efficiency
        
        Args:
            texts: List of texts to correct
            batch_size: Number of texts to process together
            
        Returns:
            List of corrected texts
        """
        if self.model is None:
            return [self._fallback_correction(t) for t in texts]
        
        corrected_texts = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Prepare inputs
            input_texts = [f"grammar: {t}" if "t5" in self.model_name.lower() else t 
                          for t in batch]
            
            inputs = self.tokenizer(
                input_texts,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=True
            ).to(self.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=512,
                    num_beams=4,
                    early_stopping=True
                )
            
            # Decode
            batch_corrected = self.tokenizer.batch_decode(
                outputs, 
                skip_special_tokens=True
            )
            corrected_texts.extend(batch_corrected)
        
        return corrected_texts


def test_grammar_corrector():
    """Test the grammar corrector"""
    print("="*80)
    print("GRAMMAR & SPELL CORRECTION TEST")
    print("="*80)
    print()
    
    # Initialize corrector (will fallback if model not available)
    corrector = GrammarCorrector(
        model_name="pszemraj/flan-t5-large-grammar-synthesis"
    )
    
    test_cases = [
        "The total amount payable Is Rs. 10,500.00 due on 01/05/2024.",
        "This is good test of the system it works well.",
        "i dont know if this are correct but it look good",
        "OCR errors can effect the grammer and spelling of text",
        "We needs to correcting this errors for better accuracy",
    ]
    
    print("Testing grammar correction:\n")
    for i, text in enumerate(test_cases, 1):
        print(f"Test {i}:")
        print(f"  Original:  {text}")
        corrected = corrector.correct_grammar(text)
        print(f"  Corrected: {corrected}")
        print()


if __name__ == "__main__":
    test_grammar_corrector()
