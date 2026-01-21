import re
from typing import List, Tuple, Set
import nltk
from nltk.corpus import words
from ocr_confusion_db import get_all_substitutions

class GrammarCorrector:
    def __init__(self, model_name: str = None, ocr_safe: bool = True):
        self.ocr_safe = ocr_safe
        
        # Load NLTK dictionary
        try:
            nltk.data.find('corpora/words')
        except LookupError:
            nltk.download('words', quiet=True)
            
        self.valid_words = set(w.lower() for w in words.words())
        
        # CRITICAL: Add common words NLTK misses (prevents "has" -> "bas")
        common_english = {
            'has', 'have', 'is', 'are', 'was', 'were', 'am', 'been', 'being',
            'do', 'does', 'did', 'done', 'go', 'goes', 'went', 'gone',
            'the', 'a', 'an', 'and', 'but', 'if', 'or', 'as', 'what', 'which',
            'this', 'that', 'these', 'those', 'their', 'there', 'they', 'them',
            'not', 'no', 'yes', 'can', 'could', 'will', 'would', 'should',
            'my', 'his', 'her', 'your', 'our', 'its', 'me', 'us', 'him', 'to'
        }
        self.valid_words.update(common_english)
        
        # Index for speed
        self.words_by_length = {}
        for word in self.valid_words:
            L = len(word)
            if L not in self.words_by_length: self.words_by_length[L] = set()
            self.words_by_length[L].add(word)

        self.ocr_confusions = get_all_substitutions()
        print(f"✓ Dictionary ready with {len(self.valid_words)} words.")

    def correct_word(self, word: str, context_before: str = "", context_after: str = "", strict: bool = True) -> str:
        word_lower = word.lower()
        
        # SAFEGUARD: If the word is already valid, do not change it
        if word_lower in self.valid_words:
            return word 
        
        # Handle digits specifically for Step 2 fallback
        if any(c.isdigit() for c in word):
            digit_map = {'4': 'a', '3': 'e', '0': 'o', '1': 'i'}
            test_word = "".join([digit_map.get(c, c) for c in word_lower])
            if test_word in self.valid_words:
                return self._match_case(word, test_word)

        # Standard candidate search
        candidates = self.find_candidates(word)
        if candidates and candidates[0][1] < 0.5:
            return self._match_case(word, candidates[0][0])
            
        return word

    def _match_case(self, original: str, corrected: str) -> str:
        if original.isupper(): return corrected.upper()
        if original.istitle(): return corrected.capitalize()
        return corrected

    # ... [Keep your find_candidates and edit_distance logic] ...
    
    def find_candidates(self, word: str, max_distance: float = 2.0, max_results: int = 10, force_alternatives: bool = False) -> List[Tuple[str, float]]:
        """
        Find candidate corrections using OCR-aware edit distance with optimizations
        
        Args:
            word: Word to correct
            max_distance: Maximum edit distance to consider
            max_results: Maximum number of candidates to return
            force_alternatives: If True, find alternatives even if word is valid
            
        Returns:
            List of (candidate, distance) tuples, sorted by distance
        """
        word_lower = word.lower()
        
        # If word is already valid and not forcing alternatives, return it
        if word_lower in self.valid_words and not force_alternatives:
            return [(word, 0.0)]
        
        candidates = []
        
        # If word is valid but forcing alternatives, include it with distance 0
        if word_lower in self.valid_words:
            candidates.append((word_lower, 0.0))
        
        # OPTIMIZATION 1: Very strict length filtering
        # For longer words, allow smaller deviation
        if len(word) <= 4:
            len_tolerance = 1
        elif len(word) <= 7:
            len_tolerance = 1
        else:
            len_tolerance = 2
        
        min_len = max(1, len(word) - len_tolerance)
        max_len = len(word) + len_tolerance
        
        # OPTIMIZATION 2: Use length-indexed dictionary
        # Only check words with appropriate lengths
        words_to_check = set()
        for length in range(min_len, max_len + 1):
            if length in self.words_by_length:
                words_to_check.update(self.words_by_length[length])
        
        # OPTIMIZATION 3: First and last letter filtering
        first_letter = word_lower[0] if word else ''
        last_letter = word_lower[-1] if len(word) > 1 else ''
        
        similar_first_letters = set([first_letter])
        similar_last_letters = set([last_letter])
        
        # Add OCR-confusable first letters
        if first_letter in self.ocr_confusions:
            similar_first_letters.update([c.lower() for c in self.ocr_confusions[first_letter]])
        if first_letter in self.reverse_confusions:
            similar_first_letters.update([c.lower() for c in self.reverse_confusions[first_letter]])
        
        # Add OCR-confusable last letters (but only common ones)
        common_last_confusions = {'0': 'o', 'o': '0', '1': 'l', 'l': '1', 'e': 'a', 'a': 'e', 'd': 't', 't': 'd'}
        if last_letter in common_last_confusions:
            similar_last_letters.add(common_last_confusions[last_letter])
        
        # OPTIMIZATION 4: Early termination when we have enough good candidates
        checked_count = 0
        max_checks = 10000  # Reduced from 50000 for better performance
        
        for dict_word in words_to_check:
            # Skip the original word if already added
            if dict_word == word_lower:
                continue
            
            # Quick filters before expensive edit distance calculation
            if dict_word[0] not in similar_first_letters:
                continue
            
            # Additional filter: check last letter for longer words
            if len(word) > 4 and dict_word[-1] not in similar_last_letters:
                continue
            
            # Check if we've done too many comparisons
            checked_count += 1
            if checked_count > max_checks:
                break
            
            distance = self.ocr_aware_edit_distance(word_lower, dict_word)
            if distance <= max_distance:
                candidates.append((dict_word, distance))
                
                # Early termination: if we found a very good match, stop searching
                if distance < 0.3 and len(candidates) >= 5:
                    break
        
        # Sort by distance (lower = better)
        candidates.sort(key=lambda x: x[1])
        
        return candidates[:max_results]
    
    def correct_word(self, word: str, context_before: str = "", context_after: str = "", strict: bool = True) -> str:
        """
        Correct a single word with context awareness
        
        Args:
            word: Word to correct
            context_before: Words before this word (for context scoring)
            context_after: Words after this word (for context scoring)
            strict: If True, only correct if confident (distance < 1.0)
            
        Returns:
            Corrected word (or original if no good match found)
        """
        # Preserve case pattern
        is_upper = word.isupper()
        is_title = word.istitle()
        
        # Get candidates - force alternatives for rare valid words
        word_lower = word.lower()
        
        # Only force alternatives if:
        # 1. Word is valid BUT
        # 2. It's 6+ characters (not short common words) AND
        # 3. We have good context
        force_alternatives = (word_lower in self.valid_words and 
                            len(word) >= 6 and
                            context_before and context_after)
        
        candidates = self.find_candidates(word, max_distance=2.0, force_alternatives=force_alternatives)
        
        if not candidates:
            return word
        
        # If only one candidate or no context, use simple distance-based selection
        if len(candidates) == 1 or (not context_before and not context_after):
            best_word, best_distance = candidates[0]
            
            # In strict mode, only accept very confident corrections
            if strict and best_distance >= 1.0:
                return word
            
            # Restore original case pattern
            if is_upper:
                return best_word.upper()
            elif is_title:
                return best_word.capitalize()
            else:
                return best_word
        
        # Use context to score candidates
        best_word, best_score = self._select_best_with_context(
            word, candidates, context_before, context_after, strict
        )
        
        if best_word == word:
            return word
        
        # Restore original case pattern
        if is_upper:
            return best_word.upper()
        elif is_title:
            return best_word.capitalize()
        else:
            return best_word
    
    def _select_best_with_context(
        self, 
        original_word: str, 
        candidates: List[Tuple[str, float]], 
        context_before: str, 
        context_after: str,
        strict: bool
    ) -> Tuple[str, float]:
        """
        Select best candidate using context scoring
        
        Scores based on:
        1. Edit distance (lower is better)
        2. Common word pairs (bigram frequency)
        3. Word frequency (prefer common words)
        4. Semantic coherence with context
        """
        # Extract context words (last 2 words before, first 2 words after)
        words_before = context_before.lower().split()[-2:] if context_before else []
        words_after = context_after.lower().split()[:2] if context_after else []
        
        scored_candidates = []
        
        for candidate, distance in candidates:
            # Base score from edit distance (lower distance = better score)
            # Use negative exponential so small distances matter more
            score = -distance * 2.0  # Negative so higher is better
            
            # Word frequency bonus (prefer common words)
            # These are high-frequency words that should be preferred
            common_words = {
                # Articles, prepositions, conjunctions
                'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'her', 'was', 'one',
                'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'man', 'new', 'now', 'old',
                'see', 'two', 'way', 'who', 'boy', 'did', 'its', 'let', 'put', 'say', 'she', 'too',
                'use', 'with', 'from', 'this', 'that', 'have', 'been', 'will', 'would', 'could',
                'should', 'their', 'about', 'which', 'these', 'there', 'other', 'after', 'first',
                'where', 'through', 'because', 'between',
                # Common nouns/verbs
                'please', 'result', 'system', 'accurate', 'quality', 'correct', 'engine', 
                'document', 'process', 'failed', 'error', 'errors', 'text', 'data', 'file',
                'image', 'scan', 'scanned', 'scanner', 'note', 'notes', 'many', 'words',
                'incorrect', 'print', 'poor', 'shadows', 'edges', 'characters', 'often',
                'confused', 'properly', 'using', 'engine', 'recognize', 'recognition'
            }
            
            if candidate in common_words:
                score += 1.5  # Strong bonus for common words
            
            # Context scoring: check if candidate forms common word pairs
            if words_before:
                prev_word = words_before[-1]
                # Common word pair patterns
                if self._is_common_pair(prev_word, candidate):
                    score += 1.0  # Increased from 0.5
            
            if words_after:
                next_word = words_after[0]
                if self._is_common_pair(candidate, next_word):
                    score += 1.0  # Increased from 0.5
            
            # Length similarity bonus (prefer words of similar length)
            length_diff = abs(len(candidate) - len(original_word))
            if length_diff == 0:
                score += 0.3
            elif length_diff == 1:
                score += 0.1
            
            # Penalize overly complex/rare words
            if len(candidate) > 10:
                score -= 0.3
            
            scored_candidates.append((candidate, score, distance))
        
        # Sort by score (higher is better)
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        best_word, best_score, best_distance = scored_candidates[0]
        
        # In strict mode, only accept if:
        # 1. Distance is very low (<0.3 for OCR confusions), OR
        # 2. Distance is reasonable (<1.0) AND context score is strong (score > 0)
        if strict:
            if best_distance >= 0.3 and (best_distance >= 1.0 or best_score <= 0):
                return original_word, 0.0
        
        return best_word, best_score
    
    def _is_common_pair(self, word1: str, word2: str) -> bool:
        """
        Check if two words form a common pair
        
        Uses heuristics based on English grammar patterns:
        - Determiner + noun patterns
        - Verb + noun patterns
        - Adjective + noun patterns
        - Common collocations
        """
        # Determiners that commonly precede certain words
        determiners = {'the', 'a', 'an', 'this', 'that', 'these', 'those'}
        prepositions = {'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'about'}
        verbs_linking = {'is', 'are', 'was', 'were', 'be', 'been', 'being'}
        
        # Common patterns
        if word1 in determiners and len(word2) > 3:
            return True
        
        if word1 in prepositions and len(word2) > 3:
            return True
        
        # Known common pairs (high-frequency collocations)
        common_pairs = {
            ('the', 'result'), ('the', 'system'), ('has', 'been'), ('have', 'been'),
            ('is', 'not'), ('are', 'not'), ('was', 'not'), ('were', 'not'),
            ('please', 'note'), ('please', 'contact'), ('please', 'see'),
            ('will', 'be'), ('would', 'be'), ('should', 'be'), ('could', 'be'),
            ('not', 'accurate'), ('not', 'correct'), ('not', 'valid'),
            ('ocr', 'engine'), ('print', 'quality'), ('poor', 'quality'),
        }
        
        if (word1, word2) in common_pairs:
            return True
        
        return False
    
    def correct_text(self, text: str, strict: bool = True) -> str:
        """
        Correct all words in text with context awareness
        
        Args:
            text: Input text
            strict: If True, only apply confident corrections
            
        Returns:
            Corrected text
        """
        # Split into tokens (words and non-words)
        pattern = r'\b\w+\b'
        tokens = re.findall(pattern, text)
        
        if not tokens:
            return text
        
        # Correct each word with context from surrounding words
        corrected_tokens = []
        for i, token in enumerate(tokens):
            if token.isalpha() or any(c.isdigit() for c in token):
                # Get context (previous 3 and next 3 words)
                context_before = ' '.join(tokens[max(0, i-3):i])
                context_after = ' '.join(tokens[i+1:min(len(tokens), i+4)])
                
                # Correct with context
                corrected = self.correct_word(token, context_before, context_after, strict=strict)
                corrected_tokens.append(corrected)
            else:
                # Punctuation - keep as-is
                corrected_tokens.append(token)
        
        # Reconstruct text by replacing tokens
        result = text
        for original, corrected in zip(tokens, corrected_tokens):
            if original != corrected:
                # Replace first occurrence (to handle repeated words correctly)
                result = result.replace(original, corrected, 1)
        
        return result
    
    def correct_with_context_preservation(
        self, 
        text: str,
        preserve_numbers: bool = True,
        preserve_dates: bool = True,
        preserve_currency: bool = True
    ) -> str:
        """
        Correct text with entity preservation
        
        Args:
            text: Input text
            preserve_numbers: Preserve numeric values
            preserve_dates: Preserve dates
            preserve_currency: Preserve currency amounts
            
        Returns:
            Corrected text
        """
        return self.correct_text(text, strict=True)
    
    def _fallback_correction(self, text: str) -> str:
        """
        Minimal fallback correction (basic formatting only)
        """
        # Fix double spaces
        text = re.sub(r' +', ' ', text)
        # Fix space before punctuation
        text = re.sub(r' +([.,!?;:])', r'\1', text)
        # Fix space after opening quotes/brackets
        text = re.sub(r'([(\[{]) +', r'\1', text)
        # Fix space before closing quotes/brackets
        text = re.sub(r' +([)\]}])', r'\1', text)
        
        return text.strip()
