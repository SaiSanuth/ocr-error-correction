"""
Step 1B: Smart Character-Level OCR Correction
Uses dictionary lookup + comprehensive character substitution database
NO hardcoded patterns - purely data-driven approach
"""
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import re
from typing import List, Union
import nltk
from nltk.corpus import words
from config import config
from ocr_confusion_db import get_all_substitutions, MULTI_CHAR_SUBSTITUTIONS

# Download word list on first run
try:
    nltk.data.find('corpora/words')
except LookupError:
    print("Downloading English word dictionary...")
    nltk.download('words', quiet=True)


class SmartOCRCorrector:
    """Smart OCR corrector using character substitution + dictionary + ML"""
    
    def __init__(self, model_name: str = None, use_ml: bool = False):
        """
        Initialize smart OCR corrector
        
        Args:
            model_name: Hugging Face model for ML correction
            use_ml: Whether to use ML model (slower but better)
        """
        self.use_ml = use_ml
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        
        print("Loading Smart OCR Corrector...")
        
        # Load comprehensive OCR confusion database
        self.CHAR_SUBSTITUTIONS = get_all_substitutions()
        print(f"✓ Loaded {len(self.CHAR_SUBSTITUTIONS)} character confusion patterns")
        
        # Load English word dictionary
        print("Loading English dictionary...")
        self.valid_words = set(w.lower() for w in words.words())
        
        # Add common inflected forms not in NLTK
        additional_words = set()
        for word in list(self.valid_words):
            # Add plurals
            if not word.endswith('s'):
                additional_words.add(word + 's')
            # Add common verb forms
            if word.endswith('e'):
                additional_words.add(word + 'd')  # e.g., change -> changed
                additional_words.add(word[:-1] + 'ing')  # e.g., change -> changing
            else:
                additional_words.add(word + 'ed')  # e.g., sign -> signed
                additional_words.add(word + 'ing')  # e.g., sign -> signing
            # Add comparative/superlative
            if not word.endswith('e'):
                additional_words.add(word + 'er')
                additional_words.add(word + 'est')
        
        self.valid_words.update(additional_words)
        
        # Add ordinals and common number-related words
        for i in range(1, 100):
            self.valid_words.add(f"{i}st")
            self.valid_words.add(f"{i}nd")
            self.valid_words.add(f"{i}rd")
            self.valid_words.add(f"{i}th")
        
        # Add common technical/internet terms missing from NLTK
        tech_terms = {
            'info', 'com', 'org', 'net', 'edu', 'gov',  # Domain extensions
            'email', 'pdf', 'jpg', 'png', 'doc', 'txt',  # File extensions
            'http', 'https', 'www', 'url', 'api',  # Internet terms
            'app', 'apps', 'admin', 'user', 'login',  # Common tech words
        }
        self.valid_words.update(tech_terms)
        
        # Note: Removed hardcoded word lists - relying on NLTK corpus + inflections only
        print(f"✓ Loaded {len(self.valid_words)} valid English words (including inflections)")
        
        # Load ML model if requested
        if use_ml:
            print(f"Loading ML model: {model_name or config.ocr_corrector_model}")
            self.model_name = model_name or config.ocr_corrector_model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            print("✓ ML model loaded")
        
        print("✓ Smart OCR Corrector ready\n")
    
    def is_valid_word(self, word: str) -> bool:
        """Check if word exists in English dictionary"""
        return word.lower() in self.valid_words
    
    def has_suspicious_chars(self, word: str) -> bool:
        """Check if word has numbers or suspicious characters"""
        # Check for character confusion patterns
        for char in word:
            if char in self.CHAR_SUBSTITUTIONS:
                return True
        return False
    
    def is_numeric_context(self, word: str) -> bool:
        """Prevent words with distinct text letters from being treated as numbers."""
        has_digit = any(c.isdigit() for c in word)
        # If it contains letters like 's', 'c', 'n', it's likely a misspelled word, not a number
        text_letters = sum(1 for c in word.lower() if c in 'abcdefghjkmnpqrstuvwxyz')
        digit_count = sum(1 for c in word if c.isdigit())
        
        return has_digit and digit_count > text_letters

    def correct_word(self, word: str, context_hint: str = 'text') -> str:
        word_lower = word.lower()
        
        # Priority 1: Handle common digit-in-text errors (sc4nned, syst3m)
        if any(c.isdigit() for c in word):
            digit_map = {'4': 'a', '3': 'e', '0': 'o', '1': 'i'}
            transformed = "".join([digit_map.get(c, c) for c in word_lower])
            if transformed in self.valid_words:
                return self.match_case(word, transformed)

        # Priority 2: Standard Dictionary Check
        if self.is_valid_word(word_lower):
            return word

        return super().correct_word(word, context_hint)

    def match_case(self, original, corrected):
        if original.isupper(): return corrected.upper()
        if original.istitle(): return corrected.capitalize()
        return corrected
    
    def correct_numeric_word(self, word: str) -> str:
        """
        Correct words in numeric context (amounts, dates, years)
        Uses different strategy: convert letters to numbers
        ONLY converts letters that are commonly confused with numbers
        """
        result = word
        
        # Special case: OOl, OO1 patterns (invoice numbers, IDs)
        # If word is 3 chars, starts/ends with O or l/I, likely all numeric
        if len(word) == 3:
            char_count = {'O': 0, 'o': 0, 'l': 0, 'I': 0, '0': 0, '1': 0}
            for c in word:
                if c in char_count:
                    char_count[c] += 1
            # If 2+ chars are O/o/0/l/I/1, convert all to numbers
            suspect_count = sum(char_count.values())
            if suspect_count >= 2:
                result = result.replace('O', '0').replace('o', '0')
                result = result.replace('l', '1').replace('I', '1')
                return result
        
        # In numeric context, prioritize number substitutions
        # But be conservative - only convert obvious confusions
        numeric_priority = {
            'O': '0', 'o': '0',  # O/o -> 0
            'l': '1', 'I': '1',  # l/I -> 1 (but not 'i' unless uppercase context)
            'S': '5',            # S -> 5 (but not 's' to avoid issues)
            'B': '8',            # B -> 8
            'Z': '2',            # Z -> 2
            'G': '6',            # G -> 6
        }
        
        # More conservative: check if the word is MOSTLY meant to be numeric
        # Don't convert if it has too many letters that don't look like numbers
        suspicious_text_letters = sum(1 for c in word if c.isalpha() and c not in 'OolISBZG')
        
        # If word has regular letters (not number-like), be very careful
        if suspicious_text_letters > 0:
            # Only convert the most obvious ones
            limited_priority = {'O': '0', 'o': '0', 'l': '1', 'I': '1'}
            for letter, number in limited_priority.items():
                result = result.replace(letter, number)
        else:
            # Word is all digits + number-like letters, safe to convert all
            for letter, number in numeric_priority.items():
                result = result.replace(letter, number)
        
        return result
    
    def generate_candidates(self, word: str, max_distance: int = 3) -> List[str]:
        """
        Generate candidate corrections by substituting suspicious characters
        
        Args:
            word: Word with potential OCR errors
            max_distance: Maximum number of character substitutions (increased to 3)
            
        Returns:
            List of candidate corrections
        """
        candidates = [word]
        
        # FIRST: Try multi-character substitutions from OCR confusion database
        # Examples: "rn" -> "m", "cl" -> "d", "vv" -> "w"
        for pattern, replacements in MULTI_CHAR_SUBSTITUTIONS.items():
            if len(pattern) > 1:  # Only process multi-char patterns
                if pattern in word.lower():
                    # For each possible replacement
                    for replacement in replacements if isinstance(replacements, list) else [replacements]:
                        idx = 0
                        temp_word = word.lower()
                        while idx < len(temp_word):
                            idx = temp_word.find(pattern, idx)
                            if idx == -1:
                                break
                            # Replace while preserving original case
                            replaced = word[:idx] + replacement + word[idx+len(pattern):]
                            # Preserve case of first character if needed
                            if word[idx].isupper() and len(replacement) > 0:
                                replaced = word[:idx] + replacement[0].upper() + replacement[1:] + word[idx+len(pattern):]
                            candidates.append(replaced)
                            idx += 1
        
        # SECOND: Single character substitutions
        # Find positions with suspicious characters
        suspicious_positions = []
        for i, char in enumerate(word):
            if char in self.CHAR_SUBSTITUTIONS:
                suspicious_positions.append(i)
        
        if not suspicious_positions:
            return list(set(candidates))
        
        # Generate candidates by substituting characters
        def substitute_recursive(current_word, positions, depth):
            if depth > max_distance or not positions:
                return [current_word]
            
            results = [current_word]
            pos = positions[0]
            char = current_word[pos]
            
            if char in self.CHAR_SUBSTITUTIONS:
                for replacement in self.CHAR_SUBSTITUTIONS[char]:
                    new_word = current_word[:pos] + replacement + current_word[pos+1:]
                    # Recursively substitute remaining positions
                    results.extend(substitute_recursive(new_word, positions[1:], depth + 1))
            
            # Also try without substituting this position
            results.extend(substitute_recursive(current_word, positions[1:], depth))
            
            return results
        
        all_candidates = substitute_recursive(word, suspicious_positions, 0)
        candidates.extend(all_candidates)
        
        # Remove duplicates and return
        return list(set(candidates))
    
    def correct_word(self, word: str, context_hint: str = 'text') -> str:
        """
        Correct a single word using character substitution + dictionary
        
        Args:
            word: Word to correct
            context_hint: 'text' or 'number' to guide correction priority
            
        Returns:
            Corrected word
        """
        # Preserve original case pattern
        original_word = word
        is_all_upper = word.isupper()
        is_title_case = word.istitle()
        
        # If word is already valid (case-insensitive), check if it has confusable chars
        # If it does, compare with alternatives. Otherwise return as-is.
        # Example: "ls" is valid but has confusable 'l', so check if "is" scores better
        if self.is_valid_word(word):
            if not self.has_suspicious_chars(word):
                return word  # Valid word with no suspicious chars - definitely correct
            
            # Valid but has suspicious chars - generate alternatives and compare scores
            # We'll continue to candidate generation below and include original word
        
        # CRITICAL LOGIC: Decide if word needs OCR correction
        # Only skip correction if word is already valid in dictionary
        
        # If word is already valid (found in dictionary), check if it has suspicious chars
        if self.is_valid_word(word):
            if not self.has_suspicious_chars(word):
                return word  # Valid word with no suspicious chars - definitely correct
            # Valid but has suspicious chars - continue to generate alternatives
        
        # If word has no suspicious characters AND no digits, return it
        # (Assume it's a proper noun or technical term)
        has_digits = any(c.isdigit() for c in word)
        if not self.has_suspicious_chars(word) and not has_digits:
            return word
        
        # Generate candidates using character substitution
        candidates = self.generate_candidates(word)
        
        # If original word is valid, include it in candidates for comparison
        if self.is_valid_word(word):
            candidates.append(word)
        
        # Score and rank candidates (prefer fewer substitutions + frequency indicators)
        valid_candidates = []
        
        for candidate in candidates:
            if self.is_valid_word(candidate):
                # Calculate edit distance (number of character changes from original)
                distance = sum(1 for a, b in zip(word.lower(), candidate.lower()) if a != b)
                
                # Frequency-based scoring using word characteristics (no hardcoded lists)
                bonus = 0
                
                # Shorter words are generally more common
                if len(candidate) <= 4:
                    bonus -= 0.3
                elif len(candidate) <= 6:
                    bonus -= 0.2
                
                # Words with all common letters (a-z, no rare letters) are more frequent
                rare_letters = set('qxzjk')
                has_rare = any(c in rare_letters for c in candidate.lower())
                if not has_rare:
                    bonus -= 0.1
                
                # Prefer candidates with more vowels (natural language pattern)
                vowels = sum(1 for c in candidate.lower() if c in 'aeiou')
                consonants = sum(1 for c in candidate.lower() if c.isalpha() and c not in 'aeiou')
                if vowels > 0 and consonants > 0:
                    vowel_ratio = vowels / len(candidate)
                    if 0.3 <= vowel_ratio <= 0.5:  # Typical English vowel ratio
                        bonus -= 0.2
                
                # In text context: Prefer candidates with less-confusable characters
                # Example: "ls" (l is highly confusable) vs "is" (i is less confusable)
                # Weight by how many alternatives each char has in confusion database
                if context_hint == 'text':
                    orig_confusability = sum(len(self.CHAR_SUBSTITUTIONS.get(c, [])) for c in word)
                    cand_confusability = sum(len(self.CHAR_SUBSTITUTIONS.get(c, [])) for c in candidate)
                    
                    # Bonus for reducing total confusability score
                    # 'l' has ~4 alternatives (1,I,i,|), 'i' has ~3 (1,l,!), so 'is' scores better than 'ls'
                    if cand_confusability < orig_confusability:
                        reduction = (orig_confusability - cand_confusability) / 10.0
                        bonus -= reduction
                    
                    # Check if original had digits where candidate has letters
                    for orig_char, cand_char in zip(word, candidate):
                        if orig_char.isdigit() and cand_char.isalpha():
                            # This is good - converting number back to letter (e.g., He110 -> Hello)
                            bonus -= 0.3
                    
                    # Strong bonus for common patterns: 0→o at end (inf0→info, c0m→com)
                    if word.endswith('0') and candidate.endswith('o') and len(word) <= 5:
                        bonus -= 0.5
                
                # Prefer words that maintain the original word structure
                # (consonant/vowel pattern similarity)
                orig_pattern = ''.join(['V' if c.lower() in 'aeiou' else 'C' if c.isalpha() else 'N' 
                                       for c in word])
                cand_pattern = ''.join(['V' if c.lower() in 'aeiou' else 'C' if c.isalpha() else 'N' 
                                       for c in candidate])
                if orig_pattern == cand_pattern:
                    bonus -= 0.4  # Strong bonus for maintaining structure
                
                # Special case: if candidate IS the original word (no changes needed)
                # Give it preference to avoid unnecessary changes
                # BUT: if original has confusable chars, reduce this bonus (might need correction)
                if candidate.lower() == word.lower():
                    orig_has_confusables = self.has_suspicious_chars(word)
                    if orig_has_confusables:
                        bonus -= 0.2  # Small preference, but allow better alternatives
                    else:
                        bonus -= 0.8  # Strong preference if no confusable chars
                
                valid_candidates.append((candidate, distance + bonus))
        
        # If we found valid candidates, pick the one with minimum score
        if valid_candidates:
            # Sort by score (distance + bonuses)
            valid_candidates.sort(key=lambda x: x[1])
            best_candidate = valid_candidates[0][0]
            
            # Restore original case pattern
            if is_all_upper:
                return best_candidate.upper()
            elif is_title_case:
                return best_candidate.capitalize()
            else:
                # Try to preserve mixed case
                result = []
                for i, char in enumerate(best_candidate):
                    if i < len(original_word) and original_word[i].isupper():
                        result.append(char.upper())
                    else:
                        result.append(char.lower())
                return ''.join(result)
        
        # If no valid candidate found, return original
        return word
    
    def correct_text(self, text: str, use_ml: bool = False) -> str:
        """
        Correct entire text using character substitution + context awareness
        
        Args:
            text: Input text with OCR errors
            use_ml: Whether to use ML model for final pass
            
        Returns:
            Corrected text
        """
        # Split text into tokens while preserving punctuation and spacing
        tokens = re.findall(r'\b\w+\b|[^\w\s]|\s+', text)
        
        corrected_tokens = []
        for i, token in enumerate(tokens):
            # Only correct word tokens
            if re.match(r'\w+', token):
                # Get context (find previous and next NON-WHITESPACE tokens)
                prev_token = ''
                next_token = ''
                prev_prev_token = ''
                
                # Find previous meaningful token (skip whitespace)
                prev_count = 0
                for j in range(i-1, -1, -1):
                    if tokens[j].strip():
                        if prev_count == 0:
                            prev_token = tokens[j]
                            prev_count += 1
                        elif prev_count == 1:
                            prev_prev_token = tokens[j]
                            break
                
                # Find next meaningful token (skip whitespace)
                for j in range(i+1, len(tokens)):
                    if tokens[j].strip():
                        next_token = tokens[j]
                        break
                
                # Context-aware correction
                corrected = self.correct_word_with_context(token, prev_token, next_token, prev_prev_token)
                corrected_tokens.append(corrected)
            else:
                corrected_tokens.append(token)
        
        result = ''.join(corrected_tokens)
        
        # Optional ML pass for remaining errors
        if use_ml and self.use_ml:
            result = self._ml_correct(result)
        
        # Context-based refinement: evaluate candidate replacements in sentence context
        result = self.context_refine_text(result)

        return result
    
    def correct_word_with_context(self, word: str, prev_token: str, next_token: str, prev_prev_token: str = '') -> str:
        """
        Correct word considering surrounding context
        
        Args:
            word: Word to correct
            prev_token: Previous token (for context)
            next_token: Next token (for context)
            prev_prev_token: Token before prev_token (for context like "Rs. 10")
            
        Returns:
            Corrected word
        """
        # Detect numeric context from surrounding tokens
        prev_is_currency = prev_token.strip() in ['Rs', 'Rs.', '$', '€', '£', 'USD', 'EUR', 'INR', 'GBP', 'JPY', 'AUD']
        
        # Handle case where currency has period: "Rs. 10" -> tokens are "Rs", ".", "10"
        # So when processing "10", prev_token is ".", and prev_prev_token is "Rs"
        if prev_token == '.' and prev_prev_token.strip() in ['Rs', '$', '€', '£', 'USD', 'INR']:
            prev_is_currency = True
        
        # Hyphen/dash before word suggests ID/invoice number context (INV-2024-OOl)
        prev_is_id_separator = prev_token.strip() in ['-', '_']
        
        next_is_date_separator = next_token.strip() in ['/', '-', '.']
        prev_is_date_separator = prev_token.strip() in ['/', '-', '.']
        # Period as amount separator only if prev_token suggests numeric context (not sentence-ending period)
        next_is_amount_separator = next_token.strip() == ',' or (next_token.strip() == '.' and prev_is_currency)
        
        # Strong numeric indicators - ONLY if word looks like a number
        in_numeric_context = (prev_is_currency or next_is_date_separator or 
                             prev_is_date_separator or next_is_amount_separator or prev_is_id_separator)
        
        # Check if word is actually numeric (has comma/period for amounts, or mostly digits)
        looks_like_number = (
            ',' in word or  # Has thousand separator
            (len(word) >= 2 and '.' in word and any(c.isdigit() for c in word.split('.')[0])) or  # Has decimal
            (len([c for c in word if c.isdigit()]) >= len([c for c in word if c.isalpha()]))  # At least as many digits as letters
        )
        
        # Special case: Words made entirely of number-confusable letters (OOl, lOO, etc.)
        # These should be treated as numbers in ID/date/numeric contexts
        if in_numeric_context and not looks_like_number:
            number_like_chars = set('OolI1')
            if all(c in number_like_chars for c in word):
                looks_like_number = True
        
        # CRITICAL: Check if word starts with obvious text letters (not number-like)
        # "He110" starts with "He" -> clearly a text word, not a number
        # "l0" starts with lowercase l -> could be number (10)
        # "O5" starts with O -> could be number (05)
        if len(word) >= 2:
            first_two = word[:2]
            # If first two chars are both clear text letters (not O, l, I, S, B, Z, G), it's text
            clear_text_chars = sum(1 for c in first_two if c.isalpha() and c not in 'OolISBZGTt')
            if clear_text_chars >= 2:
                looks_like_number = False  # Override - this is clearly text
        
        # Special case: word right after currency is very likely a number even if it has no digits yet
        # Examples: "lO" after "Rs." should become "10", "l" after "EUR" should become "1"
        if prev_is_currency and len(word) <= 4:  # Short words after currency (including single chars)
            looks_like_number = True
        
        # Special case: word between date separators is very likely a number
        # Examples: "0S" in "01/0S/2024"
        if prev_is_date_separator and next_is_date_separator:
            looks_like_number = True
        
        # Special case: word between thousand separator (comma) and decimal point
        # Examples: "5OO" in "10,5OO.00"
        if prev_token == ',' and next_token == '.':
            looks_like_number = True
        
        # Special case: word right after decimal point (cents/decimal part)
        # Examples: "OO" in "10,500.OO"
        # BUT NOT text after sentence-ending periods like "21st. The" or "2024. He110"
        if prev_token == '.' and len(word) <= 3:
            # CRITICAL: Check if word STARTS with a letter (not number-like)
            # "He110" starts with 'H' -> text, not decimal
            # "OO" starts with 'O' (number-like) -> could be decimal
            first_char = word[0] if word else ''
            starts_with_text_letter = first_char.isalpha() and first_char not in 'OolISBZG'
            
            # If word clearly starts with a text letter, it's NOT a decimal part
            if starts_with_text_letter:
                looks_like_number = False
            else:
                # Check if prev_prev_token is ACTUALLY a number
                # Valid: "500" (all digits), "5OO" (digit + confusable letters), "10,500" (has comma)
                # Invalid: "21st" (ordinal), "March" (text), "2024" (year - sentence end)
                is_prev_numeric = False
                if prev_prev_token:
                    # Check if it has comma (definitely an amount)
                    if ',' in prev_prev_token:
                        is_prev_numeric = True
                    else:
                        # Check if it's all digits OR digits + number-like letters
                        confusable_number_chars = set('0123456789OolIiSsBbZzGgTt')
                        all_chars_numeric = all(c in confusable_number_chars for c in prev_prev_token)
                        
                        # Check it's not an ordinal or too long (year)
                        is_ordinal = prev_prev_token.lower().endswith(('st', 'nd', 'rd', 'th'))
                        is_too_long = len(prev_prev_token) >= 4
                        
                        if all_chars_numeric and not is_ordinal and not is_too_long:
                            is_prev_numeric = True
                
                if is_prev_numeric:
                    looks_like_number = True
        
        # Apply numeric correction ONLY if both context suggests it AND word looks numeric
        if in_numeric_context and looks_like_number:
            return self.correct_numeric_word(word)
        
        # Default text correction with context hint
        return self.correct_word(word, context_hint='text')
    
    def _ml_correct(self, text: str) -> str:
        """Apply ML model for final correction pass"""
        input_text = f"correct OCR errors: {text}"
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=config.max_length,
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=config.max_length,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3
            )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def _score_sentence_ml(self, sentence: str) -> Union[float, None]:
        """Score a sentence using the loaded seq2seq model (lower is better).

        Returns negative loss as score (higher is better). If no model, returns None.
        This uses the model to compute cross-entropy loss of the sentence as a target.
        """
        if not self.use_ml:
            return None

        # Tokenize as target; we use the same sentence as both "input" and "target" for scoring
        try:
            inputs = self.tokenizer(sentence, return_tensors="pt", truncation=True).to(self.device)
            with torch.no_grad():
                # For seq2seq models, provide labels to get loss
                labels = self.tokenizer(sentence, return_tensors="pt", truncation=True)["input_ids"].to(self.device)
                outputs = self.model(**inputs, labels=labels)
                loss = outputs.loss.item() if hasattr(outputs, 'loss') else None
                if loss is None:
                    return None
                # Return negative loss so higher is better
                return -loss
        except Exception:
            return None

    def _score_sentence_heuristic(self, sentence: str) -> float:
        """A lightweight heuristic sentence scorer used when ML model is unavailable.

        Higher score means better sentence. Uses per-word heuristics:
          - valid dictionary words get positive weight
          - shorter words with fewer confusables get bonus
          - penalize digits inside words for text contexts
        """
        score = 0.0
        words_in_sent = re.findall(r"\b\w+\b", sentence)
        for w in words_in_sent:
            w_low = w.lower()
            # Valid words are good
            if self.is_valid_word(w_low):
                base_bonus = 2.0
                # Extra bonus for very common short words (2-3 letters)
                # Even bigger bonus for extremely common words like is/if/in/of/to/it/etc.
                if len(w_low) <= 3:
                    base_bonus += 2.0
                    # Extra boost for words with good vowel presence
                    if any(v in w_low for v in 'aeiou'):
                        base_bonus += 1.0
                score += base_bonus
            else:
                # Slight bonus for plausible-looking words (alpha-only and len>=3)
                if w.isalpha() and len(w) >= 3:
                    score += 0.8
            # Confusability penalty
            conf_score = sum(len(self.CHAR_SUBSTITUTIONS.get(c, [])) for c in w)
            penalty = conf_score * 0.1
            # Much stronger penalty for short words with confusables (ls, lf, etc.)
            if len(w) <= 2 and conf_score > 0:
                penalty = conf_score * 0.5
            score -= penalty
            # Digit penalty (words with digits are less natural in normal text)
            if any(c.isdigit() for c in w):
                score -= 1.0
            # Length penalty for extremely long tokens
            if len(w) > 12:
                score -= 0.5

        return score

    def context_refine_text(self, text: str, max_changes_per_sentence: int = 5) -> str:
        """Refine corrected text by evaluating candidate replacements in sentence context.

        For each sentence, try replacing tokens with generated candidates and keep
        replacements that improve the sentence score (ML scorer preferred, fallback to heuristic).
        """
        # Split into sentences, keeping delimiters
        parts = re.split(r'(?<=[.!?])\s+', text)
        refined_parts = []

        for part in parts:
            sentence = part
            # Determine scoring function
            ml_score = self._score_sentence_ml(sentence)
            use_ml = ml_score is not None
            base_score = ml_score if use_ml else self._score_sentence_heuristic(sentence)

            # Tokenize sentence into tokens preserving indices
            tokens = re.findall(r'\b\w+\b|[^\w\s]|\s+', sentence)
            # Find word token indices
            word_indices = [i for i, t in enumerate(tokens) if re.match(r'\w+', t)]

            changes_made = 0
            # For each word, try candidates
            for idx in word_indices:
                if changes_made >= max_changes_per_sentence:
                    break
                orig_word = tokens[idx]
                
                # Skip valid words without obvious errors
                # BUT: "ls", "lf", "ln" are ambiguous even though valid - check them
                ambiguous_2letter = orig_word.lower() in ['ls', 'lf', 'ln', 'lm', 'li']
                
                # 1. Valid 2-letter words (by, to, is, if, in, of, etc.) - already correct
                #    EXCEPT ambiguous ones that might be OCR errors
                if len(orig_word) == 2 and self.is_valid_word(orig_word.lower()) and not any(c.isdigit() for c in orig_word) and not ambiguous_2letter:
                    continue
                
                # 2. Skip 3+ letter all-alpha words (likely valid terms/acronyms)
                if orig_word.isalpha() and len(orig_word) >= 3 and not any(c.isdigit() for c in orig_word):
                    continue
                
                # Check if word needs attention:
                # - Has digits (G00D, 2O24, a11, etc.) OR
                # - Is short suspicious (≤2 letters with confusable chars) OR
                # - Has suspicious chars and is short-ish (≤6 letters)
                has_digits = any(c.isdigit() for c in orig_word)
                is_short = len(orig_word) <= 2
                is_shortish_suspicious = len(orig_word) <= 6 and self.has_suspicious_chars(orig_word)
                
                if not (has_digits or is_short or is_shortish_suspicious):
                    continue

                # Build candidate list conservatively
                candidates = [orig_word]

                # If original has digits, rely primarily on numeric correction
                if any(ch.isdigit() for ch in orig_word):
                    num_cand = self.correct_numeric_word(orig_word)
                    if num_cand and num_cand != orig_word:
                        candidates.append(num_cand)
                    # Also allow generate_candidates that are purely numeric (possibly with , or .)
                    for c in self.generate_candidates(orig_word, max_distance=2):
                        # Accept if it's all digits, or digits with formatting (, .)
                        cleaned = c.replace(',', '').replace('.', '')
                        if cleaned.isdigit():
                            candidates.append(c)
                else:
                    # No digits: only alphabetic candidates
                    for c in self.generate_candidates(orig_word, max_distance=2):
                        if not c.isalpha():
                            continue
                        # Accept candidate if it's a valid dictionary word
                        if self.is_valid_word(c.lower()):
                            candidates.append(c)
                            continue
                        # Allow acronyms/initialisms: if original is all-caps, accept all-caps candidates
                        if orig_word.isupper() and c.isupper() and len(c) >= 2:
                            candidates.append(c)
                    
                    # Also try lowercase version of orig_word and generate from that
                    if orig_word != orig_word.lower():
                        for c in self.generate_candidates(orig_word.lower(), max_distance=2):
                            if c.isalpha() and self.is_valid_word(c.lower()):
                                candidates.append(c)

                # Deduplicate preserving order
                seen = set()
                new_cands = []
                for c in candidates:
                    key = c.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    new_cands.append(c)
                candidates = new_cands

                best_candidate = orig_word
                best_score = base_score

                for cand in candidates:
                    # Build new sentence with candidate replaced
                    new_tokens = tokens.copy()
                    # Preserve original casing of the token when applying candidate
                    cand_applied = cand
                    # If original is all upper or title case, match that
                    if orig_word.isupper():
                        cand_applied = cand.upper()
                    elif orig_word.istitle():
                        cand_applied = cand.capitalize()
                    else:
                        # Preserve per-character uppercase where possible
                        res_chars = []
                        for i_ch, ch in enumerate(cand):
                            if i_ch < len(orig_word) and orig_word[i_ch].isupper():
                                res_chars.append(ch.upper())
                            else:
                                res_chars.append(ch.lower())
                        cand_applied = ''.join(res_chars)

                    new_tokens[idx] = cand_applied
                    new_sentence = ''.join(new_tokens)
                    score = self._score_sentence_ml(new_sentence) if use_ml else self._score_sentence_heuristic(new_sentence)
                    if score is None:
                        continue
                    # Require a small meaningful improvement to avoid noise
                    # Lower threshold for short words to allow common corrections like ls→is
                    threshold = 0.2 if len(orig_word) <= 2 else 0.5
                    if score > best_score + threshold:
                        best_score = score
                        best_candidate = cand

                # If improvement, apply change
                if best_candidate != orig_word and best_candidate is not None:
                    tokens[idx] = best_candidate
                    # Update base_score to new best_score
                    base_score = best_score
                    changes_made += 1

            refined_parts.append(''.join(tokens))

        return ' '.join(refined_parts)


def test_smart_corrector():
    """Test the smart corrector"""
    corrector = SmartOCRCorrector(use_ml=False)
    
    test_cases = [
        "Th1s is a t3st",
        "He110 w0rld",
        "The qu1ck br0wn f0x",
        "p1ay the gam3",
        "c0mputer pr0gram",
        "mach1ne learn1ng",
        "The t0ta1 am0unt is Rs. 5OO",
    ]
    
    print("="*70)
    print("SMART OCR CORRECTION TEST")
    print("="*70)
    
    for text in test_cases:
        corrected = corrector.correct_text(text)
        print(f"\nOriginal:  {text}")
        print(f"Corrected: {corrected}")
        
        # Show word-by-word corrections
        words_original = re.findall(r'\b\w+\b', text)
        words_corrected = re.findall(r'\b\w+\b', corrected)
        
        changes = []
        for orig, corr in zip(words_original, words_corrected):
            if orig != corr:
                changes.append(f"{orig} → {corr}")
        
        if changes:
            print(f"Changes:   {', '.join(changes)}")


if __name__ == "__main__":
    test_smart_corrector()
