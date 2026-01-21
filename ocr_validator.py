"""
OCR-Context Validation Layer
Ensures grammar corrections don't introduce OCR-impossible changes
"""
import re
from typing import Set, Dict, List, Tuple


class OCRValidator:
    """
    Validates corrected text against OCR constraints
    Prevents hallucinations and ensures OCR-plausible corrections
    """
    
    def __init__(self):
        """Initialize OCR validator with character confusion rules"""
        # Define OCR-plausible character confusions (directional)
        # Format: confused_char -> possible_correct_chars
        self.ocr_confusion_map = {
            # Digit-letter confusions
            '0': ['O', 'o', 'Q', 'D'],
            '1': ['l', 'I', '|', 'i'],
            '2': ['Z', 'z'],
            '3': ['E', 'B'],
            '4': ['A'],
            '5': ['S', 's'],
            '6': ['G', 'b'],
            '7': ['T', 't'],
            '8': ['B'],
            '9': ['g', 'q'],
            # Letter-digit confusions (reverse)
            'O': ['0', 'Q', 'D'],
            'o': ['0', 'c'],
            'l': ['1', 'I', '|', 'i'],
            'I': ['1', 'l', '|'],
            'Z': ['2'],
            'z': ['2'],
            'S': ['5', 's'],
            's': ['5', 'S'],
            'B': ['8', '3'],
            'G': ['6'],
            # Common multi-char confusions
            'rn': ['m'],
            'm': ['rn'],
            'cl': ['d'],
            'd': ['cl'],
            'vv': ['w'],
            'w': ['vv'],
        }
        
        # Characters that should NEVER appear from nowhere in OCR correction
        # (These are not commonly confused in OCR)
        self.forbidden_introductions = {
            'j', 'k', 'x', 'q', 'J', 'K', 'X', 'Q',  # Rare confusions
        }
    
    def get_character_set(self, text: str, include_alpha_only: bool = False) -> Set[str]:
        """
        Extract set of characters from text
        
        Args:
            text: Input text
            include_alpha_only: Only include alphabetic characters
            
        Returns:
            Set of characters
        """
        if include_alpha_only:
            return set(c for c in text if c.isalpha())
        return set(text)
    
    def is_ocr_plausible_change(self, original_char: str, corrected_char: str) -> bool:
        """
        Check if character change is plausible for OCR
        
        Args:
            original_char: Original character from OCR
            corrected_char: Corrected character
            
        Returns:
            True if change is OCR-plausible
        """
        if original_char == corrected_char:
            return True
        
        # Check if correction is in allowed confusion set
        if original_char in self.ocr_confusion_map:
            return corrected_char in self.ocr_confusion_map[original_char]
        
        # Allow case changes
        if original_char.lower() == corrected_char.lower():
            return True
        
        # Allow common punctuation normalization
        if original_char in '.,;:!?' and corrected_char in '.,;:!?':
            return True
        
        return False
    
    def validate_correction(
        self,
        original_text: str,
        corrected_text: str,
        strict: bool = True
    ) -> Tuple[bool, List[str]]:
        """
        Validate that corrected text is OCR-plausible
        
        Args:
            original_text: Original OCR text
            corrected_text: Corrected text
            strict: Strict mode (reject any implausible changes)
            
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        
        # Check 1: New single characters should not appear from nowhere
        orig_chars = self.get_character_set(original_text, include_alpha_only=True)
        corr_chars = self.get_character_set(corrected_text, include_alpha_only=True)
        
        new_chars = corr_chars - orig_chars
        forbidden_new = new_chars & self.forbidden_introductions
        
        if forbidden_new:
            issues.append(f"Introduced forbidden characters: {forbidden_new}")
        
        # Check 2: Character inventory should not grow significantly
        if len(corr_chars) > len(orig_chars) + 3:
            issues.append(f"Too many new characters: {len(corr_chars) - len(orig_chars)} added")
        
        # Check 3: Technical tokens (like "l, I, 1") should be preserved
        # Find patterns like "X, Y, Z" in original
        list_patterns = re.findall(r'\b\w\s*,\s*\w(?:\s*,\s*\w)*', original_text)
        for pattern in list_patterns:
            # Check if similar pattern exists in corrected (allowing minor spacing changes)
            pattern_chars = set(c for c in pattern if c.isalnum())
            # Find corresponding section in corrected text
            corr_section = corrected_text[max(0, original_text.find(pattern)-10):
                                         min(len(corrected_text), original_text.find(pattern)+len(pattern)+10)]
            corr_section_chars = set(c for c in corr_section if c.isalnum())
            
            # Check if key characters are preserved
            missing_chars = pattern_chars - corr_section_chars
            if len(missing_chars) > len(pattern_chars) * 0.5:  # More than 50% changed
                issues.append(f"Technical list altered: '{pattern}' lost key chars {missing_chars}")
        
        # Check 4: Length should not change dramatically
        len_ratio = len(corrected_text) / max(len(original_text), 1)
        if len_ratio < 0.7 or len_ratio > 1.5:
            issues.append(f"Length change too dramatic: {len_ratio:.2f}x")
        
        # Determine validity
        if strict:
            is_valid = len(issues) == 0
        else:
            # In lenient mode, allow up to 2 minor issues
            is_valid = len(issues) <= 2
        
        return is_valid, issues
    
    def fix_hallucinations(
        self,
        original_text: str,
        corrected_text: str
    ) -> str:
        """
        Attempt to fix hallucinations by reverting problematic changes
        If correction introduces too many OCR-implausible changes, return original
        
        Args:
            original_text: Original OCR text (after character correction)
            corrected_text: Corrected text with potential hallucinations
            
        Returns:
            Fixed corrected text (or original if unfixable)
        """
        # Strategy: If grammar model made OCR-implausible changes, revert to original
        
        # Check if corrected text is dramatically different in structure
        orig_tokens = re.findall(r'\b\w+\b|\W+', original_text)
        corr_tokens = re.findall(r'\b\w+\b|\W+', corrected_text)
        
        # If token count changed by more than 20%, correction is too aggressive
        token_ratio = len(corr_tokens) / max(len(orig_tokens), 1)
        if token_ratio < 0.8 or token_ratio > 1.2:
            print("  → Reverting: Token count changed too much")
            return original_text
        
        # Check character set changes
        orig_chars = self.get_character_set(original_text, include_alpha_only=True)
        corr_chars = self.get_character_set(corrected_text, include_alpha_only=True)
        
        new_chars = corr_chars - orig_chars
        forbidden = new_chars & self.forbidden_introductions
        
        if forbidden:
            print(f"  → Reverting: Introduced forbidden chars {forbidden}")
            return original_text
        
        # If we get here, correction seems OK but may have minor issues
        # For now, return corrected text (could add more sophisticated fixes)
        return corrected_text
    
    def protect_technical_tokens(self, text: str) -> Tuple[str, Dict[str, str]]:
        """
        Wrap technical tokens (lists, codes, etc.) with protection markers
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (protected_text, mapping_of_placeholders_to_originals)
        """
        protected_text = text
        protection_map = {}
        
        # Protect single-char lists like "l, I, 1 and O, 0"
        pattern = r'\b([a-zA-Z0-9])\s*,\s*([a-zA-Z0-9])\s*(?:,\s*([a-zA-Z0-9]))*(?:\s+and\s+([a-zA-Z0-9])\s*,\s*([a-zA-Z0-9]))?'
        matches = list(re.finditer(pattern, text))
        
        for i, match in enumerate(matches):
            placeholder = f"__TECHLIST{i}__"
            protection_map[placeholder] = match.group(0)
            protected_text = protected_text.replace(match.group(0), placeholder, 1)
        
        # Protect code-like tokens (uppercase with numbers/hyphens)
        code_pattern = r'\b[A-Z]{2,}[-_]?[0-9]+[-_]?[0-9]*\b'
        matches = list(re.finditer(code_pattern, protected_text))
        
        for i, match in enumerate(matches):
            if match.group(0) not in protection_map.values():  # Don't double-protect
                placeholder = f"__CODE{i}__"
                protection_map[placeholder] = match.group(0)
                protected_text = protected_text.replace(match.group(0), placeholder, 1)
        
        return protected_text, protection_map
    
    def restore_protected_tokens(self, text: str, protection_map: Dict[str, str]) -> str:
        """
        Restore protected tokens from placeholders
        Handles cases where model altered/tokenized the placeholder
        
        Args:
            text: Text with placeholders
            protection_map: Mapping of placeholders to original tokens
            
        Returns:
            Text with restored tokens
        """
        restored = text
        for placeholder, original in protection_map.items():
            # Try exact match first
            if placeholder in restored:
                restored = restored.replace(placeholder, original)
            else:
                # Model may have altered the placeholder - try fuzzy matching
                # Look for patterns like __TECHLIST__, __TECHNOLOGY__, etc.
                import difflib
                
                # Extract base pattern (e.g., TECHLIST from __TECHLIST0__)
                base = placeholder.strip('_').rstrip('0123456789')
                
                # Find similar tokens in the text
                words = restored.split()
                for i, word in enumerate(words):
                    # Check if word contains the base pattern or vice versa
                    if base.lower() in word.lower() or word.lower() in base.lower():
                        # Check surrounding context - model may have replaced placeholder
                        # with multiple words
                        context_start = max(0, i-2)
                        context_end = min(len(words), i+3)
                        context = ' '.join(words[context_start:context_end])
                        
                        # Replace the suspicious segment with original
                        restored = restored.replace(word, original, 1)
                        break
        
        return restored


def test_validator():
    """Test the OCR validator"""
    validator = OCRValidator()
    
    print("="*80)
    print("OCR VALIDATOR TEST")
    print("="*80)
    print()
    
    # Test case 1: Good correction
    original = "Th1s is a t3st 0f OCR"
    corrected = "This is a test of OCR"
    is_valid, issues = validator.validate_correction(original, corrected)
    print(f"Test 1: Good correction")
    print(f"  Original:  {original}")
    print(f"  Corrected: {corrected}")
    print(f"  Valid: {is_valid}, Issues: {issues}")
    print()
    
    # Test case 2: Hallucination (introducing j, k)
    original = "like l, I, 1 and O, 0"
    corrected = "like i, j, k and O, 0"
    is_valid, issues = validator.validate_correction(original, corrected)
    print(f"Test 2: Hallucination")
    print(f"  Original:  {original}")
    print(f"  Corrected: {corrected}")
    print(f"  Valid: {is_valid}, Issues: {issues}")
    print()
    
    # Test case 3: Protected tokens
    text = "Characters like l, I, 1 and O, 0 are confused"
    protected, mapping = validator.protect_technical_tokens(text)
    print(f"Test 3: Token protection")
    print(f"  Original:  {text}")
    print(f"  Protected: {protected}")
    print(f"  Mapping:   {mapping}")
    restored = validator.restore_protected_tokens(protected, mapping)
    print(f"  Restored:  {restored}")
    print()


if __name__ == "__main__":
    test_validator()
