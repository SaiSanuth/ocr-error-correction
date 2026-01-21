"""
Step 1: Text Cleaning / OCR Correction
Using FLAN-T5 and rule-based hybrid approach for maximum accuracy
"""
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import re
from typing import List, Union
from config import config


class OCRTextCorrector:
    """OCR Text Correction using T5 + rule-based hybrid"""
    
    def __init__(self, model_name: str = None, use_rules: bool = True):
        """
        Initialize OCR corrector
        
        Args:
            model_name: Hugging Face model name
            use_rules: Whether to apply rule-based corrections
        """
        self.model_name = model_name or config.ocr_corrector_model
        self.use_rules = use_rules
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        
        print(f"Loading OCR corrector: {self.model_name}")
        print(f"Device: {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        
        print("✓ OCR corrector loaded successfully")
    
    def apply_rules(self, text: str) -> str:
        """Apply rule-based OCR error corrections"""
        result = text
        
        # Fix common word patterns FIRST (most specific)
        word_fixes = {
            'Thls': 'This',
            'thls': 'this',
            'Th1s': 'This',
            'th1s': 'this',
            't0ta1': 'total',
            'am0unt': 'amount',
            'AGREEME NT': 'AGREEMENT',
            's1gned': 'signed',
            'betw een': 'between',
            'lnto': 'into',
            'dav': 'day',
            'PARTlES': 'PARTIES',
            'hereln': 'herein',
            'mentloned': 'mentioned',
            'descrlbed': 'described',
            'payab1e': 'payable',
        }
        
        for wrong, correct in word_fixes.items():
            result = re.sub(r'\b' + re.escape(wrong) + r'\b', correct, result)
        
        # Fix common small words
        result = re.sub(r'\bls\b', 'is', result)
        result = re.sub(r'\b0f\b', 'of', result)
        result = re.sub(r'\b0n\b', 'on', result)
        result = re.sub(r'\bt0\b', 'to', result)
        result = re.sub(r'\bf0r\b', 'for', result)
        result = re.sub(r'\bw1th\b', 'with', result)
        result = re.sub(r'\bfr0m\b', 'from', result)
        result = re.sub(r'\bw0rk\b', 'work', result)
        result = re.sub(r'\b1s\b', 'is', result)
        result = re.sub(r'\b1n\b', 'in', result)
        
        # Fix numbers: l and I -> 1, O -> 0
        result = re.sub(r'\bl([0-9])', r'1\1', result)
        result = re.sub(r'([0-9])l', r'\g<1>1', result)
        result = re.sub(r'\bI([0-9])', r'1\1', result)
        result = re.sub(r'([0-9])I', r'\g<1>1', result)
        result = re.sub(r'\bO([0-9])', r'0\1', result)
        result = re.sub(r'([0-9])O([0-9,.])', r'\g<1>0\2', result)
        result = re.sub(r'([0-9])O\b', r'\g<1>0', result)
        
        # Fix ordinals: 2lst -> 21st
        result = re.sub(r'(\d)lst\b', r'\1st', result)
        
        # Fix common patterns in amounts
        result = result.replace('.OO', '.00')
        result = result.replace(',OOO', ',000')
        result = result.replace(',5OO', ',500')
        result = result.replace('lO,', '10,')
        
        # Fix dates (0l/0S/2O24 -> 01/05/2024)
        result = re.sub(r'\b0l/', '01/', result)
        result = re.sub(r'/0S/', '/05/', result)
        result = re.sub(r'/2O(\d{2})\b', r'/20\1', result)
        result = re.sub(r'\b2O(\d{2})\b', r'20\1', result)
        
        return result
    
    def correct(self, text: Union[str, List[str]], use_model: bool = True) -> Union[str, List[str]]:
        """
        Correct OCR errors in text
        
        Args:
            text: Input text or list of texts
            use_model: Whether to use T5 model (False = rules only)
            
        Returns:
            Corrected text or list of texts
        """
        is_single = isinstance(text, str)
        texts = [text] if is_single else text
        
        # Step 1: Apply rule-based corrections
        if self.use_rules:
            texts = [self.apply_rules(t) for t in texts]
        
        # Step 2: Apply T5 model corrections
        if use_model:
            corrected = []
            for txt in texts:
                # Prepare input with task prefix
                input_text = f"correct OCR errors: {txt}"
                inputs = self.tokenizer(
                    input_text,
                    return_tensors="pt",
                    max_length=config.max_length,
                    truncation=True
                ).to(self.device)
                
                # Generate correction
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_length=config.max_length,
                        num_beams=4,
                        early_stopping=True,
                        no_repeat_ngram_size=3
                    )
                
                corrected_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                corrected.append(corrected_text)
            
            texts = corrected
        
        return texts[0] if is_single else texts
    
    def correct_batch(self, texts: List[str], use_model: bool = True) -> List[str]:
        """Correct multiple texts efficiently"""
        # Apply rules first
        if self.use_rules:
            texts = [self.apply_rules(t) for t in texts]
        
        if not use_model:
            return texts
        
        # Batch processing with T5
        inputs = [f"correct OCR errors: {t}" for t in texts]
        tokenized = self.tokenizer(
            inputs,
            return_tensors="pt",
            max_length=config.max_length,
            padding=True,
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **tokenized,
                max_length=config.max_length,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3
            )
        
        corrected = [self.tokenizer.decode(out, skip_special_tokens=True) for out in outputs]
        return corrected


def test_corrector():
    """Test the OCR corrector"""
    corrector = OCRTextCorrector()
    
    test_cases = [
        "The t0ta1 am0unt ls Rs. lO,5OO.OO",
        "Th1s 1s a test 0f 0CR err0rs",
        "Date: 0l/0S/2O24",
        "The AGREEME NT was s1gned 0n 2lst March"
    ]
    
    print("\n" + "="*70)
    print("OCR CORRECTION TEST - RULES ONLY")
    print("="*70)
    
    for text in test_cases:
        corrected = corrector.correct(text, use_model=False)
        print(f"\nOriginal:  {text}")
        print(f"Corrected: {corrected}")


if __name__ == "__main__":
    test_corrector()
