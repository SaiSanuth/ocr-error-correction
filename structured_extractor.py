"""
Step 3: Structured Text Extraction
Uses LayoutLM-based models for document understanding and structured extraction
Supports: LayoutLMv3, DocFormer, Donut for extracting structured data from documents
"""
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    AutoProcessor,
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification,
)
from PIL import Image
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
import re
import json


class StructuredExtractor:
    """
    Structured text extraction using LayoutLM-based models
    Extracts entities like dates, amounts, invoice numbers, etc. from documents
    """
    
    def __init__(
        self,
        model_name: str = "microsoft/layoutlmv3-base",
        use_gpu: bool = True
    ):
        """
        Initialize structured extractor
        
        Args:
            model_name: Hugging Face model for structured extraction
                       Options:
                       - "microsoft/layoutlmv3-base" (recommended)
                       - "microsoft/layoutlmv3-large"
                       - "nielsr/layoutlmv2-finetuned-funsd"
                       - "naver-clova-ix/donut-base"
            use_gpu: Whether to use GPU acceleration
        """
        self.model_name = model_name
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        
        print(f"Loading Structured Extractor: {model_name}")
        print(f"Device: {self.device}")
        
        # Try to load the model (may not be available without proper setup)
        try:
            if "layoutlm" in model_name.lower():
                self.processor = LayoutLMv3Processor.from_pretrained(model_name, apply_ocr=False)
                self.model = LayoutLMv3ForTokenClassification.from_pretrained(model_name)
            else:
                self.processor = AutoProcessor.from_pretrained(model_name)
                self.model = AutoModelForTokenClassification.from_pretrained(model_name)
            
            self.model.to(self.device)
            self.model.eval()
            print("✓ Structured extraction model loaded successfully\n")
            self.model_available = True
        except Exception as e:
            print(f"⚠ Model not available (requires image input): {e}")
            print("Using rule-based extraction fallback...\n")
            self.model = None
            self.processor = None
            self.model_available = False
    
    def extract_from_text(
        self,
        text: str,
        extract_types: Optional[List[str]] = None
    ) -> Dict[str, List[str]]:
        """
        Extract structured entities from plain text using rule-based patterns
        
        Args:
            text: Input text
            extract_types: List of entity types to extract
                          Options: 'dates', 'amounts', 'currency', 'emails', 'phones', 'numbers'
                          If None, extracts all types
            
        Returns:
            Dictionary mapping entity types to lists of extracted values
        """
        if extract_types is None:
            extract_types = ['dates', 'amounts', 'currency', 'emails', 'phones', 'numbers']
        
        extracted = {}
        
        if 'dates' in extract_types:
            extracted['dates'] = self._extract_dates(text)
        
        if 'amounts' in extract_types or 'currency' in extract_types:
            amounts = self._extract_currency_amounts(text)
            if 'amounts' in extract_types:
                extracted['amounts'] = [a['amount'] for a in amounts]
            if 'currency' in extract_types:
                extracted['currency'] = amounts
        
        if 'emails' in extract_types:
            extracted['emails'] = self._extract_emails(text)
        
        if 'phones' in extract_types:
            extracted['phones'] = self._extract_phone_numbers(text)
        
        if 'numbers' in extract_types:
            extracted['numbers'] = self._extract_numbers(text)
        
        return extracted
    
    def _extract_dates(self, text: str) -> List[str]:
        """Extract date patterns from text"""
        patterns = [
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',  # DD/MM/YYYY, DD-MM-YY
            r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',    # YYYY-MM-DD
            r'\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4}\b',  # DD Month YYYY
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4}\b',  # Month DD, YYYY
        ]
        
        dates = []
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            dates.extend([m.group(0) for m in matches])
        
        return list(set(dates))  # Remove duplicates
    
    def _extract_currency_amounts(self, text: str) -> List[Dict[str, str]]:
        """Extract currency amounts with their symbols"""
        # Pattern for currency + amount
        pattern = r'(Rs\.?|USD|EUR|GBP|INR|JPY|AUD|\$|€|£|¥)\s*([\d,]+\.?\d*)'
        
        amounts = []
        for match in re.finditer(pattern, text):
            currency_symbol = match.group(1)
            amount_value = match.group(2)
            amounts.append({
                'currency': currency_symbol,
                'amount': amount_value,
                'full_text': match.group(0)
            })
        
        return amounts
    
    def _extract_emails(self, text: str) -> List[str]:
        """Extract email addresses"""
        pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        return re.findall(pattern, text)
    
    def _extract_phone_numbers(self, text: str) -> List[str]:
        """Extract phone numbers (various formats)"""
        patterns = [
            r'\+?\d{1,3}[-.\s]?\(?\d{1,4}\)?[-.\s]?\d{1,4}[-.\s]?\d{1,9}',  # International
            r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',  # US format
            r'\b\d{10}\b',  # 10-digit
        ]
        
        phones = []
        for pattern in patterns:
            phones.extend(re.findall(pattern, text))
        
        return list(set(phones))
    
    def _extract_numbers(self, text: str) -> List[str]:
        """Extract standalone numbers"""
        pattern = r'\b\d{3,}(?:,\d{3})*(?:\.\d+)?\b'
        return re.findall(pattern, text)
    
    def extract_invoice_data(self, text: str) -> Dict[str, Any]:
        """
        Extract common invoice fields from text
        
        Args:
            text: Invoice text
            
        Returns:
            Dictionary with extracted invoice fields
        """
        invoice_data = {
            'invoice_number': None,
            'invoice_date': None,
            'due_date': None,
            'total_amount': None,
            'currency': None,
            'vendor_info': {},
            'line_items': []
        }
        
        # Extract invoice number
        inv_patterns = [
            r'(?:Invoice|Bill|Receipt)\s*#?\s*:?\s*([A-Z0-9-]+)',
            r'(?:Inv\.|INV)\s*#?\s*:?\s*([A-Z0-9-]+)'
        ]
        for pattern in inv_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                invoice_data['invoice_number'] = match.group(1)
                break
        
        # Extract dates
        dates = self._extract_dates(text)
        
        # Try to identify invoice date and due date
        date_keywords = {
            'invoice_date': r'(?:Invoice|Bill|Receipt|Date)\s*:?\s*',
            'due_date': r'(?:Due|Payment)\s*Date\s*:?\s*'
        }
        
        for field, keyword_pattern in date_keywords.items():
            for date in dates:
                pattern = keyword_pattern + re.escape(date)
                if re.search(pattern, text, re.IGNORECASE):
                    invoice_data[field] = date
                    break
            
            # If not found with keyword, use first/last date as fallback
            if invoice_data[field] is None and dates:
                if field == 'invoice_date' and len(dates) > 0:
                    invoice_data[field] = dates[0]
                elif field == 'due_date' and len(dates) > 1:
                    invoice_data[field] = dates[-1]
        
        # Extract total amount
        total_patterns = [
            r'(?:Total|Amount\s+Due|Grand\s+Total)\s*:?\s*((?:Rs\.?|USD|EUR|\$|€|£)\s*[\d,]+\.?\d*)',
            r'(?:Total|Amount\s+Due)\s*:?\s*([\d,]+\.?\d+)'
        ]
        
        for pattern in total_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                amount_text = match.group(1)
                # Parse currency and amount
                currency_match = re.match(r'(Rs\.?|USD|EUR|GBP|\$|€|£)\s*([\d,]+\.?\d*)', amount_text)
                if currency_match:
                    invoice_data['currency'] = currency_match.group(1)
                    invoice_data['total_amount'] = currency_match.group(2)
                else:
                    invoice_data['total_amount'] = amount_text
                break
        
        return invoice_data
    
    def extract_with_model(
        self,
        image: Image.Image,
        words: List[str],
        boxes: List[List[int]]
    ) -> Dict[str, List[Dict]]:
        """
        Extract structured data using LayoutLM model (requires image + OCR results)
        
        Args:
            image: PIL Image of the document
            words: List of words from OCR
            boxes: List of bounding boxes [x0, y0, x1, y1] for each word
            
        Returns:
            Dictionary with extracted entities and their locations
        """
        if not self.model_available:
            print("⚠ Model-based extraction not available, use extract_from_text() instead")
            return {}
        
        # Prepare inputs for LayoutLM
        encoding = self.processor(
            image,
            words,
            boxes=boxes,
            return_tensors="pt",
            truncation=True,
            padding="max_length"
        ).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**encoding)
            predictions = outputs.logits.argmax(-1).squeeze().tolist()
        
        # Map predictions to labels
        # Note: This assumes the model has been fine-tuned on a labeled dataset
        # with entity types like: O, B-DATE, I-DATE, B-AMOUNT, I-AMOUNT, etc.
        
        entities = {}
        current_entity = None
        current_text = []
        
        for word, pred_id in zip(words, predictions):
            label = self.model.config.id2label.get(pred_id, "O")
            
            if label.startswith("B-"):  # Beginning of entity
                if current_entity:
                    entities.setdefault(current_entity, []).append(" ".join(current_text))
                current_entity = label[2:]
                current_text = [word]
            elif label.startswith("I-") and current_entity:  # Inside entity
                current_text.append(word)
            else:  # Outside entity
                if current_entity:
                    entities.setdefault(current_entity, []).append(" ".join(current_text))
                current_entity = None
                current_text = []
        
        # Add last entity if exists
        if current_entity:
            entities.setdefault(current_entity, []).append(" ".join(current_text))
        
        return entities
    
    def format_extraction_results(
        self,
        extracted_data: Dict[str, Any],
        output_format: str = "json"
    ) -> str:
        """
        Format extraction results for output
        
        Args:
            extracted_data: Dictionary of extracted data
            output_format: 'json', 'text', or 'structured'
            
        Returns:
            Formatted string
        """
        if output_format == "json":
            return json.dumps(extracted_data, indent=2)
        
        elif output_format == "text":
            lines = []
            for key, value in extracted_data.items():
                if isinstance(value, list):
                    lines.append(f"{key.upper()}: {', '.join(map(str, value))}")
                elif isinstance(value, dict):
                    lines.append(f"{key.upper()}:")
                    for subkey, subvalue in value.items():
                        lines.append(f"  {subkey}: {subvalue}")
                else:
                    lines.append(f"{key.upper()}: {value}")
            return "\n".join(lines)
        
        elif output_format == "structured":
            return extracted_data
        
        return str(extracted_data)


def test_structured_extractor():
    """Test the structured extractor"""
    print("="*80)
    print("STRUCTURED TEXT EXTRACTION TEST")
    print("="*80)
    print()
    
    extractor = StructuredExtractor()
    
    # Test text
    sample_text = """
    INVOICE #INV-2024-001
    
    Date: 01/05/2024
    Due Date: 01/06/2024
    
    Bill To:
    John Doe
    john.doe@email.com
    Phone: +1-555-123-4567
    
    Description                    Amount
    Professional Services          Rs. 10,500.00
    Consultation Fee               Rs. 5,000.00
    
    Subtotal:                      Rs. 15,500.00
    Tax (18%):                     Rs. 2,790.00
    Total Amount Due:              Rs. 18,290.00
    
    Payment Methods: Bank Transfer, Credit Card
    Account: 1234567890
    """
    
    print("Sample Invoice Text:\n")
    print(sample_text)
    print("\n" + "="*80)
    print("EXTRACTION RESULTS")
    print("="*80 + "\n")
    
    # Extract all entities
    print("1. Extract All Entities:\n")
    entities = extractor.extract_from_text(sample_text)
    for entity_type, values in entities.items():
        print(f"  {entity_type.upper()}: {values}")
    
    print("\n" + "-"*80 + "\n")
    
    # Extract invoice-specific data
    print("2. Extract Invoice Data:\n")
    invoice_data = extractor.extract_invoice_data(sample_text)
    formatted = extractor.format_extraction_results(invoice_data, output_format="text")
    print(formatted)
    
    print("\n" + "-"*80 + "\n")
    
    # JSON format
    print("3. JSON Format:\n")
    json_output = extractor.format_extraction_results(invoice_data, output_format="json")
    print(json_output)


if __name__ == "__main__":
    test_structured_extractor()
