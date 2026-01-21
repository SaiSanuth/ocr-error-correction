"""
Complete OCR Correction Pipeline
Integrates all three steps:
1. Character-level correction (smart_corrector.py)
2. Grammar/spell correction (grammar_corrector.py)  
3. Structured extraction (structured_extractor.py)
"""
from smart_corrector import SmartOCRCorrector
from grammar_corrector import GrammarCorrector
from structured_extractor import StructuredExtractor
import sys
from typing import Dict, Any, Optional
import json


class OCRPipeline:
    """
    Complete OCR correction and extraction pipeline
    Combines character correction, grammar correction, and structured extraction
    """
    
    def __init__(
        self,
        enable_character_correction: bool = True,
        enable_grammar_correction: bool = False,
        enable_structured_extraction: bool = True,
        grammar_model: str = "pszemraj/flan-t5-large-grammar-synthesis",
        use_gpu: bool = True
    ):
        """
        Initialize the complete OCR pipeline
        
        Args:
            enable_character_correction: Enable Step 1 (character-level correction)
            enable_grammar_correction: Enable Step 2 (grammar correction)
            enable_structured_extraction: Enable Step 3 (entity extraction)
            grammar_model: Model to use for grammar correction
            use_gpu: Use GPU acceleration if available
        """
        print("="*80)
        print("INITIALIZING OCR CORRECTION PIPELINE")
        print("="*80)
        print()
        
        self.step1_enabled = enable_character_correction
        self.step2_enabled = enable_grammar_correction
        self.step3_enabled = enable_structured_extraction
        
        # Step 1: Character-level correction
        if self.step1_enabled:
            print("Step 1: Loading Character-Level Corrector...")
            self.char_corrector = SmartOCRCorrector(use_ml=False)
        else:
            self.char_corrector = None
            print("Step 1: Character correction disabled")
        
        # Step 2: Grammar correction
        if self.step2_enabled:
            print("\nStep 2: Loading Grammar Corrector...")
            try:
                self.grammar_corrector = GrammarCorrector(
                    model_name=grammar_model,
                    ocr_safe=True
                )
            except Exception as e:
                print(f"⚠ Grammar corrector unavailable: {e}")
                self.grammar_corrector = None
                self.step2_enabled = False
        else:
            self.grammar_corrector = None
            print("\nStep 2: Grammar correction disabled")
        
        # Step 3: Structured extraction
        if self.step3_enabled:
            print("\nStep 3: Loading Structured Extractor...")
            self.extractor = StructuredExtractor(use_gpu=use_gpu)
        else:
            self.extractor = None
            print("\nStep 3: Structured extraction disabled")
        
        print("\n" + "="*80)
        print("PIPELINE READY")
        print("="*80)
        print()
    
    def process(
        self,
        text: str,
        extract_entities: bool = True,
        extract_invoice: bool = False,
        preserve_formatting: bool = True
    ) -> Dict[str, Any]:
        """
        Process text through the complete pipeline
        
        Args:
            text: Input OCR text
            extract_entities: Extract entities (dates, amounts, etc.)
            extract_invoice: Extract invoice-specific fields
            preserve_formatting: Preserve numbers/dates in grammar correction
            
        Returns:
            Dictionary with:
                - original: Original text
                - corrected: Final corrected text
                - step1_output: After character correction
                - step2_output: After grammar correction
                - entities: Extracted entities (if enabled)
                - invoice_data: Invoice data (if enabled)
        """
        results = {
            'original': text,
            'corrected': text,
            'step1_output': None,
            'step2_output': None,
            'entities': None,
            'invoice_data': None
        }
        
        current_text = text
        
        # Step 1: Character-level correction
        if self.step1_enabled and self.char_corrector:
            print("Running Step 1: Character-level correction...")
            current_text = self.char_corrector.correct_text(current_text)
            results['step1_output'] = current_text
            print("✓ Step 1 complete\n")
        
        # Step 2: Grammar correction
        if self.step2_enabled and self.grammar_corrector:
            print("Running Step 2: Grammar/spell correction...")
            if preserve_formatting:
                current_text = self.grammar_corrector.correct_with_context_preservation(
                    current_text,
                    preserve_numbers=True,
                    preserve_dates=True,
                    preserve_currency=True
                )
            else:
                current_text = self.grammar_corrector.correct_grammar(current_text)
            results['step2_output'] = current_text
            print("✓ Step 2 complete\n")
        
        results['corrected'] = current_text
        
        # Step 3: Structured extraction
        if self.step3_enabled and self.extractor:
            print("Running Step 3: Structured extraction...")
            
            if extract_entities:
                entities = self.extractor.extract_from_text(current_text)
                results['entities'] = entities
                print(f"✓ Extracted {sum(len(v) for v in entities.values())} entities")
            
            if extract_invoice:
                invoice_data = self.extractor.extract_invoice_data(current_text)
                results['invoice_data'] = invoice_data
                print("✓ Extracted invoice data")
            
            print()
        
        return results
    
    def process_and_print(
        self,
        text: str,
        show_steps: bool = True,
        extract_entities: bool = True,
        extract_invoice: bool = False
    ):
        """
        Process text and print results in a readable format
        
        Args:
            text: Input text
            show_steps: Show intermediate step outputs
            extract_entities: Extract entities
            extract_invoice: Extract invoice data
        """
        print("="*80)
        print("PROCESSING TEXT")
        print("="*80)
        print()
        
        results = self.process(
            text,
            extract_entities=extract_entities,
            extract_invoice=extract_invoice
        )
        
        print("="*80)
        print("RESULTS")
        print("="*80)
        print()
        
        print("ORIGINAL TEXT:")
        print("-" * 80)
        print(results['original'])
        print()
        
        if show_steps:
            if results['step1_output']:
                print("AFTER STEP 1 (Character Correction):")
                print("-" * 80)
                print(results['step1_output'])
                print()
            
            if results['step2_output']:
                print("AFTER STEP 2 (Grammar Correction):")
                print("-" * 80)
                print(results['step2_output'])
                print()
        
        print("FINAL CORRECTED TEXT:")
        print("-" * 80)
        print(results['corrected'])
        print()
        
        if results['entities']:
            print("EXTRACTED ENTITIES:")
            print("-" * 80)
            for entity_type, values in results['entities'].items():
                if values:
                    print(f"  {entity_type.upper()}: {values}")
            print()
        
        if results['invoice_data']:
            print("INVOICE DATA:")
            print("-" * 80)
            for key, value in results['invoice_data'].items():
                if value:
                    print(f"  {key.upper()}: {value}")
            print()
        
        print("="*80)
        
        return results


def main():
    """Main function for command-line usage"""
    if len(sys.argv) < 2:
        print("Usage: python pipeline.py \"<text to correct>\"")
        print("\nExample:")
        print('python pipeline.py "The t0ta1 am0unt ls Rs. lO,5OO.OO due 0n 0l/0S/2O24."')
        return
    
    input_text = sys.argv[1]
    
    # Initialize pipeline with grammar correction enabled (will download model if needed)
    pipeline = OCRPipeline(
        enable_character_correction=True,
        enable_grammar_correction=True,   # ENABLE grammar step for full pipeline
        enable_structured_extraction=True,
        use_gpu=True  # Force GPU usage if available
    )
    
    # Process and display results
    pipeline.process_and_print(
        input_text,
        show_steps=True,
        extract_entities=True,
        extract_invoice=False
    )


def test_pipeline():
    """Test the complete pipeline with sample data"""
    print("\n" + "="*80)
    print("TESTING COMPLETE OCR PIPELINE")
    print("="*80 + "\n")
    
    # Initialize pipeline
    pipeline = OCRPipeline(
        enable_character_correction=True,
        enable_grammar_correction=False,  # Disabled to avoid downloading large model
        enable_structured_extraction=True,
        use_gpu=False
    )
    
    # Test case 1: Invoice text
    test_text = """
INVOICE #INV-2O24-OOl

Date: 0l/0S/2O24
Due Date: 0l/06/2O24

B1ll T0:
J0hn D0e
j0hn.d0e@ema1l.c0m
Ph0ne: +l-SSS-l23-4S67

Descr1pt1on                    Am0unt
Pr0fessi0nal Serv1ces          Rs. lO,5OO.OO
C0nsultat1on Fee               Rs. S,OOO.OO

Subt0tal:                      Rs. lS,5OO.OO
Tax (l8%):                     Rs. 2,79O.OO
T0tal Am0unt Due:              Rs. l8,29O.OO

Payment Meth0ds: Bank Transfer, Cred1t Card
Acc0unt: l234S6789O
    """.strip()
    
    print("Test Case: Invoice with OCR Errors\n")
    
    results = pipeline.process_and_print(
        test_text,
        show_steps=True,
        extract_entities=True,
        extract_invoice=True
    )
    
    # Save results to file
    with open('pipeline_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n✓ Results saved to pipeline_results.json")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        test_pipeline()
