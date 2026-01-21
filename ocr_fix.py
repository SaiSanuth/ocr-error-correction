"""
Simple OCR Correction Tool
Usage: python ocr_fix.py "your text here"
"""
import sys
from step1_text_correction import OCRTextCorrector

def main():
    if len(sys.argv) > 1:
        text = ' '.join(sys.argv[1:])
    else:
        print("Paste your OCR text:")
        text = input().strip()
    
    if not text:
        print("No input provided")
        return
    
    # Initialize corrector (loads T5 model)
    print("\nLoading models...")
    corrector = OCRTextCorrector()
    
    # Apply corrections (rules only for speed)
    print("\n" + "="*70)
    print("CORRECTING OCR ERRORS")
    print("="*70)
    print(f"\nOriginal:\n{text}")
    
    corrected = corrector.correct(text, use_model=False)
    
    print(f"\nCorrected:\n{corrected}")
    print("="*70)

if __name__ == "__main__":
    main()
