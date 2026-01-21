"""
Simple CLI for Smart OCR Correction
"""
import sys
from smart_corrector import SmartOCRCorrector

def main():
    if len(sys.argv) > 1:
        text = ' '.join(sys.argv[1:])
    else:
        print("Paste your OCR text:")
        text = input().strip()
    
    if not text:
        print("No input provided")
        return
    
    # Initialize smart corrector
    corrector = SmartOCRCorrector(use_ml=False)
    
    # Correct text
    print("\n" + "="*70)
    print("SMART OCR CORRECTION")
    print("="*70)
    print(f"\nOriginal:\n{text}")
    
    corrected = corrector.correct_text(text)
    
    print(f"\nCorrected:\n{corrected}")
    print("="*70)

if __name__ == "__main__":
    main()
