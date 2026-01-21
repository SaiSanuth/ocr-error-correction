"""
Comprehensive test suite for OCR correction
Tests various scenarios: numbers, dates, currencies, short words, acronyms, mixed text
"""
from smart_corrector import SmartOCRCorrector

def run_tests():
    corrector = SmartOCRCorrector(use_ml=False)
    
    test_cases = [
        # Test 1: Mixed numbers, dates, short words, acronyms
        {
            "input": "The t0ta1 am0unt payable ls Rs. lO,5OO.OO due 0n 0l/0S/2O24. He110 w0rld! OCR and OCM work. lf you need help ln this.",
            "expected_fixes": {
                "t0ta1": "total",
                "am0unt": "amount",
                "ls": "is",
                "lO,5OO.OO": "10,500.00",
                "0n": "on",
                "0l/0S/2O24": "01/05/2024",
                "He110": "Hello",
                "w0rld": "world",
                "OCR": "OCR",  # should stay
                "OCM": "OCM",  # should stay
                "lf": "if",
                "ln": "in"
            }
        },
        # Test 2: Currency amounts
        {
            "input": "Pay USD l,234.56 or EUR 5OO.OO or GBP l23.45 by March 3lst, 2O24.",
            "expected_fixes": {
                "l,234.56": "1,234.56",
                "5OO.OO": "500.00",
                "l23.45": "123.45",
                "3lst": "31st",
                "2O24": "2024"
            }
        },
        # Test 3: Common OCR errors in text
        {
            "input": "Th1s ls a t3st 0f the syst3m. lt w0rks we11 for c0rrecting err0rs.",
            "expected_fixes": {
                "Th1s": "This",
                "ls": "is",
                "t3st": "test",
                "0f": "of",
                "syst3m": "system",
                "lt": "It",
                "w0rks": "works",
                "we11": "well",
                "c0rrecting": "correcting",
                "err0rs": "errors"
            }
        },
        # Test 4: Technical terms and acronyms
        {
            "input": "API, SDK, HTML, CSS, JSON, XML are a11 techn0l0gy terms. OCR ls 0ptical Character Recogn1tion.",
            "expected_fixes": {
                "API": "API",  # should stay
                "SDK": "SDK",  # should stay
                "HTML": "HTML",  # should stay
                "CSS": "CSS",  # should stay
                "JSON": "JSON",  # should stay
                "XML": "XML",  # should stay
                "a11": "all",
                "techn0l0gy": "technology",
                "OCR": "OCR",  # should stay
                "ls": "is",
                "0ptical": "Optical",
                "Recogn1tion": "Recognition"
            }
        },
        # Test 5: Dates in various formats
        {
            "input": "Date: 0l/l5/2O24 or l5-0l-2O24 or 2O24.0l.l5",
            "expected_fixes": {
                "0l/l5/2O24": "01/15/2024",
                "l5-0l-2O24": "15-01-2024",
                "2O24.0l.l5": "2024.01.15"
            }
        },
        # Test 6: Mixed case and special patterns
        {
            "input": "He110 W0RLD! Th1s LS A TEST. lT'S G00D.",
            "expected_fixes": {
                "He110": "Hello",
                "W0RLD": "WORLD",
                "Th1s": "This",
                "LS": "IS",
                "lT'S": "IT'S",
                "G00D": "GOOD"
            }
        },
        # Test 7: Numbers that should stay as numbers
        {
            "input": "The ye4r 2O24 has 365 days. C0de: l234567890.",
            "expected_fixes": {
                "ye4r": "year",
                "2O24": "2024",
                "C0de": "Code",
                "l234567890": "1234567890"
            }
        },
        # Test 8: Short words in context
        {
            "input": "lt ls 0f great va1ue t0 us a11. 0n March lst we w1ll start.",
            "expected_fixes": {
                "lt": "It",
                "ls": "is",
                "0f": "of",
                "va1ue": "value",
                "t0": "to",
                "a11": "all",
                "0n": "on",
                "lst": "1st",
                "w1ll": "will"
            }
        }
    ]
    
    print("="*80)
    print("COMPREHENSIVE OCR CORRECTION TEST SUITE")
    print("="*80)
    print()
    
    total_tests = 0
    passed_tests = 0
    failed_tests = 0
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"TEST {i}")
        print(f"{'='*80}")
        
        input_text = test_case["input"]
        expected_fixes = test_case["expected_fixes"]
        
        print(f"\nInput:\n{input_text}")
        
        corrected = corrector.correct_text(input_text)
        print(f"\nCorrected:\n{corrected}")
        
        # Check each expected fix
        test_passed = True
        print(f"\nExpected Fixes:")
        for original, expected in expected_fixes.items():
            total_tests += 1
            # Check if correction happened correctly
            if original in input_text:
                # Find if expected replacement appears in corrected text
                # (case-insensitive check since case might vary)
                if expected.lower() in corrected.lower():
                    print(f"  ✓ {original} → {expected}")
                    passed_tests += 1
                else:
                    print(f"  ✗ {original} → {expected} (NOT FOUND)")
                    test_passed = False
                    failed_tests += 1
            else:
                print(f"  ⚠ {original} not in input")
        
        if test_passed:
            print(f"\n✓ TEST {i} PASSED")
        else:
            print(f"\n✗ TEST {i} FAILED")
    
    print(f"\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    print(f"Total checks: {total_tests}")
    print(f"Passed: {passed_tests} ({100*passed_tests//total_tests if total_tests > 0 else 0}%)")
    print(f"Failed: {failed_tests} ({100*failed_tests//total_tests if total_tests > 0 else 0}%)")
    print(f"{'='*80}")

if __name__ == "__main__":
    run_tests()
