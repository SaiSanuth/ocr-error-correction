from smart_corrector import SmartOCRCorrector

c = SmartOCRCorrector()
test_words = ['systern', 'rn', 'vvord', 'cloor', 'moming', 'waming']

print("Testing multi-character OCR pattern correction:")
print("-" * 60)
for word in test_words:
    corrected = c.correct_word_with_context(word, "", "")
    candidates = c.generate_candidates(word)
    valid_candidates = [cand for cand in candidates if c.is_valid_word(cand)]
    print(f"{word:15} -> {corrected:15} (valid: {valid_candidates[:5]})")
