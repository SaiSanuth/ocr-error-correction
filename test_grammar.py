from grammar_corrector import GrammarCorrector

gc = GrammarCorrector()
test_words = ['sc4nned', 'resuit', 'Pleaze', 'tht', 'blurrd', 'systern', 'falled', 'conf4sed', 'rec0gnise']

print("Testing OCR-aware spell correction:")
print("-" * 60)
for word in test_words:
    corrected = gc.correct_word(word, strict=False)  # Try non-strict mode
    candidates = gc.find_candidates(word)
    print(f"{word:15} -> {corrected:15} (candidates: {candidates[:3]})")
