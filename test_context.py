from grammar_corrector import GrammarCorrector

gc = GrammarCorrector()

# Test "resuit" with context
print("Testing context-aware correction:")
print("-" * 60)

# Get candidates for "resuit"
candidates = gc.find_candidates('resuit', max_distance=2.0, max_results=10, force_alternatives=True)
print(f"\nCandidates for 'resuit' (with alternatives):")
for word, dist in candidates:
    print(f"  {word:15} distance: {dist:.2f}")

# Test with context
test_cases = [
    ("resuit", "and the", "is not"),  # "the resuit is" -> should prefer "result"
    ("resuit", "OCR engine and the", "is not accurate"),
    ("systern", "The", "falled"),  # "The systern falled" -> should prefer "system"
    ("tht", "note", "many words"),  # "note tht many" -> should prefer "that"
]

print("\n" + "="*60)
print("Context-based correction:")
print("="*60)
for word, before, after in test_cases:
    corrected = gc.correct_word(word, before, after, strict=False)
    print(f"\nOriginal: '{word}'")
    print(f"Context:  '...{before} [{word}] {after}...'")
    print(f"Corrected: '{corrected}'")
    
    # Show top candidates with scores
    candidates = gc.find_candidates(word, max_distance=2.0, max_results=5)
    print(f"Candidates: {[f'{w}({d:.1f})' for w, d in candidates[:3]]}")
