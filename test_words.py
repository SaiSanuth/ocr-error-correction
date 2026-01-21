from smart_corrector import SmartOCRCorrector

c = SmartOCRCorrector()
test_words = ['sc4nned', 'resuit', 'Pleaze', 'tht', 'blurrd', 'systern', 'falled', 'conf4sed', 'rec0gnise']

print("Testing individual word correction:")
print("-" * 60)
for word in test_words:
    corrected = c.correct_word_with_context(word, "", "")
    print(f"{word:15} -> {corrected}")
