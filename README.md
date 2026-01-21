# OCR Error Correction & Extraction Pipeline

A comprehensive 3-step pipeline for correcting OCR errors and extracting structured data from documents.

## 🎯 Features

### Step 1: Character-Level OCR Correction (`smart_corrector.py`)
- **85 confusion patterns** for common OCR errors (0↔O, 1↔l↔I, etc.)
- **Context-aware correction** - preserves numbers in currency, dates, amounts
- **Sentence-level refinement** - evaluates candidates in full sentence context
- **Dictionary-based validation** - 1.2M+ English words
- **100% data-driven** - no hardcoded word lists
- **91%+ accuracy** on comprehensive test suite

### Step 2: Grammar & Spell Correction (`grammar_corrector.py`)
- Supports **T5, BART, FLAN-T5** models for grammar correction
- **Entity preservation** - keeps numbers, dates, currency intact
- **Batch processing** for efficiency
- **Fallback mode** - rule-based correction if models unavailable
- Models supported:
  - `pszemraj/flan-t5-large-grammar-synthesis` (recommended)
  - `vennify/t5-base-grammar-correction`
  - `prithivida/grammar_error_correcter_v1`

### Step 3: Structured Text Extraction (`structured_extractor.py`)
- **Rule-based extraction** for dates, amounts, emails, phones
- **Invoice-specific parsing** - invoice #, dates, totals
- **LayoutLMv3 integration** (optional) - for image-based extraction
- **Multiple output formats** - JSON, text, structured dict
- Extracts:
  - Dates (multiple formats)
  - Currency amounts with symbols
  - Email addresses
  - Phone numbers
  - Invoice metadata

## 📦 Installation

### Basic Setup
```powershell
pip install torch transformers nltk pillow numpy
python -c "import nltk; nltk.download('words')"
```

### For Grammar Correction (Optional)
```powershell
pip install sentencepiece sacremoses
```

### For LayoutLM Support (Optional)
```powershell
pip install layoutparser[ocr] detectron2
```

## 🚀 Quick Start

### Option 1: Complete Pipeline
```python
from pipeline import OCRPipeline

# Initialize pipeline
pipeline = OCRPipeline(
    enable_character_correction=True,
    enable_grammar_correction=False,  # Set True to enable
    enable_structured_extraction=True
)

# Process text
text = "The t0ta1 am0unt ls Rs. lO,5OO.OO due 0n 0l/0S/2O24."
results = pipeline.process(text, extract_entities=True)

print(results['corrected'])
# Output: "The total amount is Rs. 10,500.00 due on 01/05/2024."

print(results['entities']['amounts'])
# Output: ['10,500.00']
```

### Option 2: Individual Steps

#### Step 1: Character Correction Only
```python
from smart_corrector import SmartOCRCorrector

corrector = SmartOCRCorrector()
corrected = corrector.correct_text("He110 w0rld! Th1s ls g00d.")
print(corrected)
# Output: "Hello world! This is good."
```

#### Step 2: Grammar Correction Only
```python
from grammar_corrector import GrammarCorrector

grammar = GrammarCorrector()
corrected = grammar.correct_grammar("This are good test of system")
print(corrected)
# Output: "This is a good test of the system"
```

#### Step 3: Structured Extraction Only
```python
from structured_extractor import StructuredExtractor

extractor = StructuredExtractor()
entities = extractor.extract_from_text("Invoice #INV-001 dated 01/05/2024 for Rs. 10,500.00")
print(entities)
# Output: {'dates': ['01/05/2024'], 'amounts': ['10,500.00'], ...}
```

### Command Line Usage
```powershell
# Process text directly
python pipeline.py "Your OCR text here"

# Or run test suite
python pipeline.py

# Individual step testing
python smart_corrector.py
python grammar_corrector.py
python structured_extractor.py
```

## 📊 Test Results

### Character Correction Performance
- **Accuracy**: 91% (56/61 checks passing)
- **Numbers**: 100% accurate (amounts, dates, decimals)
- **Short words**: `ls`→`is`, `lf`→`if`, `ln`→`in` ✓
- **Acronyms**: OCR, API, HTML, OCM preserved ✓
- **Mixed case**: Proper capitalization maintained ✓

### Supported Patterns
```
Numbers:  0↔O↔o, 1↔l↔I↔i, 5↔S, 8↔B, 2↔Z, 6↔G
Letters:  R↔K, C↔G, U↔V, rn↔m, cl↔d
Multi:    e1↔el, 1l↔ll, 0o↔oo, o0↔oo
Punct:    ,↔., :↔;, '↔`, etc.
```

## 🔧 Configuration

### Smart Corrector Options
```python
corrector = SmartOCRCorrector(
    model_name="t5-base",      # Optional ML model
    use_ml=False               # Enable ML refinement pass
)

# Context-aware correction
result = corrector.correct_text(
    text,
    use_ml=False               # ML pass (slower but better)
)
```

### Grammar Corrector Options
```python
grammar = GrammarCorrector(
    model_name="pszemraj/flan-t5-large-grammar-synthesis",
    use_gpu=True
)

# With entity preservation
corrected = grammar.correct_with_context_preservation(
    text,
    preserve_numbers=True,
    preserve_dates=True,
    preserve_currency=True
)
```

### Pipeline Options
```python
pipeline = OCRPipeline(
    enable_character_correction=True,
    enable_grammar_correction=False,  # Requires model download
    enable_structured_extraction=True,
    grammar_model="pszemraj/flan-t5-large-grammar-synthesis",
    use_gpu=False
)
```

## 📁 Project Structure
```
ocr_error_correction/
├── smart_corrector.py          # Step 1: Character correction
├── grammar_corrector.py        # Step 2: Grammar correction
├── structured_extractor.py     # Step 3: Entity extraction
├── pipeline.py                 # Complete integrated pipeline
├── ocr_confusion_db.py        # 85 OCR confusion patterns
├── config.py                   # Configuration settings
├── fix_smart.py               # Quick test script
├── test_comprehensive.py       # Test suite
└── README.md                   # This file
```

## 🎮 Usage Examples

### Example 1: Invoice Processing
```python
invoice_text = """
INVOICE #INV-2O24-OOl
Date: 0l/0S/2O24
T0tal Am0unt Due: Rs. l8,29O.OO
"""

pipeline = OCRPipeline()
results = pipeline.process(invoice_text, extract_invoice=True)

print(results['corrected'])
print(results['invoice_data'])
```

### Example 2: Document Correction
```python
doc = "The c0mpany rep0rted pr0fits 0f $l,234,567 1n Q4 2O23."

pipeline = OCRPipeline(enable_grammar_correction=True)
results = pipeline.process(doc)

print(results['corrected'])
# "The company reported profits of $1,234,567 in Q4 2023."
```

### Example 3: Batch Processing
```python
texts = [
    "The t0ta1 ls Rs. l0,000",
    "Date: 0l/0l/2024",
    "Em4il: test@doma1n.com"
]

for text in texts:
    corrected = corrector.correct_text(text)
    print(f"{text} → {corrected}")
```

## 🧪 Running Tests

### Full Test Suite
```powershell
python test_comprehensive.py
```

### Individual Component Tests
```powershell
# Character correction
python smart_corrector.py

# Grammar correction
python grammar_corrector.py

# Structured extraction
python structured_extractor.py

# Complete pipeline
python pipeline.py
```

## 🎯 Performance Tips

1. **For Speed**: Disable grammar correction and ML mode
   ```python
   pipeline = OCRPipeline(enable_grammar_correction=False)
   corrector = SmartOCRCorrector(use_ml=False)
   ```

2. **For Accuracy**: Enable all steps with GPU
   ```python
   pipeline = OCRPipeline(
       enable_grammar_correction=True,
       use_gpu=True
   )
   ```

3. **For Long Texts**: Use sentence-based correction
   ```python
   result = grammar.correct_sentences(long_text)
   ```

## 🔄 How It Works

### Processing Flow
```
Input OCR Text
    ↓
[Step 1] Character-Level Correction
    • Apply 85 confusion patterns
    • Dictionary validation
    • Context-aware numeric detection
    • Sentence-level refinement
    ↓
[Step 2] Grammar Correction (Optional)
    • T5/BART model inference
    • Entity preservation
    • Sentence reconstruction
    ↓
[Step 3] Structured Extraction
    • Regex pattern matching
    • Invoice field parsing
    • Entity extraction
    ↓
Output: {
    'corrected': corrected_text,
    'entities': {...},
    'invoice_data': {...}
}
```

### Context-Based Refinement
- Scores sentences using linguistic features
- Evaluates candidate replacements in context
- Keeps only improvements (threshold-based)
- Preserves acronyms (3+ letters, all-alpha)

## 🐛 Known Limitations

1. **Edge Cases** (9% failure rate):
   - Standalone years (2O24) without context
   - Words before sentence-ending periods (a11.)
   - Multiple changes in single sentence (limit: 5)

2. **Grammar Correction**:
   - Requires model download (~500MB)
   - May alter technical terms
   - Best for natural language text

3. **LayoutLM**:
   - Requires image input + bounding boxes
   - Needs fine-tuning for specific domains
   - Base model not pre-trained for extraction

## 🚧 Future Improvements

- [ ] Fine-tune T5 model on OCR-specific data
- [ ] Add support for more languages
- [ ] Improve acronym detection
- [ ] Add confidence scores
- [ ] Support for table extraction
- [ ] Multi-page document processing

## 📝 License

MIT License

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Additional confusion patterns
- Language support
- Model fine-tuning
- Test coverage
- Performance optimization

## 📧 Contact

For issues or questions, please check the test files for examples.

---

**Quick Start Command:**
```powershell
python pipeline.py "Your OCR text with err0rs here"
```

**Status:** ✅ All 3 steps implemented and tested
