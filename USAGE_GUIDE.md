# Running the Improved OCR Pipeline

## Quick Start

### Basic Usage (Invoice/Structured Documents)
```powershell
cd "c:\Users\dsanuth\gpt version\ocr_error_correction"
python pipeline.py "Your OCR text here..."
```

**Default behavior**:
- ✅ Character correction enabled (Step 1)
- ✅ Grammar correction enabled with OCR-safe mode (Step 2)
- ✅ Structured extraction enabled (Step 3)
- Detects structured documents and applies minimal grammar fixes
- Validates all corrections against OCR constraints

### Run Without Command-Line Argument
```powershell
python pipeline.py
```
Runs built-in test with invoice example.

## Configuration Options

### Disable Grammar Correction (Fastest, Most Conservative)
Edit `pipeline.py`, line ~250:
```python
pipeline = OCRPipeline(
    enable_character_correction=True,
    enable_grammar_correction=False,  # Disable Step 2
    enable_structured_extraction=True,
    use_gpu=False
)
```

### Disable OCR-Safe Mode (Allow More Creative Grammar Fixes)
Edit `pipeline.py`, line ~67:
```python
self.grammar_corrector = GrammarCorrector(
    model_name=grammar_model,
    use_gpu=use_gpu,
    ocr_safe=False  # Disable OCR validation
)
```

⚠️ **Warning**: Disabling OCR-safe mode may introduce hallucinations!

### Change Grammar Model (Less Creative)
```python
pipeline = OCRPipeline(
    enable_character_correction=True,
    enable_grammar_correction=True,
    enable_structured_extraction=True,
    grammar_model="vennify/t5-base-grammar-correction",  # Less creative
    use_gpu=False
)
```

**Model options**:
- `pszemraj/flan-t5-large-grammar-synthesis` (default, most capable)
- `vennify/t5-base-grammar-correction` (less creative, OCR-friendly)
- `prithivida/grammar_error_correcter_v1` (lightweight)

### Enable GPU (Faster)
```python
pipeline = OCRPipeline(
    enable_character_correction=True,
    enable_grammar_correction=True,
    enable_structured_extraction=True,
    use_gpu=True  # Enable CUDA if available
)
```

## Test Examples

### Example 1: Invoice (Structured Document)
```powershell
python pipeline.py "INVOICE #INV-2O24-OOl dated 0l/0S/2O24. T0tal am0unt payable ls Rs. l8,29O.OO. Payment due by 0l/06/2O24. C0ntact: inf0@c0mpany.c0m"
```

**Expected behavior**:
- Step 1: Fixes character errors
- Step 2: Detects structured text, applies minimal formatting only
- Step 3: Extracts dates, amounts, email

### Example 2: Normal Prose
```powershell
python pipeline.py "Th1s is a t3st 0f the 0CR c0rrect1on system. 1t w0rks we11 f0r n0rmal text with0ut t00 many numb3rs."
```

**Expected behavior**:
- Step 1: Fixes character errors
- Step 2: Applies full grammar correction (improves flow)
- Step 3: No entities to extract

### Example 3: Technical Documentation
```powershell
python pipeline.py "The syst3m supp0rts HTTP, HTTPS, FTP and SSH pr0t0c0ls. C0nfigure p0rt 8O80 f0r l0cal test1ng."
```

**Expected behavior**:
- Step 1: Fixes character errors, preserves technical terms
- Step 2: Fixes grammar while preserving protocol names and port numbers
- Step 3: May extract numbers/ports

## Understanding Output

### Output Sections

#### 1. Original Text
The raw OCR input you provided.

#### 2. After Step 1 (Character Correction)
Character-level fixes applied:
- `Th1s` → `This`
- `0ld` → `old`
- `l8,29O.OO` → `18,290.00`

#### 3. After Step 2 (Grammar Correction)
Grammar and spelling fixes:
- Sentence structure improved
- Punctuation normalized
- Spelling corrected

If OCR validation detects issues, you'll see:
```
⚠ OCR validation issues detected: ['Introduced forbidden characters: {...}']
  → Reverting: ...
```

#### 4. Final Corrected Text
The complete corrected output.

#### 5. Extracted Entities (if Step 3 enabled)
Structured data extracted:
- `DATES`: Date values found
- `AMOUNTS`: Numeric amounts
- `CURRENCY`: Currency amounts with symbols
- `EMAILS`: Email addresses
- `PHONES`: Phone numbers
- `NUMBERS`: Other numeric values

## Validation Messages

### Success Messages
```
✓ Loaded 83 character confusion patterns
✓ Loaded 1277452 valid English words
✓ Grammar correction model loaded successfully
OCR-safe mode: True
```

### Warning Messages
```
⚠ OCR validation issues detected: [...]
  → Reverting: Token count changed too much
```
Means grammar model made too many changes; reverted to Step 1 output.

```
⚠ OCR validation issues detected: ['Introduced forbidden characters: {'j', 'k'}']
  → Reverting: Introduced forbidden chars {'j', 'k'}
```
Means grammar model hallucinated characters; reverted to Step 1 output.

## Performance Notes

### Model Loading (First Run)
- Grammar model download: ~3GB, takes 2-10 minutes depending on connection
- LayoutLM model download: ~500MB, takes 1-3 minutes
- Models are cached in `~/.cache/huggingface/`

### Runtime Performance
**CPU Mode** (`use_gpu=False`):
- Step 1 (Character): ~0.5-2 seconds for typical document
- Step 2 (Grammar): ~5-15 seconds per sentence (model-based)
- Step 3 (Extraction): ~0.1-0.5 seconds (rule-based)

**GPU Mode** (`use_gpu=True`):
- Step 1: Same as CPU
- Step 2: ~1-3 seconds per sentence (5-10x faster)
- Step 3: ~0.1-0.5 seconds

## Troubleshooting

### "ImportError: No module named 'ocr_validator'"
**Solution**: Ensure `ocr_validator.py` is in the same directory as `grammar_corrector.py`.

### Grammar model too slow
**Solutions**:
1. Enable GPU: `use_gpu=True`
2. Use smaller model: `grammar_model="vennify/t5-base-grammar-correction"`
3. Disable grammar correction: `enable_grammar_correction=False`

### Too many corrections/over-correction
**Solutions**:
1. Disable context refinement in Step 1 (edit `smart_corrector.py`, comment out `context_refine_text()` call)
2. Use stricter validation (edit `grammar_corrector.py`, set `strict=True` in validator call)
3. Disable grammar correction for technical documents

### Not enough corrections
**Solutions**:
1. Disable OCR-safe mode: `ocr_safe=False`
2. Lower validation thresholds in `ocr_validator.py`
3. Use more aggressive grammar model

## Advanced: Programmatic Usage

```python
from pipeline import OCRPipeline

# Initialize pipeline
pipeline = OCRPipeline(
    enable_character_correction=True,
    enable_grammar_correction=True,
    enable_structured_extraction=True,
    use_gpu=False
)

# Process text
text = "Your 0CR text here..."
results = pipeline.process(text, extract_entities=True, extract_invoice=False)

# Access results
print("Original:", results['original'])
print("Corrected:", results['corrected'])
print("Entities:", results['entities'])

# Or use pretty-print version
pipeline.process_and_print(text, show_steps=True)
```

## Summary

The improved pipeline now includes:
✅ **OCR-aware validation** to prevent hallucinations
✅ **Stricter decoding** (temperature=0, no sampling)
✅ **Technical token protection** for lists and codes
✅ **Cleaned confusion database** (removed invalid mappings)
✅ **Smart structured document detection** (minimal grammar fixes for invoices)

Run with default settings for best results on most OCR documents!
