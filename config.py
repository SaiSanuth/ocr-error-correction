"""
Configuration for OCR Correction Pipeline
Uses best models: T5 for text correction, BERT for grammar, LayoutLM for structure
"""
from dataclasses import dataclass
from typing import Optional

@dataclass
class PipelineConfig:
    """Configuration for OCR correction pipeline"""
    
    # Model Selection
    # Text Cleaning: Choose the best OCR correction model
    ocr_corrector_model: str = "google/flan-t5-base"  # Better than base T5
    alternative_correctors: list = None
    
    # Grammar/Spell Correction
    grammar_model: str = "textattack/roberta-base-CoLA"  # Grammar checker
    spell_model: str = "oliverguhr/spelling-correction-english-base"
    
    # Structured Extraction (for future)
    layout_model: str = "microsoft/layoutlmv3-base"
    
    # Processing settings
    max_length: int = 512
    batch_size: int = 8
    device: str = "cuda"  # or "cpu"
    
    # Correction confidence
    min_confidence: float = 0.5
    use_rule_based: bool = True  # Hybrid approach
    
    def __post_init__(self):
        """Initialize alternative models"""
        if self.alternative_correctors is None:
            self.alternative_correctors = [
                "pszemraj/flan-t5-large-grammar-synthesis",
                "prithivida/grammar_error_correcter_v1",
                "vennify/t5-base-grammar-correction"
            ]

# Global config
config = PipelineConfig()
