"""
Refined OCR Character Confusion Database
Reduces hallucinations by removing aggressive mappings like R -> K.
"""

# Most common and reliable OCR errors
SINGLE_CHAR_SUBSTITUTIONS = {
    # Number/Letter confusions
    '0': ['o', 'O'],
    'O': ['0', 'o'],
    'o': ['0', 'O'],
    '1': ['l', 'I', 'i', '|'],
    'l': ['1', 'I', 'i', '|'],
    'I': ['1', 'l', 'i', '|'],
    'i': ['1', 'l', 'I'],
    '5': ['S', 's'],
    'S': ['5', 's'],
    's': ['5', 'S'],
    '8': ['B'],
    'B': ['8'],
    '6': ['G', 'g'],
    'G': ['6', 'g'],
    'g': ['6', 'G', '9'],
    '2': ['Z', 'z'],
    'Z': ['2', 'z'],
    'z': ['2', 'Z'],
    '3': ['E', 'e'], # Fixes "syst3m"
    'E': ['3', 'e'],
    'e': ['3', 'E', 'c'],
    '4': ['a', 'A'], # Fixes "sc4nned"
    'A': ['4'],
    'a': ['4'],
    '7': ['T', 't'],
    '9': ['g', 'q'],
    
    # Structural similarities
    'c': ['e', 'o'],
    'd': ['cl', 'ol', 'b'],
    'h': ['li', 'n', 'b'],
    'm': ['rn', 'nn'],
    'n': ['h', 'ri', 'u'],
    'u': ['v', 'n'],
    'v': ['u', 'y'],
    'w': ['vv'],
}

MULTI_CHAR_SUBSTITUTIONS = {
    'rn': ['m'],
    'cl': ['d'],
    'vv': ['w'],
    'li': ['h'],
    'ri': ['n'],
    'e1': ['el'],
    '1l': ['ll'],
    '0o': ['oo'],
}

def get_all_substitutions():
    return {**SINGLE_CHAR_SUBSTITUTIONS, **MULTI_CHAR_SUBSTITUTIONS}