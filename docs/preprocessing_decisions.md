# Preprocessing Decisions Log

- **Random seed:** `42` (from `configs/config.yaml`), used for reproducible 80/10/10 article-level split.
- **Article-level split:** 852 train / 106 validation / 107 test articles (1065 total) with zero overlapping article IDs.
- **Tagset preservation:** Kept WIC's original 31 tags unchanged.
- **Punctuation tokens:** Kept `PUNC` tokens with their WIC tags so sentence boundaries and punctuation cues remain available.
- **Recovered malformed sentence-ending punctuation (`።` with 2 columns):** 1 line(s) recovered as `('።', 'PUNC')`.
- **Dropped lines with empty word or POS tag:** 31 line(s).
- **Dropped lines with unexpected column counts (not 3):** 15 line(s).
- **Dropped tokens outside `<doc>...</doc>`:** 0 line(s).
