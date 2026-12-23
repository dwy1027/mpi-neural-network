# Datasets

The program expects headerless 32×32 bitmap files:

- `optdigits.tra` — 1934 training patterns
- `optdigits.cv` — 946 test patterns

Each pattern is 32 lines of 32 characters (`0` background, `1` ink) and a following label line with the digit 0–9.

These files are not committed. From the repository root run `make dataset`, which downloads the original UCI archives `optdigits-orig.tra.Z` and `optdigits-orig.cv.Z` and converts them.

Source: [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) (Alpaydin and Kaynak, 1998). The original 32×32 files include a NIST header that the converter removes.
