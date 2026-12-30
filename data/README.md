# Original UCI datasets

Both files are unmodified originals for ANN Assignment 3. They are provided
under the Creative Commons Attribution 4.0 International license
(https://creativecommons.org/licenses/by/4.0/). Downloaded from UCI.

## Bank Marketing — bank.csv

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

- Dataset page: https://archive.ics.uci.edu/dataset/222/bank+marketing
- Source archive: https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip
- This is only the required small sample from the archive, not bank-full.csv or bank-additional.
- 4,521 rows / 16 inputs plus target y; class counts: no=4,000, yes=521.
- SHA-256: dc8d576e9bda0f41ee891251bd84bab9a39ce576cba715aac08adc2374a01fde

## Cardiotocography — CTG.xls

Campos, D., & Bernardes, J. (2000). *Cardiotocography* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C51S4N

- Dataset page: https://archive.ics.uci.edu/dataset/193/cardiotocography
- Source file: https://archive.ics.uci.edu/ml/machine-learning-databases/00193/CTG.xls
- Data sheet: header row is row 2 (pandas header=1).
- 2,126 valid NSP labels: 1=1,655, 2=295, 3=176. Three trailing rows
  without an NSP label must not count as observations.
- The Data sheet has duplicate feature names; use the 21 transformed
  features in spreadsheet columns 11–31 (zero-based positions 10–30).
  The earlier AC/FM/UC/DL/DS/DP columns are raw counts.
- SHA-256: d6aa62e82625e59f9d5b05bc8fc52af9ea67bdf2a23f1faca8511d5618fcb421

These are raw source files; the teammate's cleaning, preprocessing,
feature selection and fixed outer partitioning must be integrated before
running official experiments. Bank duration and CTG CLASS must not be
included as model inputs. Inspect the CTG Raw Data sheet's recording IDs
for potential leakage. Do not use any test rows for tuning.
