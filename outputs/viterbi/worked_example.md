# Worked Viterbi example

Selection: First four-token WIC training sentence with every token in saved-model vocabulary, no leading punctuation, and sentence-final punctuation; gold labels are not used in decoding
Sentence: የሚበልጡ መራጮች ተመዝግበዋል ።
Token count: 4
Indices: [9406, 1548, 5252, 12277]; UNK: [False, False, False, False]

The CSV contains the complete π vector, the full A matrix, B values for each observation, every predecessor candidate at each recursion step, and every V/backpointer entry. Probabilities are the saved model's raw values; the decoder scores in log space.

Best joint log probability: -29.530923096537
Tags: ADJP N V PUNC
Final argmax: PUNC
Backtracking: PUNC ← V ← N ← ADJP

## V matrix (rows are positions, columns follow the saved tag inventory)

```text
[[-11.208997 -17.972749  -9.595564 -16.754497 -11.019343 -24.807474
  -15.606314 -18.191723 -17.158709 -17.763007 -10.282174 -15.804121
  -18.326446 -17.44701  -17.574017 -16.373726 -17.053798 -16.658046
  -22.830596 -15.25231  -16.591243 -14.570905 -15.187253 -18.722501
  -16.012629 -19.199151 -15.81249  -19.931368 -11.951247 -18.441548
   -9.9692  ]
 [-26.001519 -26.190986 -26.6726   -27.080908 -27.589459 -25.672854
  -27.144161 -31.134503 -18.51372  -25.65043  -26.350182 -26.550209
  -28.215956 -26.037328 -26.771379 -26.460747 -28.200504 -26.398948
  -29.233307 -26.153299 -27.729957 -27.560978 -27.78016  -27.849333
  -27.404275 -27.009512 -27.988261 -26.895716 -26.83126  -26.991852
  -26.931695]
 [-35.152919 -36.130344 -35.174149 -36.25941  -34.73927  -35.622758
  -34.960834 -38.885228 -35.300225 -35.319373 -35.165873 -35.139704
  -37.418464 -35.198795 -35.630319 -35.061253 -37.342669 -34.794424
  -38.220795 -35.600411 -37.43866  -35.269422 -36.642517 -35.588369
  -35.933242 -28.551227 -35.34053  -34.782506 -34.701097 -34.803663
  -34.865284]
 [-46.628042 -48.059821 -46.175778 -46.308126 -46.341417 -44.141078
  -46.210527 -51.801926 -47.143644 -46.696227 -46.119184 -46.552336
  -42.706408 -46.49273  -48.170585 -45.8275   -46.335732 -46.520266
  -51.825679 -46.214075 -46.144872 -46.917706 -47.573916 -29.530923
  -46.287203 -40.286082 -46.884104 -44.976841 -45.446583 -45.241182
  -45.281264]]
```

## Complete backpointer matrix (same column order; START has no predecessor)

```text
[['-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-'
  '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-' '-']
 ['VREL' 'VREL' 'VREL' 'ADV' 'ADV' 'VREL' 'VREL' 'ADJP' 'ADJP' 'ADJP'
  'VREL' 'VREL' 'VREL' 'VREL' 'VREL' 'VREL' 'ADV' 'NP' 'NP' 'VREL' 'VREL'
  'VREL' 'VREL' 'NP' 'VREL' 'VREL' 'NP' 'VREL' 'ADV' 'ADJP' 'NP']
 ['N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N'
  'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N' 'N']
 ['V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V'
  'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V' 'V']]
```

Complete parameter and recursion tables: `worked_example.csv`

## Chosen-path arithmetic

- `V_1(ADJP) = log(pi) + log(B) = -3.6397527887452483 + -5.9558115141048837 = -9.5955643028501321`
- `V_2(N) = V_1(ADJP) + logA + logB = -9.5955643028501321 + -0.36531445537213847 + -8.5528410164393271 = -18.513719774661595`
- `V_3(V) = V_2(N) + logA + logB = -18.513719774661595 + -2.4231422257123034 + -7.6143653193999796 = -28.551227319773879`
- `V_4(PUNC) = V_3(V) + logA + logB = -28.551227319773879 + -0.43001515402739815 + -0.54968062273617702 = -29.530923096537453`
