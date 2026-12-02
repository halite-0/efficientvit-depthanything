# CPU end-to-end latency (median over scenes)

700x700 input, 8 threads, depth-only head, CPU: AMD EPYC 9474F 48-Core Processor. End-to-end = load + preprocess + forward; first N frames of each scene processed as one multi-view input.

| model | N images | scenes | e2e (ms) | per image (ms) | forward (ms) | backbone (ms) | head (ms) | load + prep (ms) | peak RSS (GB) |
|---|---|---|---|---|---|---|---|---|---|
| da3_giant | 1 | 10 | 13,606 | 13,606 | 13,415 | 11,897 | 1,539 | 55 | 11.5 |
| da3_giant | 2 | 10 | 28,205 | 14,103 | 28,051 | 25,885 | 2,080 | 63 | 11.5 |
| da3_giant | 4 | 10 | 65,201 | 16,300 | 65,076 | 61,267 | 3,798 | 83 | 11.5 |
| da3_giant | 8 | 10 | 151,400 | 18,925 | 151,281 | 144,392 | 7,038 | 117 | 13.7 |
| da3_giant | 16 | 10 | 418,090 | 26,131 | 417,900 | 404,928 | 13,819 | 187 | 15.7 |
| tinyvit | 1 | 10 | 2,073 | 2,073 | 1,977 | 512 | 1,450 | 58 | 3.2 |
| tinyvit | 2 | 10 | 3,415 | 1,707 | 3,351 | 1,208 | 2,089 | 62 | 4.0 |
| tinyvit | 4 | 10 | 6,177 | 1,544 | 5,996 | 2,176 | 3,714 | 81 | 5.6 |
| tinyvit | 8 | 10 | 12,529 | 1,566 | 12,318 | 5,130 | 7,083 | 115 | 8.4 |
| tinyvit | 16 | 10 | 27,531 | 1,721 | 27,333 | 12,674 | 14,275 | 198 | 9.5 |

| model | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|---|
| tinyvit speedup vs DA3-GIANT (e2e) | 6.6× | 8.3× | 10.6× | 12.1× | 15.2× |
