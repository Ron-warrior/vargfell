| config | experts | dense | PLE | vocab | .glint GB | .ple GB | total GB | expert read/token |
|---|---|---|---|---|---|---|---|---|
| current d16 | 8.5 b | 16 b | 8.5 b, rows all | all (248,320 ids) | 39.83 | 21.76 | **61.6** | 1.07 GB |
| C35 | 5.0 b | 16 b | 4.5 b, rows min1 | min1 (128,452 ids) | 25.22 | 10.09 | **35.31** | 0.629 GB |
| C29 (first candidate) | 4.0 b | 16 b | 3.5 b, rows min1 | min1 (128,452 ids) | 21.19 | 7.85 | **29.05** | 0.503 GB |
| C22 | 3.25 b | 8.5 b | 2.5 b, rows min1 | min2 (112,375 ids) | 16.03 | 5.62 | **21.64** | 0.409 GB |

- current d16: q8 experts, BF16 dense, q8 PLE, full vocab; parts {'experts': 34.23, 'dense': 3.57, 'router_norms': 0.04, 'embed+head': 1.08, 'mtp': 0.91}
- C35: experts mixed 4/5/6-bit (avg 4.5 code bits, g32 f16 scales), GPTQ; BF16 dense; PLE q4s, English-pruned rows; vocab 128k; parts {'experts': 20.13, 'dense': 3.57, 'router_norms': 0.04, 'embed+head': 0.56, 'mtp': 0.91}
- C29 (first candidate): experts mixed 3/4/5/6-bit (avg 3.5 code bits, g32), GPTQ; BF16 dense; PLE q3s English-pruned; vocab 128k; parts {'experts': 16.11, 'dense': 3.57, 'router_norms': 0.04, 'embed+head': 0.56, 'mtp': 0.91}
- C22: experts 3-bit g64 (+hot experts 4-bit within budget), dense q8 (unverified), PLE 2-bit g32, vocab 112k, MTP experts 4-bit; high risk; parts {'experts': 13.09, 'dense': 1.9, 'router_norms': 0.04, 'embed+head': 0.49, 'mtp': 0.51}
