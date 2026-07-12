# New-VM G1 Capture Recovery Report

Date: 2026-07-12

- Recovered run: `/home/persistent/kvevict/KVEvict_capture_recovery/results/g1_longbench_capture/20260712T054705Z`
- Historical (canonical) run: `/home/persistent/kvevict/KVEvict_analysis/results/g1_longbench_capture/20260711T203258Z`
- Software deviation: torch 2.11.0 **cu130 -> cu128** (see docs/NEW_VM_STACK_DEVIATION.md)
- Historical `.safetensors` were git-ignored and lost; tensor comparison is by committed SHA-256 only.

## recovery_status = `bit_exact`

- documents: 32/32
- generated-token-IDs exact: 32/32
- context-token-hash exact: 32/32
- tensor SHA-256 bit-exact: 32/32
- hard-stop failures: 0

## Per-document table

| document_id | hist tensor sha | recovered tensor sha | hash exact? | gen IDs exact? | context IDs exact? | #generated | #decode_q |
|---|---|---|---|---|---|---:|---:|
| 2wikimqa_16k_0c15fb826a | 9dcdb12c8dd3 | 9dcdb12c8dd3 | yes | yes | yes | 8 | 7 |
| 2wikimqa_16k_0c8d9e5734 | 252c9da5a1ea | 252c9da5a1ea | yes | yes | yes | 64 | 63 |
| 2wikimqa_16k_1edc61803f | 9f68c97e18f7 | 9f68c97e18f7 | yes | yes | yes | 3 | 2 |
| 2wikimqa_4k_018c9c2d78 | 2b376623330f | 2b376623330f | yes | yes | yes | 64 | 63 |
| 2wikimqa_4k_059802de84 | a958ad2a066e | a958ad2a066e | yes | yes | yes | 64 | 63 |
| 2wikimqa_4k_0a64d88734 | 9e680f48eb5b | 9e680f48eb5b | yes | yes | yes | 64 | 63 |
| 2wikimqa_4k_0cf27c6814 | 0fa876d471cd | 0fa876d471cd | yes | yes | yes | 64 | 63 |
| hotpotqa_16k_0118217cf8 | 20db65ad4b3d | 20db65ad4b3d | yes | yes | yes | 64 | 63 |
| hotpotqa_16k_01aff89f9c | 38fbaac0eba8 | 38fbaac0eba8 | yes | yes | yes | 64 | 63 |
| hotpotqa_16k_02c6e6b95d | d2fd63b4c13a | d2fd63b4c13a | yes | yes | yes | 64 | 63 |
| hotpotqa_4k_1fd7df3ba2 | ed02e2d41fb5 | ed02e2d41fb5 | yes | yes | yes | 64 | 63 |
| hotpotqa_4k_3a75aba6bc | d9c120c194ea | d9c120c194ea | yes | yes | yes | 64 | 63 |
| hotpotqa_4k_4567b6935b | dd80565771c2 | dd80565771c2 | yes | yes | yes | 3 | 2 |
| hotpotqa_4k_4670f2a542 | e4b6aa795a49 | e4b6aa795a49 | yes | yes | yes | 64 | 63 |
| multifieldqa_en_16k_0da7747b16 | d3cf06817f23 | d3cf06817f23 | yes | yes | yes | 64 | 63 |
| multifieldqa_en_16k_25d54c0a14 | 514c14681928 | 514c14681928 | yes | yes | yes | 64 | 63 |
| multifieldqa_en_16k_2646315b41 | 5806cf467a76 | 5806cf467a76 | yes | yes | yes | 64 | 63 |
| multifieldqa_en_4k_048c123578 | bb14ee88cca6 | bb14ee88cca6 | yes | yes | yes | 64 | 63 |
| multifieldqa_en_4k_0e2b2bc815 | 530a810cf94d | 530a810cf94d | yes | yes | yes | 64 | 63 |
| multifieldqa_en_4k_101225d103 | 564c2668a832 | 564c2668a832 | yes | yes | yes | 46 | 45 |
| multifieldqa_en_4k_191c14b84f | 58c6c7a68ede | 58c6c7a68ede | yes | yes | yes | 64 | 63 |
| musique_16k_011cb0e253 | e102a7eb49bc | e102a7eb49bc | yes | yes | yes | 64 | 63 |
| musique_16k_0140a933ee | 1d22127d8cde | 1d22127d8cde | yes | yes | yes | 64 | 63 |
| narrativeqa_16k_00e523b3da | 72e17ad5086c | 72e17ad5086c | yes | yes | yes | 8 | 7 |
| narrativeqa_16k_0431126a12 | 9e5df11107ff | 9e5df11107ff | yes | yes | yes | 9 | 8 |
| narrativeqa_16k_04f150c4bf | 4f4f52f3f80b | 4f4f52f3f80b | yes | yes | yes | 3 | 2 |
| qasper_16k_c47ca982b6 | 18f9e0395e26 | 18f9e0395e26 | yes | yes | yes | 64 | 63 |
| qasper_16k_f27a64d129 | 396c3fd4139a | 396c3fd4139a | yes | yes | yes | 64 | 63 |
| qasper_4k_0012658ce2 | 0d5d42ba92ba | 0d5d42ba92ba | yes | yes | yes | 64 | 63 |
| qasper_4k_021d8b5371 | dae64a6180e0 | dae64a6180e0 | yes | yes | yes | 64 | 63 |
| qasper_4k_036bfbdbff | 4cfb4d97868c | 4cfb4d97868c | yes | yes | yes | 64 | 63 |
| qasper_4k_03ac54754b | 2bad78020d5a | 2bad78020d5a | yes | yes | yes | 64 | 63 |
