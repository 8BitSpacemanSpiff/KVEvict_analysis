# E0 self-test report (partial, F1) — 20260711T145759Z

- Model: `meta-llama/Llama-3.1-8B-Instruct` (scientific target: True)
- Protocol: v1.3 (frozen=False)
- git: `e9debba6fbdb`  seq_len: 768
- **all_passed: True**

| Test | Result | Detail |
|------|--------|--------|
| E0-T1_shapes | ✅ PASS | `{"expected": [1, 8, 768, 128], "num_key_value_heads": 8, "head_dim": 128}` |
| E0-T2_position_ids | ✅ PASS | `{"first5": [0, 1, 2, 3, 4], "seq": 768}` |
| E0-T3_rope_reconstruction | ✅ PASS | `{"fp32_gate": {"max_abs_error": 1.9073486328125e-06, "mean_abs_error": 1.4873339848620048e-08, "min_mean_cosine": 1.0, "` |
| E0-T4_serialization | ✅ PASS | `{"tensor": "layer_02/head_00/pre_rope"}` |
| E0-T5_determinism | ✅ PASS | `{"labels_equal": true, "hash_equal": true, "converged": true}` |
| E0-T6_global_offset_cosine | ✅ PASS | `{"max_pairwise_cosine_diff": 3.4316064110306854e-06}` |
| E0-T7_global_offset_ari | ✅ PASS | `{"ari": 1.0}` |
| E0-T8_global_offset_ami | ✅ PASS | `{"ami_orig": 0.42070460070253757, "ami_offset": 0.42070460070253757, "ami_diff": 0.0}` |
| E0-T9_permutation | ✅ PASS | `{"geometry_changed": true, "multiset_preserved": true, "permutation_sha256": "e3a33fde3fb83e46", "reproducible": true}` |
| E0-T10_scaling | ✅ PASS | `{"geometry_changed": true, "positions_correct": true, "max_scaled_position": 1534, "max_position_embeddings": 131072}` |
| E0-T11_gqa_mapping | ✅ PASS | `{"num_attention_heads": 32, "num_key_value_heads": 8, "query_heads_per_kv": 4}` |

report_hash: `b5580012a985c8cbc51a1db7ef82dafb90b47d329809df9d901ae82ec53f9d40`
