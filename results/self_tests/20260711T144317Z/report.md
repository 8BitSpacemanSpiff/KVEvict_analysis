# E0 self-test report (partial, F1) — 20260711T144317Z

- Model: `HuggingFaceTB/SmolLM2-135M-Instruct` (scientific target: False)
- Protocol: v1.3 (frozen=False)
- git: `c2ef74b408b6`  seq_len: 768
- **all_passed: True**

| Test | Result | Detail |
|------|--------|--------|
| E0-T1_shapes | ✅ PASS | `{"expected": [1, 3, 768, 64], "num_key_value_heads": 3, "head_dim": 64}` |
| E0-T2_position_ids | ✅ PASS | `{"first5": [0, 1, 2, 3, 4], "seq": 768}` |
| E0-T3_rope_reconstruction | ✅ PASS | `{"fp32_gate": {"max_abs_error": 9.5367431640625e-07, "mean_abs_error": 1.590445967517932e-08, "min_mean_cosine": 1.0, "k` |
| E0-T4_serialization | ✅ PASS | `{"tensor": "layer_02/head_00/pre_rope"}` |
| E0-T5_determinism | ✅ PASS | `{"labels_equal": true, "hash_equal": true, "converged": true}` |
| E0-T6_global_offset_cosine | ✅ PASS | `{"max_pairwise_cosine_diff": 2.5404967506359455e-06}` |
| E0-T7_global_offset_ari | ✅ PASS | `{"ari": 1.0}` |
| E0-T8_global_offset_ami | ✅ PASS | `{"ami_orig": 0.6871137560201478, "ami_offset": 0.6871137560201478, "ami_diff": 0.0}` |
| E0-T11_gqa_mapping | ✅ PASS | `{"num_attention_heads": 9, "num_key_value_heads": 3, "query_heads_per_kv": 3}` |

report_hash: `e8d05c45964c936edff6a0eead133347fac0e279e35c520ca770d38613fbe64e`
