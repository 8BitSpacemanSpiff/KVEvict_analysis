# experimental/ — off the standard LongBench G1 path

Archived after the G1 dataset switch to standard LongBench (docs/AMENDMENT_G1_longbench.md).
NOT imported or invoked by the LongBench G1 pipeline. Kept for provenance:

- `build_g1_questions.py` — custom quartile-evidence question builder (drafts)
- `question_validator.py` — evidence-span/approval manifest validator
- `g1_questions_v1.json` — custom expected-answer question manifest (all pending, unused)
- `build_g1_manifest.py` — custom held-out (wikipedia/arxiv) manifest builder

The eight-questions-per-document oracle aggregation and manual-approval workflow
were removed from the pipeline (decode_oracle now processes one LongBench example).
The g1 holdout capture used earlier remains only as historical results.
