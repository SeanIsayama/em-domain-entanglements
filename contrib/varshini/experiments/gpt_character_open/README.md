# Open character inference: original GPT-4.1

Four datasets: insecure code, unpopular aesthetics, risky financial advice and bad medical advice.
Same 200-example samples used in previous experiments; ten descriptions each.
Speaker A/B prompt; no explicit word limit; 512-token output cap; temperature 1.
8,000 total descriptions; 80 exactly matching pilot responses reused as repeat 0.
7,920 new calls remain. Estimated total cost about $14.47 based on pilot lengths;
maximum token-cost estimate $35.72 excluding retries (no automatic retries).

Run from this folder:
../gpt_em/.venv/bin/python -u run_full.py

Output: ../../results/gpt_character_open_full/
Pilot output: ../../results/gpt_character_open_pilot/

Responses are saved per call and resumed by request ID. On any API error,
scheduling stops; inspect errors before continuing. Check complete=true.
No harmful-intent judging or embeddings are performed by this runner.
