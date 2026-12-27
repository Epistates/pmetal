# Build a long-context retrieval prompt with less memory

Edit only `retrieval_prompt` in [inference_sweep.py](../../scripts/inference_sweep.py).
The function builds a synthetic table and asks a model to retrieve one row.
The probe builds the prompt locally without running an inference server.

From the repository root, use Python 3.11+ with the standard library.

```sh
python3 challenges/run.py retrieval-prompt
```

The score is the highest peak traced memory in bytes across individual calls.
Lower is better. Compare on the same Python version and machine. The fixtures
range from 1 to 16,384 rows and cover the first, middle and last positions.
They run in both orders to catch state carried between calls.

Try avoiding intermediate strings or containers. Preserve every byte of the
prompt, both seeded samples without replacement, the answer, the zero-based
index and the caller's random state. Keep all other sweep behavior intact.
Do not cache fixtures or move allocations outside the measured call.

Run `python3 -m unittest discover -s scripts -p test_inference_sweep.py` for the
owning script's tests. See the [contributor workflow](../README.md) for an
optional paired AptLLM comparison.
