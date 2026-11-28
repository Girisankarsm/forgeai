# Optimizer prompt contract

Version: 1.0  
Runtime: The current optimizer applies deterministic targeted patches
(`optimizer/patcher.py`); this file documents its patch contract and is not sent to a
model.

For each classified failure, propose only a change to the agent field that caused
that failure. Every patch must record:

- the failure case IDs it addresses;
- the exact field and replacement value;
- a rationale tied to the observed evidence.

Do not regenerate the full agent or change unrelated tools, retrieval settings, or
policies. Evaluate each candidate with the same judge and cases as its accepted
baseline. Keep a candidate only when it does not regress the score; otherwise restore
the exact prior agent definition. Stop after three iterations.
