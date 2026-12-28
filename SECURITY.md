# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem. Email support@chatsorter.com with:

- what you found and where (file and line if you can)
- steps to reproduce
- the impact you expect

This is a one-person project, so replies and fixes can take time, but reports are taken seriously and you will be credited if you want to be.

Never include real API keys, customer data or credentials in a report. If you find a secret committed to this repository, report it the same way so it can be revoked.

## Scope

In scope: the code in this repository.

Out of scope: the hosted service at chatsorter.com and its infrastructure. Report problems with it to the same address, but please do not test against it without asking first.

## Things to know before deploying

- Memory is stored as unencrypted JSON and FAISS files under `BASE_DIR`.
- The engine has no authentication. Anything that can call it can read any company's or user's memories.
- Message text is passed to a local model through Ollama. Prompt injection through stored conversation text is possible, so treat model output as untrusted.
