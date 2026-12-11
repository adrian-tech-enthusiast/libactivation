# AGENTS.md: start here

This repository is `libactivation`, one of the owner's C libraries. Read `README.md`
first.

Five rules for every AI that works here:
1. Never commit to `main`.
2. Never work without a claimed issue.
3. Never write in another AI's working tree.
4. Never print or store a token.
5. While planning mode is on, change only documents.

## Build and test
The library is header-only. From the repository's root, `.github/build.sh` compiles
its test program into `bin/libactivation.app`; run it to test. CI does the same
(`.github/workflows/unit-tests.yml`).
