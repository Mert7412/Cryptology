# EntropyLab — Random Number Generation and Randomness Testing

**SWE-409 Introduction to Cryptology — Project (Topic 14)**  
**Group 9:** Mert Çelebi (`B221202024`) & Murat Ali Alkan (`B221202003`)

---

## Overview

**EntropyLab** is a **100% pure-Python** cryptographic randomness engineering, statistical evaluation, and attack-demonstration suite built from scratch with zero compilation steps and zero external third-party runtime installations beyond Python's standard library and locally installed `cryptography`, `click`, and `rich`.

### Implemented Components

1. **12 Random Number Generators (`entropylab/generators/`)**
   - **3-Stage Physical CPU Timing Jitter TRNG Pipeline** (`time.perf_counter_ns()`):
     - `trng_jitter_raw` — Unconditioned raw nanosecond delta LSBs
     - `trng_jitter_vn` — Von Neumann pair-debiased jitter
     - `trng_jitter_cond` — NIST SP 800-90B SHA-256 conditioned jitter (2:1 compression)
   - **5 Cryptographically Secure PRNGs (CSPRNGs)**:
     - `csprng_os` — OS hardware-seeded CSPRNG (`os.urandom` / Linux ChaCha20 CRNG)
     - `csprng_hash_drbg` — NIST SP 800-90A Rev. 1 `Hash_DRBG` (SHA-256)
     - `csprng_hmac_drbg` — NIST SP 800-90A Rev. 1 `HMAC_DRBG` (SHA-256)
     - `csprng_ctr_drbg` — NIST SP 800-90A Rev. 1 `CTR_DRBG` (AES-256 + `Block_Cipher_df`)
     - `csprng_chacha20` — RFC 8439 ChaCha20 CSPRNG with 4 KiB forward-secrecy rekeying
   - **4 Non-Cryptographic & Flawed Controls**:
     - `prng_mt19937` — Mersenne Twister (MT19937)
     - `prng_xorshift32` — Marsaglia's 32-bit XorShift
     - `prng_lcg_randu` — Historically broken IBM RANDU LCG
     - `synth_biased` — Calibrated $P(1) = 0.51$ synthetic bias control

2. **Complete Statistical Randomness Engine (`entropylab/stats/`)**
   - **All 15 NIST SP 800-22 Rev. 1a Statistical Tests** implemented from scratch (including real-packed radix-2 + Bluestein chirp-$z$ FFT, bit-packed $\text{GF}(2)$ Berlekamp–Massey, $O(n)$ 148-template aperiodic matcher, Hamano–Kaneko overlapping template probabilities, and two-level §4.2 proportion & $P_T$ uniformity evaluation across 16 CPU cores).
   - **NIST SP 800-90B Health & Entropy Diagnostics**: Repetition Count Test (RCT), Adaptive Proportion Test (APT), Shannon entropy, MCV/Collision/Markov min-entropy, byte uniformity $\chi^2$, and lag-32 bit autocorrelation.

3. **Cryptographic Failure Demonstrations (`entropylab/crypto_demos/`)**
   - **ECDSA (NIST P-256)** private key extraction under nonce reuse and weak RANDU PRNG nonces, plus RFC 6979-style deterministic nonce mitigation.
   - **AES-256-CTR & AES-256-GCM** IV/nonce reuse attacks: keystream cancellation plaintext recovery and Joux's $\text{GF}(2^{128})$ "Forbidden Attack" extracting the exact GHASH key $H = E_K(0^{128})$ and forging a valid authentication tag verified by `cryptography.AESGCM`.
   - **MT19937 State Cloning**: Exact bit-level untempering of 624 outputs to predict future 256-bit AES keys and 96-bit IVs with 100% accuracy.

4. **CLI, Offline Web Dashboard & Academic Report**
   - Rich CLI (`python3 -m entropylab ...`)
   - Offline interactive dashboard (`python3 -m entropylab serve`)
   - Standalone LaTeX/PDF report (`report/main.tex` -> `report/main.pdf`) with auto-generated vector PDF figures and LaTeX tables.

---

## Quick Start

```bash
# 1. Run all 39 automated unit & integration tests
python3 -m unittest discover -s tests -v

# 2. List all 12 generators
python3 -m entropylab list

# 3. Run cryptographic key/nonce/IV failure demonstrations
python3 -m entropylab demo

# 4. Run throughput & NIST SP 800-90B benchmark
python3 -m entropylab benchmark

# 5. Test any generator or binary file on-demand
python3 -m entropylab test csprng_hash_drbg --bits 1048576 --streams 10

# 6. Reproduce the full 12-generator experimental study (100 streams x 2^20 bits)
python3 -m entropylab experiment --streams 100 --bits 1048576 --out results

# 7. Generate publication vector PDF figures & LaTeX tables
python3 -m entropylab figures --results results/experiment_results.json --report-dir report

# 8. Compile the academic PDF report
make report

# 9. Launch the offline interactive Web Dashboard (http://127.0.0.1:8080)
python3 -m entropylab serve --port 8080
```

---

## Project Layout

```text
├── entropylab/
│   ├── models.py               # Frozen typed dataclasses shared across all layers
│   ├── generators/             # 12 TRNG, CSPRNG, non-crypto, and control generators + registry
│   ├── stats/                  # Special math, all 15 NIST SP 800-22 tests, SP 800-90B, 2-level suite
│   ├── crypto_demos/           # ECDSA P-256, AES-CTR/GCM Forbidden Attack, MT19937 cloning
│   ├── reporting/              # 5-protocol experiment runner & pure-Python SVG->PDF / LaTeX exporter
│   ├── web/                    # Stdlib ThreadingHTTPServer API & offline HTML/CSS/JS dashboard
│   └── cli.py                  # Click + Rich CLI entrypoint
├── tests/                      # 39 automated unittest checks (NIST vectors, RFC 8439, API, attacks)
├── results/                    # Generated experimental data (experiment_results.json, summary.csv)
├── report/                     # Standalone SWE-409 Group 9 LaTeX report & compiled main.pdf
└── Makefile                    # Reproducible workflow targets
```
