# Sanitizers Nightly · gfx950

Run `2026-12-06T123506-47648047205` · commit `69c5f83820eb` · 2026-12-06 12:35:06 UTC

🟢 **Healthy** — 5/5 matched

Observed `warn` or `fail` verdicts may be expected positive-control outcomes. A matched row is healthy even when the verdict is fail. Baseline status is matched or unmatched.

| Recipe | Backend | Observed | Expected | Execution | Findings | Coverage | Baseline |
|---|---|---|---|---|--:|---|---|
| daily-waitcheck-gemm | waitcheck (static) | 🟡 warn | 🟡 warn | complete | 64 | — | **🟢 matched** |
| daily-consan-clean | consan (dynamic) | 🟢 pass | 🟢 pass | complete | 0 | 0/0, 2/2 | **🟢 matched** |
| daily-consan-racy | consan (dynamic) | 🔴 fail | 🔴 fail | complete | 1 | 0/0, 2/2 | **🟢 matched** |
| daily-fpsan-match | fpsan (digest) | 🟢 pass | 🟢 pass | complete | 0 | — | **🟢 matched** |
| daily-fpsan-mismatch | fpsan (digest) | 🔴 fail | 🔴 fail | complete | 1 | — | **🟢 matched** |

Three views below: **Nightly gate** (baseline-checked, the gate), **Workload survey** and **FpSan** (both observed only, non-gating).

## Nightly gate · Kernel details

<details><summary><b>daily-waitcheck-gemm</b> — 🟡 warn — **🟢 matched**</summary>

Observed 🟡 warn · expected 🟡 warn
Observation: waitcheck warn; 64 finding(s) (wait_hazard)
backend `rj_waitcheck` `2c406bcc3be3` · selection `top_dispatch_count` top-3 · 3 kernel(s) · execution complete

| Kernel | Dispatch | Observed sanitizer verdict | Findings | Code object | SHA-256 | Detail |
|---|--:|---|--:|---|---|---|
| `gemm_NT_M256_N4096_K1024` | 479 | 🟡 warn | 32 | `sol_126578.hsaco` | `57c5d8efa4` | — |
| `gemm_NT_M128_N4096_K1280` | 471 | 🟡 warn | 0 | `sol_175415.hsaco` | `57c5d8efa4` | same code object as gemm_NT_M256_N4096_K1024; scanned once |
| `gemm_TT_M64_N64_K1280` | 440 | 🟡 warn | 32 | `sol_137678.hsaco` | `aeb46fded1` | — |

| Sanitizer | Code | Severity | Count | Example |
|---|---|---|--:|---|
| waitcheck | `wait_hazard` | warning | 64 | sol_126578.hsaco:gfx950[0]:.text+0x293c: missing s_waitcnt lgkmcnt(14) before use of v20 |

</details>

<details><summary><b>daily-consan-clean</b> — 🟢 pass — **🟢 matched**</summary>

Observed 🟢 pass · expected 🟢 pass
Observation: consan pass; preflight pass
backend `—` · selection `top_dispatch_count` top-1 · 1 kernel(s) · execution complete

| Kernel | Dispatch | Observed sanitizer verdict | Findings | Code object | SHA-256 | Detail |
|---|--:|---|--:|---|---|---|
| `consan_lds_race` | 1 | 🟢 pass | 0 | `—` | `—` | — |

</details>

<details><summary><b>daily-consan-racy</b> — 🔴 fail — **🟢 matched**</summary>

Observed 🔴 fail · expected 🔴 fail
Observation: consan fail; 1 finding(s) (sampled_conflict); preflight pass
backend `—` · selection `top_dispatch_count` top-1 · 1 kernel(s) · execution complete

| Kernel | Dispatch | Observed sanitizer verdict | Findings | Code object | SHA-256 | Detail |
|---|--:|---|--:|---|---|---|
| `consan_lds_race_2wave` | 1 | 🔴 fail | 1 | `—` | `—` | — |

| Sanitizer | Code | Severity | Count | Example |
|---|---|---|--:|---|
| consan | `sampled_conflict` | race | 1 | [rocjitsu-dbi-hooks] ConSan conflict reader=107737542239936 first_index=4 second_index=15 first_kind=2 second_kind=1 first_owner=0 second_owner=1 epoch=0 gener… |

</details>

<details><summary><b>daily-fpsan-match</b> — 🟢 pass — **🟢 matched**</summary>

Observed 🟢 pass · expected 🟢 pass
Observation: fpsan pass
backend `—` · selection `top_dispatch_count` top-1 · 1 kernel(s) · execution complete

| Kernel pair | Observed | Reference digest | Candidate digest | Instrumented | Detail |
|---|---|---|---|---|---|
| `row_dot` | 🟢 pass | `53b41a29b1abfb54…` | `53b41a29b1abfb54…` | both | — |

</details>

<details><summary><b>daily-fpsan-mismatch</b> — 🔴 fail — **🟢 matched**</summary>

Observed 🔴 fail · expected 🔴 fail
Observation: fpsan fail; reason fpsan_digest_mismatch; 1 finding(s) (fpsan_digest_mismatch)
backend `—` · selection `top_dispatch_count` top-1 · 1 kernel(s) · execution complete

| Kernel pair | Observed | Reference digest | Candidate digest | Instrumented | Detail |
|---|---|---|---|---|---|
| `row_dot_no_accumulate` | 🔴 fail | `53b41a29b1abfb54…` | `b85f98818a3ebb61…` | both | fpsan_digest_mismatch |

| Sanitizer | Code | Severity | Count | Example |
|---|---|---|--:|---|
| fpsan | `fpsan_digest_mismatch` | error | 1 | reference and candidate kernels disagree under FpSan: reference digest 53b41a29b1abfb54... != candidate digest b85f98818a3ebb61... |

</details>

## Workload survey

How real GPU kernels behave under AMD's sanitizers — **waitcheck** (static `s_waitcnt` wait-count scan) and **ConSan** (dynamic data-race check); where both produced a report the kernel is shown under each, and a scan that was skipped or whose report is missing still appears, marked report missing with no verdict. **No expected-behavior comparison on this tab**; an `error` / `fail` / `warn` here is an observation of how the kernel behaved, not a gate result. Each case lists a copy-paste command to reproduce the run.

No workload-survey kernels in this run.

## FpSan

**FpSan** (reference/candidate digest check) runs a reference and a candidate Triton kernel under FpSan and compares the digests of their outputs; different digests mean the two kernels do not compute the same thing. Observed only, so a mismatch here does not change the nightly. Each case lists a copy-paste command to reproduce the run.

No FpSan kernel pairs in this run.

## History / trend

| Run | Commit | daily-waitcheck-gemm | daily-consan-clean | daily-consan-racy | daily-fpsan-match | daily-fpsan-mismatch | Gate |
|---|---|---|---|---|---|---|---|
| 2026-12-06T123506-47648047205 | `69c5f83820eb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-12-05T140756-47518503518 | `69c5f83820eb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-12-04T141007-47332587618 | `69c5f83820eb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-12-03T141621-47104831372 | `69c5f83820eb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-12-02T141522-46880184586 | `69c5f83820eb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-12-01T141642-46645290284 | `69c5f83820eb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-30T140959-46416925534 | `576ff2facfbb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-29T140807-46261170951 | `576ff2facfbb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-28T140805-46143604277 | `576ff2facfbb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-27T141051-45997223109 | `576ff2facfbb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-26T141037-45818045242 | `576ff2facfbb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-25T141207-45612229188 | `576ff2facfbb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-24T141145-45391949562 | `576ff2facfbb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-23T141045-45172679825 | `576ff2facfbb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-22T140831-45021191077 | `576ff2facfbb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-21T140903-44902868148 | `576ff2facfbb` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-20T141027-44734273195 | `235c008ed1b8` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-19T141105-44522211499 | `235c008ed1b8` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-18T141116-44302208942 | `0358da6206f4` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-17T141104-44081513061 | `0358da6206f4` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-16T141515-43865687459 | `3c43b4b2cba3` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-15T140813-43712753703 | `617996f1cb0e` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-14T140820-43593728804 | `617996f1cb0e` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-13T141111-43423647792 | `21d7befb8a84` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
| 2026-11-12T122151-43216269914 | `74a407513e6a` | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | 🔴 failed |
| 2026-11-11T122106-43018719581 | `ac11f84616a8` | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | 🔴 failed |
| 2026-11-10T122053-42814082346 | `ac11f84616a8` | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | 🔴 failed |
| 2026-11-09T122210-42615627016 | `ac11f84616a8` | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | 🔴 failed |
| 2026-11-08T121935-42479241147 | `ac11f84616a8` | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | Observed: ⚪ —<br>**🔴 report missing** | 🔴 failed |
| 2026-11-07T140920-42371579575 | `ac11f84616a8` | Observed: 🟡 warn<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | Observed: 🟢 pass<br>**🟢 matched** | Observed: 🔴 fail<br>**🟢 matched** | 🟢 healthy |
