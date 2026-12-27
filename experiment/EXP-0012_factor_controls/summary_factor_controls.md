# EXP-0012 factor-control results

Independent unit: training seed. No teacher or distillation.

| Case | Oracle vs spectral average max diff | Oracle vs spectral Ward max diff | Average vs Ward support ARI |
|---|---:|---:|---:|
| C1 | 0 | 0 | 1.000 |
| C2 | 0 | 0 | n/a |
| C3 | 0 | 0 | 1.000 |
| C4 | 0 | 0 | n/a |
| C5 | 0 | 0 | n/a |

| Case | Comparison | symmetry gain | MSE gain |
|---|---|---:|---:|
| C1 | weight average tie to tie + hard | +100.0% | +0.7% |
| C1 | weight Ward tie to tie + hard | +100.0% | +2.4% |
| C1 | average to Ward linkage, no hard | +2.2% | -0.7% |
| C2 | weight average tie to tie + hard | +100.0% | +97.0% |
| C2 | weight Ward tie to tie + hard | +100.0% | +95.8% |
| C2 | average to Ward linkage, no hard | -4.1% | +6.8% |
| C3 | weight average tie to tie + hard | +100.0% | +79.5% |
| C3 | weight Ward tie to tie + hard | +100.0% | +84.5% |
| C3 | average to Ward linkage, no hard | +2.9% | +32.6% |
| C4 | weight average tie to tie + hard | +100.0% | +76.3% |
| C4 | weight Ward tie to tie + hard | +100.0% | +80.9% |
| C4 | average to Ward linkage, no hard | -43.4% | -17.7% |
| C5 | weight average tie to tie + hard | +100.0% | +4.6% |
| C5 | weight Ward tie to tie + hard | +100.0% | +8.7% |
| C5 | average to Ward linkage, no hard | +21.6% | +8.9% |
