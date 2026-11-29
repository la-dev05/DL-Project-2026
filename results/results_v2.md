# v2 evaluation (test persons only)

| test set | run | n | mIoU | IoU sclera | IoU iris | IoU pupil | mean BF | iris centre err (r) |
|---|---|---|---|---|---|---|---|---|
| mobius_full | b_unet | 381 | 0.819 | 0.847 | 0.797 | 0.657 | 0.462 | 0.030 |
| mobius_full | b_ritnet | 381 | 0.808 | 0.829 | 0.785 | 0.647 | 0.433 | 0.035 |
| mobius_full | b_segformer | 381 | 0.816 | 0.846 | 0.799 | 0.644 | 0.457 | 0.029 |
| mobius_full | o_base | 381 | 0.814 | 0.846 | 0.800 | 0.638 | 0.464 | 0.030 |
| mobius_full | o_sim | 381 | 0.827 | 0.848 | 0.806 | 0.680 | 0.469 | 0.031 |
| mobius_full | o_full | 381 | 0.822 | 0.850 | 0.803 | 0.660 | 0.459 | 0.030 |
| mobius_full | b_segformer_recipe | 381 | 0.825 | 0.850 | 0.805 | 0.669 | 0.463 | 0.031 |
| mobius_zoom30 | b_unet | 381 | 0.537 | 0.575 | 0.540 | 0.280 | 0.147 | 0.096 |
| mobius_zoom30 | b_ritnet | 381 | 0.474 | 0.527 | 0.449 | 0.214 | 0.125 | 0.159 |
| mobius_zoom30 | b_segformer | 381 | 0.679 | 0.718 | 0.665 | 0.468 | 0.174 | 0.057 |
| mobius_zoom30 | o_base | 381 | 0.573 | 0.562 | 0.526 | 0.425 | 0.139 | 0.108 |
| mobius_zoom30 | o_sim | 381 | 0.656 | 0.702 | 0.623 | 0.450 | 0.169 | 0.091 |
| mobius_zoom30 | o_full | 381 | 0.804 | 0.850 | 0.789 | 0.647 | 0.253 | 0.031 |
| mobius_zoom30 | b_segformer_recipe | 381 | 0.802 | 0.856 | 0.790 | 0.630 | 0.250 | 0.030 |
| mobius_zoom45 | b_unet | 381 | 0.189 | 0.133 | 0.240 | 0.090 | 0.045 | 0.225 |
| mobius_zoom45 | b_ritnet | 381 | 0.162 | 0.192 | 0.129 | 0.058 | 0.037 | 0.307 |
| mobius_zoom45 | b_segformer | 381 | 0.270 | 0.217 | 0.288 | 0.207 | 0.046 | 0.146 |
| mobius_zoom45 | o_base | 381 | 0.155 | 0.143 | 0.095 | 0.101 | 0.032 | 0.246 |
| mobius_zoom45 | o_sim | 381 | 0.140 | 0.095 | 0.098 | 0.067 | 0.024 | 0.215 |
| mobius_zoom45 | o_full | 381 | 0.742 | 0.748 | 0.793 | 0.627 | 0.171 | 0.031 |
| mobius_zoom45 | b_segformer_recipe | 381 | 0.747 | 0.761 | 0.793 | 0.620 | 0.170 | 0.030 |
| sbvpi_full | b_unet | 25 | 0.897 | 0.841 | 0.891 | 0.888 | 0.675 | 0.024 |
| sbvpi_full | b_ritnet | 25 | 0.879 | 0.816 | 0.867 | 0.869 | 0.632 | 0.025 |
| sbvpi_full | b_segformer | 25 | 0.919 | 0.880 | 0.910 | 0.910 | 0.731 | 0.020 |
| sbvpi_full | o_base | 25 | 0.916 | 0.891 | 0.899 | 0.896 | 0.725 | 0.021 |
| sbvpi_full | o_sim | 25 | 0.915 | 0.882 | 0.900 | 0.897 | 0.688 | 0.021 |
| sbvpi_full | o_full | 25 | 0.907 | 0.839 | 0.911 | 0.908 | 0.720 | 0.020 |
| sbvpi_full | b_segformer_recipe | 25 | 0.904 | 0.845 | 0.903 | 0.899 | 0.705 | 0.019 |
| sbvpi_zoom45 | b_unet | 25 | 0.188 | 0.185 | 0.153 | 0.137 | 0.094 | 0.130 |
| sbvpi_zoom45 | b_ritnet | 25 | 0.203 | 0.258 | 0.124 | 0.119 | 0.084 | 0.161 |
| sbvpi_zoom45 | b_segformer | 25 | 0.268 | 0.231 | 0.153 | 0.311 | 0.069 | 0.105 |
| sbvpi_zoom45 | o_base | 25 | 0.173 | 0.167 | 0.064 | 0.178 | 0.093 | 0.085 |
| sbvpi_zoom45 | o_sim | 25 | 0.163 | 0.091 | 0.081 | 0.154 | 0.076 | 0.145 |
| sbvpi_zoom45 | o_full | 25 | 0.835 | 0.771 | 0.895 | 0.909 | 0.377 | 0.021 |
| sbvpi_zoom45 | b_segformer_recipe | 25 | 0.858 | 0.768 | 0.922 | 0.932 | 0.368 | 0.016 |

| faces (no eye labelled) | run | n frames | false eye pixels (share of background) | frames with a false iris/pupil patch |
|---|---|---|---|---|
| faces | b_unet | 536 | 0.2026 | 95.1% |
| faces | b_ritnet | 536 | 0.1374 | 91.8% |
| faces | b_segformer | 536 | 0.0599 | 91.8% |
| faces | o_base | 536 | 0.0969 | 97.8% |
| faces | o_sim | 536 | 0.0627 | 87.7% |
| faces | o_full | 536 | 0.0000 | 0.0% |
| faces | b_segformer_recipe | 536 | 0.0000 | 0.0% |
