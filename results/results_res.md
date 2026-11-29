# Resolution study (test mIoU)

| run | trained at | test 512 px | test 256 px | test 128 px | test 64 px |
|---|---|---|---|---|---|
| b_segformer | 512 px | 0.817 | 0.818 | 0.814 | 0.799 |
| b_segformer_std_lowres | 128 px | 0.814 | 0.819 | 0.819 | 0.811 |
| o_base | 512 px | 0.816 | 0.821 | 0.817 | 0.796 |
| o_base_lowres | 128 px | 0.815 | 0.817 | 0.816 | 0.801 |
| b_segformer_recipe | 512 px | 0.824 | 0.824 | 0.823 | 0.818 |
| b_segformer_lowres | 128 px | 0.821 | 0.824 | 0.824 | 0.820 |
| o_full | 512 px | 0.821 | 0.821 | 0.820 | 0.816 |
| o_lowres | 128 px | 0.826 | 0.826 | 0.826 | 0.822 |
