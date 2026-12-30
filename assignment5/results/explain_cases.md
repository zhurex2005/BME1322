| model | case | true | pred | conf | border mass | argmax (7x7) | in centre | figure |
|---|---|---|---|---|---|---|---|---|
| cnn | correct_high | vasc | vasc | 1.000 | 0.245 | (14,17) | yes | fig_attrib_cnn0_correct_high_1.png |
| cnn | correct_high | vasc | vasc | 0.998 | 0.239 | (13,17) | yes | fig_attrib_cnn0_correct_high_2.png |
| cnn | correct_low | nv | nv | 0.242 | 0.877 | (26,0) | NO | fig_attrib_cnn0_correct_low_1.png |
| cnn | correct_low | nv | nv | 0.243 | 0.832 | (26,0) | NO | fig_attrib_cnn0_correct_low_2.png |
| cnn | wrong | mel | bkl | 0.888 | 0.297 | (6,9) | yes | fig_attrib_cnn0_wrong_1.png |
| cnn | wrong | akiec | bcc | 0.884 | 0.318 | (10,6) | yes | fig_attrib_cnn0_wrong_2.png |
| vit | correct_high | vasc | vasc | 0.923 | 0.276 | (10,14) | yes | fig_attrib_vit0_correct_high_1.png |
| vit | correct_high | vasc | vasc | 0.919 | 0.277 | (17,9) | yes | fig_attrib_vit0_correct_high_2.png |
| vit | correct_low | akiec | akiec | 0.275 | 0.334 | (14,6) | yes | fig_attrib_vit0_correct_low_1.png |
| vit | correct_low | bkl | bkl | 0.276 | 0.330 | (13,17) | yes | fig_attrib_vit0_correct_low_2.png |
| vit | wrong | mel | nv | 0.892 | 0.487 | (17,17) | yes | fig_attrib_vit0_wrong_1.png |
| vit | wrong | df | nv | 0.867 | 0.457 | (0,0) | NO | fig_attrib_vit0_wrong_2.png |

| model | n | mean border mass | median | images with border majority | argmax in centre |
|---|---|---|---|---|---|
| cnn_s0 | 2005 | 0.397 | 0.388 | 13.4% | 87.7% |
| vit_s0 | 2005 | 0.374 | 0.365 | 11.4% | 77.7% |
