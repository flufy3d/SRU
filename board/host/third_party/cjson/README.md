# cJSON（第三方，MIT）

主机运行时库（`board/host/rt_asset.c`）用它解析 `.sru` 里的 JSON 块（材质、蒙皮、表情、摇摆骨骼、元数据）。

- 来源：<https://github.com/DaveGamble/cJSON>，标签 `v1.7.18`，文件 `cJSON.c`、`cJSON.h`、`LICENSE`，
  2026-11-28 从 `raw.githubusercontent.com` 下载，**未做任何修改**。
- 许可：MIT（见 `LICENSE`）。
- SHA-256：
  - `cJSON.c` `75c51de8fa40ac9d7a99319c6330719bd692eb81c0a869265f3d4c682533f9b9`
  - `cJSON.h` `0578cc29132912edbc88f83207a8fc76e5db3db0605497e909a9384ef3cc474b`
  - `LICENSE` `a36dda207c36db5818729c54e7ad4e8b0c6fba847491ba64f372c1a2037b6d5c`
- 数字按 `double` 解析；`.sru` 里的整数都在 2^53 以内，运行时库取整数时会检查它是否真的是整数。
