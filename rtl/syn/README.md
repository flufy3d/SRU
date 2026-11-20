# rtl/syn

Quartus Prime Pro 25.1 工程：只综合 SRU 核心，器件字符串 `10AXF40AA`。综合里程碑（计划书 M5.5）时建立，结果写进 `docs/rtl.md`。

`syn.tcl`：对 `rtl/src` 里的一个模块单独建工程并综合，用法见文件头。输出在 `rtl/syn/build/`（已忽略）。
截至 2026-11-20 还没有跑通过：代理的 shell 里 Quartus 报没有 Arria 10 许可证，见 `docs/rtl.md` 第 5 节。
