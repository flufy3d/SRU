# rtl/syn

Quartus Prime Pro 25.1 工程：只综合 SRU 核心，器件字符串 `10AXF40AA`。综合里程碑（计划书 M5.5）时建立，结果写进 `docs/rtl.md`。

`syn.tcl`：对 `rtl/src` 里的一个模块单独建工程并综合，用法见文件头。输出在 `rtl/syn/build/`（已忽略）。
入口是 `syn.ps1`（PowerShell；它把用户级环境变量 `LM_LICENSE_FILE` 带进进程，否则 Quartus 报没有 Arria 10 许可证）。2026-11-21 跑通，结果见 `docs/rtl.md` 4.7 节。
