# LigandChorus 论文主模型主页｜第三轮复审发布候选版交付说明与验收对照表

- **交付日期**：2026-12-16
- **审阅依据**：`LigandChorus_Gemini三轮复审_20261216/00_LigandChorus_第三轮复审与发布前修订任务书.md`
- **精修版源文件（严格未覆盖）**：`LigandChorus_论文主模型主页_精修版.html`（1,749,842 bytes，SHA-256 维持 `2220E5052ED962A3AF88291DEB723076D3CA2B9CA9B9F87FD32DE23C310215DE`）
- **本轮发布候选主交付**：`LigandChorus_论文主模型主页_发布候选版.html`（1,749,179 bytes / ~1708.2 KB，离线单文件，零外部依赖，9 屏 / 21 态，SHA-256 `8C481ECA9C3335D0A5DF4366E87BB66D40B160688391D6B050B2C12212A0DBB9`）
- **高可读性 183 mm 双语独立 SVG 目录**：`机理矢量图_发布候选版_中英双语/`（共 14 张纯白底 183 mm SVG，最小有效字号提升至 `5.80–6.01 pt`，标题/核心模块名提升至 `6.80–7.85 pt`）
- **实测前后对照截图与 14 份导出重开渲染目录**：`发布候选版截图_20261216/`（含 `svg_export_previews/` 全部 14 张浏览器实际导出重开 PNG）

---

## 一、三轮复审修订对照表（问题 / 改动位置 / 实际验证 / 仍待确认）

| 优先级 | 问题 | 改动位置 | 实际验证 | 仍待确认 |
|---|---|---|---|---|
| **P1-1** | 效率页（141 结构）与局限性页仍显示 Dev/Cat-64 的 64 家族筛选器，误触后直接跳回结构评测 | `Slide 07` HTML 将 `res-sub` 与 `res-met` 两行包入独立容器 `#res-struct-filters`（`#res-readout` 留在外侧对三视图均可见）；`renderResultsChart()` 在 `resView !== 0` 时设置 `hidden = true`、`aria-hidden="true"` 并将全部 7 个筛选按钮 `disabled = true`、`tabIndex = -1`；`resSubSeg` / `resMetSeg` 回调增加 `if (resView !== 0) return;` 且不再重置 `resView`；新增 `#res-struct-filters[hidden]` 与 `.ctrl-readout.no-filters` CSS | **已验证（通过）**：Chromium 严格复跑任务书第 2 节全部 4 步验收：① 结构页选 `Cat-Metal + Top-1`（`+3.12 pp / +10.16 pp`）→ 切至效率页后 `#res-struct-filters` 隐藏、`display: none`、`allDisabled: True`、`tabbableInside: 0`，程序点击隐藏按钮不会跳回，中英文切换后仍停留在 `141` 效率视图；② 切至英文局限性页说明可见且无结构筛选项；③ 回到结构页自动恢复 `Cat-Metal + Top-1` 选中状态与数值；④ `ArrowDown/Up` 与底栏按钮切换进度/高亮全同步。对照图：`发布候选版截图_20261216/01_speed_zh_1366x768.png`（对比原 `screens/speed.png`）、`02_limitations_en_1440x900.png`、`06_laptop_1280x660_s7.png` | 真实触屏手机与不同屏幕阅读器（NVDA / VoiceOver）上的焦点读屏体验未在真机实测 |
| **P1-2** | 14 张 183 mm 双语 SVG 部分小字约 `5.0–5.3 pt`，正常尺寸下偏小 | 全面重排 5 张机理图（`fig1a–fig2b` × ZH/EN，画布宽 `518.74 = 183 mm`）与 2 张总架构图（`fig_arch_exploded` / `fig_arch_topology` × ZH/EN，画布 `760×448`）：次要标注与图例由 `5.0–5.3 pt` 提升至 `5.80–6.42 pt`，面板标题、模块主名与核心结论提升至 `6.80–7.85 pt`，并微调英文短语与框体留白，同步更新 HTML 内嵌、Lightbox、独立 SVG 与浏览器导出四处载体 | **已验证（通过）**：① 14 张独立 SVG 全部通过 `audit_svg_schematic.py --min-pt 5.5 --max-pt 8.2`（`PASS`、0 警告）；4 张架构图通过 `verify_geometry.py`（`0 finding(s)`）；② 14 份浏览器实时导出文件与独立 SVG 的文本节点 `text_equal = 14/14 (100%)`；③ 14 份导出文件逐一在 Chromium 重新打开并测量全部 `<text>` 边界，**14/14 全部 `oob = 0` 且 `overlaps = 0`**，并逐张目视复核 `发布候选版截图_20261216/svg_export_previews/*.png` | 最终投稿阶段需按具体目标期刊（如 Nature / Science / Cell 子刊）的最终字号与字体嵌入规范微调，并在专业印刷/矢量排版软件中终检 |
| **P1-3** | 首页眉题、正文与底部状态栏重复声明工作版本和盲测封存 | `Slide 00`（`I18N_RC` 中英文）：眉题精简为项目与版本（`01 / LIGANDCHORUS · 阶段性展示版本：V3-M5`）；正文压缩为 2 句聚焦研究任务与对照范围；底部状态栏统一承载工作版本、`catStrict` 代理边界与 `EnzBench-Blind`（65 家族）封存声明 | **已验证（通过）**：中英文首页 `03_hero_zh_1440x900.png`、`03b_hero_en_1440x900.png`、`06_laptop_1280x660_s0.png` 目视确认层次清爽、无重复声明、两个主按钮（按论文脉络 / 查看 Dev/Cat-64 结果）首屏直达 | 若后续正式论文定稿或盲测启封，需同步更新该处状态栏 |
| **P2-1** | 正文章节编号从 `00/01` 起而底栏与移动下拉从 `01` 起（如总架构正显 `02` 而底栏显 `03/09`） | 保留内部 `data-slide="0..8"` 不变，将全部 9 章正文眉题可见编号统一为 `01 /` 至 `09 /`（覆盖中英文及静态 HTML 回退文本），与顶部移动下拉 `01 ·`–`09 ·` 及底部进度 `01 / 09`–`09 / 09` 完全对齐 | **已验证（通过）**：Chromium 逐章核对中英文全部 9 章：`CHAPTER_01_09_PARITY_ZH: mismatches=[]`、`CHAPTER_01_09_PARITY_EN: mismatches=[]` | 无 |
| **P2-2** | 总架构右侧卡片需更清晰区分贡献归属并提供对应证据直达入口 | `Slide 02`（第 03 章）右侧 `#arch-inspector-card` 新增贡献归属徽章 `#arch-ins-origin`（`已有基座` / `本文新增` / `本文核心新增` / `本文工作版本` / `本文推理策略`），将结果入口升级为随模块切换的语境直达按钮（如选中 `推理配置` 直达 Slide 07 视图 2「141 例吞吐表 4」），并补齐直达第 09 章「证据与协议」的快捷按钮 | **已验证（通过）**：Chromium `P2_SLIDE02_INF_EVIDENCE_JUMP` 实测点击 `推理配置` 显示归属徽章 `本文推理策略`，点击 `141 例吞吐表 4 ↘` 直达吞吐视图且结构筛选器自动隐藏；对照图 `04a_arch_exploded_zh_1440x900.png`、`04b_arch_topology_en_1440x900.png`、`04c_arch_exploded_en_1440x900.png`、`04d_arch_topology_zh_1440x900.png` | 无 |

---

## 二、回归基线、多视口与 14 份导出 SVG 实测汇总

1. **24 态 Benchmark 回归核验（对照 `evidence/benchmark_checks.csv`）**：
   - 静态对账：`24 行 × 9 指标 = 216 项数值` 100% 精确一致；`EnzBench-Blind`（65 家族）维持 `SEALED` 与 `null` 成绩槽。
   - Chromium 实时 DOM 复跑：`LIVE_24_STATES_CSV_PARITY: 24/24 PASS`，主图 `#results-svg` 与移动端摘要卡 `#res-mobile-summary` 全量同步。
2. **多视口零溢出与零遮挡实测**：
   - 桌面与笔记本：`1440×900`、`1366×768`、`1280×660`（`2560×1600 @ 200%`）全部 9 章横向溢出 `ov=[]`、顶栏/底栏遮挡 `occ=[]`。
   - 移动端：`390×844`（EN）与 `360×800`（ZH）全部 9 章横向溢出 `ov=[]`，手机端可换行结果卡片首屏直读（`05_mobile_en_390x844_results.png`、`05_mobile_zh_360x800_results.png`）。
   - 全程运行控制台与异常报错：`CONSOLE_ERRORS: []`。
3. **14 张 183 mm 双语矢量图字号与重开检查**：

| 文件名 | 宽度 | 底色 | 有效字号范围 (pt) | 文本节点数 | 导出与独立版 `text_equal` | 重开 `oob` / `overlaps` |
|---|---|---|---|---:|---|---|
| `fig1a_bottleneck_{zh,en}.svg` | 183.00mm | `#FFFFFF` | ZH 5.90–7.80 / EN 5.80–7.80 | 21 | True | 0 / 0 |
| `fig1b_stage1_parallel_{zh,en}.svg` | 183.00mm | `#FFFFFF` | ZH 5.80–7.80 / EN 5.80–7.80 | 19 | True | 0 / 0 |
| `fig1c_stage2_shell_{zh,en}.svg` | 183.00mm | `#FFFFFF` | ZH 5.90–7.80 / EN 5.80–7.80 | 29 | True | 0 / 0 |
| `fig2a_m5_cotrain_{zh,en}.svg` | 183.00mm | `#FFFFFF` | ZH 5.80–7.80 / EN 5.80–7.80 | 30 | True | 0 / 0 |
| `fig2b_decoding_remask_{zh,en}.svg` | 183.00mm | `#FFFFFF` | ZH 5.80–7.80 / EN 5.80–7.80 | 39 | True | 0 / 0 |
| `fig_arch_exploded_{zh,en}.svg` | 183.00mm | `#FFFFFF` | ZH 6.01–7.85 / EN 6.01–7.85 | 18 | True | 0 / 0 |
| `fig_arch_topology_{zh,en}.svg` | 183.00mm | `#FFFFFF` | ZH 6.01–7.78 / EN 6.01–7.78 | 53 | True | 0 / 0 |

---

## 三、未测试与仍待确认事项（如实列明）
1. **未测项**：未重跑科研实验；未在真机 iOS Safari / Android Chrome 上测试物理触屏手势；未在浏览器外测操作系统剪贴板写入弹窗与磁盘下载对话落盘；未执行特定期刊印前排版软件（Illustrator / InDesign）最终字形嵌入测试。
2. **缺少原始记录项（与前轮保持透明声明）**：`README.md` 表 4（`3cb4d5a`）的 141 结构逐例原始计时日志缺失、FP32 vs BF16 混合精度计时边界保留、`PSG-8+2` 统一 141 结构计时待核实、`Cat-Metal` 子组多重比较校正未核实、`EnzBench-Blind`（65 家族）维持严格封存。
