# Contributing · 协作指南

[English overview](README.md) · [中文首页](README_CN.md) · [History / 版本沿革](CHANGELOG.md)

## Choose a branch · 选择分支

| Branch | Purpose / 用途 |
| --- | --- |
| `main` | Current documentation and published code · 当前说明与发布代码 |
| `Allure` / `cloud` | Individual work · 两位协作者各自开发，注意分支大小写 |
| `showcase/paper-homepage-r2` | [Interactive site](https://allure0071.github.io/LigandChorus/) · 仅维护展示页、图件和发布说明 |

Agree on scope and ownership in an issue before editing shared files. Link the issue and list verification steps in your PR. For a direct push, use the same checklist in the commit description.

两人同时更新时，先约定谁改共享文件。涉及主页与主仓库的改动分别提交，互相附上提交链接，避免把展示分支的旧代码带回主分支。

## Check locally · 本地检查

From the repository root, run the following with Python 3.10+ after staging new files. The script reads tracked working files and needs no model dependencies.

在仓库根目录执行下列命令。新增文件先加入 Git 索引，检查会读取工作区内容。

```sh
python .github/scripts/check_repo.py
```

- **Main** — Keep both README files in sync, including links and percentages. 区分软件包版本、V3-M5 展示版本、V4.1 数据版本与 V4.2 研究进度。更新结论时链接原始报告并说明适用范围。
- **Showcase** — Check both languages, navigation and figure selection. 修改页面后同步更新展示分支的 `docs/SHOWCASE_DELIVERY_NOTES.md` 和文件校验值。分享图改名时同步更新页面与检查脚本。
- **Scope** — Static checks cover Python syntax and whitespace, JSON/JSONL, local Markdown links, SVGs, files over 20 MiB and common token patterns. 外链、真实凭据泄露、运行时行为和论文结论仍需人工核对。请记录已测与未测内容。

## Packaging and dependencies / 打包与依赖

The main-branch workflow builds a source archive, builds a wheel from it and checks the packaged modules, dependency metadata, command entries and vendor notice. This job does not publish packages or run the model. 主分支检查源码包和 wheel，核对模块、依赖声明、命令入口与第三方声明，不发布软件包，也不运行模型。

In a separate Python 3.12 environment, use a fresh output directory for each build. 请为每次本地构建指定一个空输出目录。

```sh
python -m pip install "build>=1.2,<2" "packaging>=24"
python -m build --outdir dist-check
python .github/scripts/check_distribution.py dist-check
```

[Dependabot](.github/dependabot.yml) checks Python and Actions dependencies monthly. Review proposed changes and CI results before merging. 依赖更新以 PR 提议，未配置自动合并。敏感问题请遵循 [Security / 安全反馈](SECURITY.md)。

## Public paths · 公开路径

| Placeholder | Meaning / 含义 |
| --- | --- |
| `${WORK_ROOT}` | Local workspace · 本地项目工作区 |
| `${ARCHIVE_ROOT}` | Archive storage · 归档存储根目录 |
| `${LEGACY_ROOT}` | Older storage · 历史存储根目录 |
| `${TOOLS_ROOT}` | Local tools · 工具所在目录 |
| `REMOTE_HOST` | Host alias · 自行配置的远程主机别名 |

Use relative links for repository files. These placeholders are examples only. 变量仅表示环境相关的位置，仓库不会自动设置。分享日志、截图与路径前请移除个人目录、内网地址及访问凭据。发现凭据泄露时请私下联系维护者并及时撤销凭据，勿在公开 Issue 中粘贴原文。

## Documentation maintenance / 文档维护

After staging Markdown changes, run `python .github/scripts/docs_index.py --write` and stage [the directory](docs/README.md). CI checks that it matches the tracked headings. 新增文档时请核对目录分类，必要时更新脚本中的分类规则。历史报告按成文时间解读，封存范围见[材料清单](AVAILABILITY.md)。

The [link check](.github/workflows/links.yml) runs weekly on main and supports manual dispatch. Run `python .github/scripts/check_external.py` locally. 重试后仍返回 404 或 410 的链接会使任务失败。限流、超时及未列入允许名单的域名会标记为待核对。外链检查不在 PR 中联网运行。

The install job verifies a wheel in a clean CPU environment on Python 3.10, 3.12 and 3.13. 安装检查在源码树外核对依赖、导入路径与版本，不运行模型或下载权重。
