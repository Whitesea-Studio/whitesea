# NOTICE

白海（Whitesea）是基于以下开源项目构建的衍生作品。按 MIT 许可证要求，
原作者的版权声明与许可条款保留在 LICENSE 与各源文件头部。

## 上游项目

### Whitesea
- 作者：Jesús Gulfo
- 许可证：MIT
- 用途：本项目的骨架（框架、模型加载、KV、CUDA 内核、prefill 路径）

### Strata
- 作者：Niko1221 and the Strata contributors
- 许可证：MIT
- 用途：decode 调度思路（专家仓库、CPU 主路、一次等待）

## 我们改了什么

- 引擎更名为 **白海 / Whitesea**（`whitesea`），模型包格式扩展名改为 `.whitesea`
- 拆成左右两只手：左手只做注入（prefill），右手只做生成（decode），中间由核心持有唯一一份 KV
- 上游文件只加钩子，逻辑集中在 `our/`
- 删除与本项目无关的模型支持，只留 DeepSeek-V4.1

逐文件改动见 `OURS-CHANGES.md`。
