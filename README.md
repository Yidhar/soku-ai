# soku-ai · Phase 3B

东方非想天则离线遥测与模仿学习底座。默认只读观察，不装入原游戏目录。完整字段、事件含义和能力边界见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## Mushin 1（无心，内部 V14.1）

项目正式名为 **Mushin（无心）**，版本号从 1 开始。Mushin 1 对应内部的 V14.1：特征版本 14、变体 `v14.1`、架构 `config_c`。v10–v14.0 是改名前的内部代号。

- **基模：** [Yidhar/mushin-1-base](https://huggingface.co/Yidhar/mushin-1-base)，行为克隆训练，20 个角色共用。仓库里有 safetensors 权重、独立模型代码和输入说明。
- **编码：** 离线 / 录像用 `python/soku_ai/assemble_v14.py`，实时用 `live_v14.py`，都要传 `feature_variant="v14.1"`。
- **加载：** 用 `soku_ai.ppo_v14.load_v14_checkpoint`，特征变体从检查点配置里读出。
- **v14.1 卡牌表：** `python/soku_ai/tables_v14_1.npz` 和其他从游戏文件导出的表一样不进仓库。请从上面的 HF 仓库下载，放到这个位置，加载时会校验 SHA256。`tables_v14.py` 导入时还要读 v14.0 基础表 `tables_v14.npz`，按原有流程用 `tools/build_tables_v14.py` 生成。
- **联机 agent：** `scripts/run_agent.py`，配合本次更新的 `cpp/soku_bridge`，用 `scripts\build.cmd` 编译。

## Phase 3B：从 BC 到原生多 worker KL-PPO

六个私有无头槽位支持课程、Lunatic/PFSP 混合联盟和固定靶 Exploiter。**真实四局 Lunatic 对照：BC v3 为 2/4，四路 PPO 冒烟为 1/4，均无完美回合**；这验证了训练与评测闭环，不代表已经稳赢。六路联盟 12,288 帧（含启动、更新和退出）544.8 FPS；不含换局的热更新 1,623 FPS。

    C:\Python313\python.exe scripts\train_ppo.py --schedule vscom --difficulties 1,2,3 --workers 6 --rollout-steps 1024 --train-threads 8 --kl-anchor data\reimu_bc_v3.pt --init-from data\reimu_bc_v3.pt --updates 500 --eval-every 50 --eval-matches 16 --out-dir data\3c_course
    C:\Python313\python.exe scripts\eval_lunatic.py --checkpoint data\3c_course\best.pt --matches 40 --workers 6 --use-macro --output data\3c_lunatic.json

首次使用须先编译、在空闲私有目录同步 DLL。参见 [3B 验收与 3C 启动手册](docs/PHASE3B.md)：含部署、断点续训、破局者入池、同口径对照、完整吞吐及 GUI 演示命令。

## Phase 3A：原生锁步对局（Windows x86）

    .\scripts\build.cmd
    C:\Python313\python.exe scripts\prepare_headless.py --workers 4 --sync-binaries
    C:\Python313\python.exe scripts\verify_battle.py --mode vscom --difficulty 3 --p2-char 1 --matches 2
    C:\Python313\python.exe scripts\verify_battle.py --mode selfplay --worker 1
    C:\Python313\python.exe scripts\audit_bc.py

在 Python 中使用 `with HeadlessBattleEnv("vscom", difficulty=3, p2_char=1) as env:`。
`reset()` 返回第一帧的公平观测与 info；`step((direction, buttons, intent))` 推进一个原生 tick。
selfplay 的动作、观测、奖励均为按 P1/P2 排序的二元组，整局首达两胜才 terminated。
批量测试不需要把桌面前台游戏切成锁步。具体时序和退出语义见[架构](docs/ARCHITECTURE.md)；真实分组留出指标、BO3、读回与吞吐见 [Phase 3A 验收](docs/PHASE3A.md)。

## 现在用真人灵梦先验打 CPU（项目根目录）

    # 先退出旧的 GUI 副本，然后仅同步 bridge（保留七 Mod）
    C:\Python313\python.exe scripts\prepare_gui_preview.py --sync-binaries
    .\scripts\start_game.ps1 -BCPreview
    C:\Python313\python.exe scripts\run_agent.py --policy bc --checkpoint data\reimu_bc_v3.pt

启动脚本打开可见的七 Mod 副本 `runtime_gui_fixed`，不改原 `runtime` 的 DLL 或 INI；选 **VS COM → P1 灵梦** 后运行 run_agent.py（可选 --use-macro）。勿同时打开另一个占用 17023 的游戏或遥测客户端。模型是在真实排位分片上训练的，不是 mock 权重。实机控制读回与模型胜率是两种不同的验收；见[本机测量](docs/VALIDATION.md)。

**多角色 GUI 连打（Phase 5A）**：在已启用本地控制的 GUI 中选角；另开一个终端运行以下命令（替换模型目录）。客户端不会启动、重置或关闭游戏。

    C:\Python313\python.exe scripts\run_agent.py --model-dir D:\models\soku-roster --loop

目录可放 `char_0.pt` … `char_19.pt` 和一个可选的 `fallback.pt`。按受控方实际角色优先加载专属模型，否则共用 fallback。可选的 `manifest.json` 可覆盖文件名、档位和温度，未列出的角色仍按文件名发现：

    {
      "models": {"4": {"checkpoint": "char_4.pt", "tier": "grandmaster", "temperature": 1.0}},
      "fallback": {"checkpoint": "fallback.pt", "tier": "bc_universal", "temperature": 0.6}
    }

温度按参数分别取值：命令行优先，其次是 manifest，最后是类型默认值（方向/按键：PPO 为 1.0/1.0，BC 为 0.6/1.0）。单 checkpoint 用法不变。`--loop` 在两胜后停止发键，沿原连接等待下一场；掉线才重新连接，Ctrl+C 退出。省略 `--loop` 则只打一场；`--frames N` 限制整个命令累计发出的输入帧数。

## 真无头抽取与训练

    .\scripts\build.cmd
    C:\Python313\python.exe scripts\prepare_headless.py --workers 4 --sync-binaries
    C:\Python313\python.exe scripts\extract_replays.py --headless --character reimu --limit 20 --resume --workers 4
    # 继续抽取所有角色；已验证分片不重写
    C:\Python313\python.exe scripts\extract_replays.py --headless --all --resume --workers 4
    $env:PYTHONPATH="$PWD\python"
    C:\Python313\python.exe -m soku_ai.train_bc data\shards_v3 --character 0 --epochs 3 --chunk 32 --frames-per-match 768 --out data\reimu_bc_v3.pt
    C:\Python313\python.exe scripts\verify_live_bc.py --frames 900

worker 0 在 `runtime_headless`，worker 1 在 `runtime_headless_worker1`，各自监听 17100、17101。不需要显示输出；不跨桌面。单局用 `--match-id 1252262`；`--reference` 把**原速**结果写到 `data/shards_reference`，`scripts/replay_report.py data/shards_v3/1252262.npz --reference data/shards_reference/1252262.npz` 比较全帧。以上脚本永不覆盖已有分片；先关闭对应 worker 再同步二进制。新训练可去掉片段预算使用全量数据。

## 第一次看见实机帧（PowerShell）

本机已生成 build/native/soku_bridge.dll。原前台 runtime/ 是独立完整副本；其 Mod 设置保留用户磁盘原样。七项可见预览（soku_bridge、FixMeiling236、MemoryPatch、SokuDirectXOptimizations、th123intl、WindowResizer、ReplayLabelEx）在 runtime_gui_fixed/。不要从原整合包运行本项目脚本，不要复制文件回原包。

    Set-Location -LiteralPath 'D:\thsoku\soku-ai'
    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_game.ps1

进入 **Practice**，先选灵梦镜像和固定卡组。保持窗口游戏运行，另开 PowerShell：

    Set-Location -LiteralPath 'D:\thsoku\soku-ai'
    C:\Python313\python.exe .\scripts\smoke_telemetry.py --port 17023 --every 60

首包应为 Handshake: 0 0。移动/射击，核对两侧坐标、HP、action、objects 随游戏变化；Ctrl+C 停止采集不退出游戏。也可在副本里播放合法的本地 .rep，录像建议保持原始速度进行初验。没有回放时不要把 mock 当真人数据。连接拒绝先检查游戏是否已启动、同目录 soku_bridge.ini、端口冲突与版本哈希；连接成功但无帧先进入实际战斗。端口同一时间只有一个客户端，采集前关掉 smoke。

## 重建和复测

使用 C:\Python313\python.exe + 已安装的 torch/numpy/pytest；**不安装全局包**。从新 clone 开始先 git submodule update --init；编译脚本固定 F:\vss、VC 14.44、x64_x86、CMake/Ninja、Release。仅构建目标，不修改依赖源码。

    .\scripts\build.cmd
    $env:OMP_NUM_THREADS='1'
    C:\Python313\python.exe -m pytest -q -s
    C:\Python313\python.exe scripts\mock_pipeline.py

mock_pipeline 在独立临时端口启动 TCP 服务，运行协议 v3 观测、多分片录制、按局切分的 BC 训练和 rule/BC 两次实时客户端测试，产物在 data/mock-*/，不混入真人数据。脚本会结束并关闭 listener。可用 python -m venv --system-site-packages .venv 隔离其它本地工具；本工程不要求 GPU。设备选择对 ROCm 和可选 DirectML 做实际算子探测，不可用即 CPU，不下载 CUDA wheel。

新 clone 若无 runtime，可先运行 C:\Python313\python.exe scripts\prepare_runtime.py 或直接运行 start_game.ps1。准备脚本需要一份整包的可用磁盘空间，拒绝覆盖已有目标，失败不会回退到启动原包。已有副本不会自动更新 DLL；重建后**退出副本游戏**，仅用新 DLL 更新 runtime\modules\soku_bridge\soku_bridge.dll。

## Phase 2 实机三步（均在项目根目录）

**1. 接管冒烟。** 先关闭隔离游戏；修改配置后要重启。在可正常显示 DirectX 游戏的交互桌面执行：

    C:\Python313\python.exe scripts\set_bridge_mode.py --mode agent_control --side 0 --port 17023
    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_game.ps1
    # 从菜单进入 Practice 或 VS COM，选 P1，然后执行：
    C:\Python313\python.exe scripts\run_agent.py --policy rule --frames 600

观察 P1 前进、后退、防御和 236B/623B 输入；招式成功与否取决于朝向、角色、硬直与资源。核对 executed、action、x；按 Esc 暂停、恢复，600 帧后试用物理键。不要同时开 smoke 和代理。

**2. 录完整局。** 退出游戏（不要手动先开一局），退出其他采集客户端：

    C:\Python313\python.exe scripts\prepare_gui_preview.py
    C:\Python313\python.exe scripts\extract_replays.py --gui --character reimu --limit 20 --resume

GUI 回放需交互桌面；后台抽取请用上面的 --headless。两者均按 SHA、双侧角色、逐帧连续性和终盘比分验收；回合边界保存在整局分片内。重跑 --resume 会重新核验已有训练分片。

**3. 训练后下场。** 下列训练需要上一步先生成 data/shards_v3/*.npz（两局起才有按局验证集）：

    $env:PYTHONPATH="$PWD\python"
    C:\Python313\python.exe -m soku_ai.train_bc data\shards_v3 --character 0 --epochs 3 --chunk 32 --out data\reimu_bc_v3.pt
    C:\Python313\python.exe scripts\set_bridge_mode.py --mode agent_control --side 0
    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_game.ps1
    # 进入 VS COM 后
    C:\Python313\python.exe scripts\run_agent.py --policy bc --checkpoint data\reimu_bc_v3.pt --elo 2200 --style 0 --temperature 1.0

--character -1 表示全角色；灵梦内战两侧均用，每个视角再水平翻转。单个 .npz 也可作输入。结束后退出游戏并切回 telemetry_only。实测与未测边界见 [验收记录](docs/VALIDATION.md)。

## 文件索引

|目录|职责|
|---|---|
|cpp/soku_bridge|Win32 源码、协议、INI、CMake 和原生 ABI 夹具|
|vendor/SokuLib|固定提交的上游依赖|
|python/soku_ai|协议、训练环境、网络、宏、奖励/观赏性事件、录制与 BC|
|scripts|构建、隔离部署、启动、实时统计与 mock CLI 闭环|
|tests|ABI、延迟/镜像、梯度、奖励、事件、隔离、TCP 和训练回归|
|build/native、runtime、data|本机产物，被 Git 忽略；不再分发游戏资源|
