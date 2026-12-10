# 本机验收记录

环境：D:\thsoku\soku-ai；Windows；Python 3.13；CPU 训练；没有启动或修改原包游戏。以下是命令的实际输出摘录（地址/时长是此次运行结果，不是测试断言）。

## Phase 2.5：2026-12-05 · 真实隐藏桌面验收

**20/20 灵梦排位回放、245,871 帧，独立双 worker 复核 106.17 s，2,315.8 帧/s。真人 BC 在真实 VS COM 完成 900 帧控制读回。** 此节数字不是 mock。launcher 自身通过 GetThreadDesktop 读出的桌面名为 `exebox-DBISEBPUFC7RCQ3MV73SY7FWPV`，未连接 Default。无头与 GUI 共用同一份原版 EXE 和加载器内容（各是独立文件）。

### 实机对照

|1252262，灵梦内战|帧数|比分|启动到回收/发布|等效 FPS|
|---|---:|---:|---:|---:|
|无头原速，独立参考目录|11,258|2:0|197.84 s|56.9|
|无头倍速，单 worker 首次成功|11,258|2:0|9.77 s|1,152.5|
|最终退出逻辑，双 worker 复核中的同局|11,258|2:0|10.10 s|1,114.4|

原速 / 倍速解压后的完整 wire SHA-256 均为 `18af9bc4fa9f20372f190dc1add9e28ce23916d14b77b8b7f2dda6707ff37cb1`；原始 rep SHA-256 为 `ed45aca491a18494ef26c72699a54f01b0a02a6ea590638688251d84a7163e34`。最终 20 局双 worker 审计要求正常退出码、无新 dump、合法首尾、每侧角色和比分通过，且与训练用分片 wire **逐字节相同**。首次调试并非零故障：40107D 空 swap chain、47045D 空 D3DX effect 已分别据 dump 修复。首次批次除单局冒烟外有 16/19 成功，两局首帧迟到、一局出现 dump；均拒收。后者的早期 dump 未写完，不能从中推断崩溃指令。后续使用客户端显式 REP2 就绪和终盘收尾，独立全批重放没有复现。无头 VS COM 选人时的键位映射移交也已修复。

用 `scripts/replay_report.py data/shards/1252262.npz --reference data/shards_reference/1252262.npz` 从真实分片得到：

|量|结果|
|---|---|
|可见对象峰值|128（达到 wire 上限，不代表引擎无更多对象）|
|active / displayed weather ID|1,6,11,12,21 / 0–12,18,19,21|
|weather_counter 范围|0–999|
|最大 HUD hits，P1/P2|24 / 11|
|最大 HUD damage，P1/P2|2221 / 3783|
|检测器已完成多段连段数；最大 combo_damage|17 / 9；2221 / 3783|
|观测到的 graze 事件上升沿；角色 graze flag 帧；最大 graze_timer|95 / 93；2440 / 1717；1 / 1|

### 真人训练和实机读回

20 局按 match_id 切分 16/4；每局每 epoch 按时段抽取最多 768 个连续转移位置，段间清空历史，镜像与同局所有灵梦视角在同一 split。以下样本数含视角和镜像，不是独立对局数；验证片段固定。CPU，3 epochs，chunk=32。

|epoch|训练样本 / 验证样本|train / val loss|方向准确率 train / val|按键逐位准确率 train / val|
|--:|--:|--:|--:|--:|
|1|29936 / 5760|1.9450 / 1.7396|42.79% / 43.09%|93.78% / 96.06%|
|2|29886 / 5760|1.4506 / 1.3363|57.33% / 69.31%|96.38% / 96.06%|
|3|29318 / 5760|1.1557 / 1.0525|72.72% / 76.04%|96.04% / 96.06%|

权重 `data/reimu_bc.pt` SHA-256：`44d4082da7a9ac465f9db88c30028293e09fefa2fdb5db8597a402dded330b54`。独立启动的真实 VS COM（非 replay、非倍速）通过原生选人，`run_agent.py --policy bc` 加载这一权重，经回环发送命令并检查 P1 灵梦的下一帧 executed：

    live P1 Reimu frames=900 nonneutral_next_frame_exact=403/435 distinct_actions=28 max_hp_loss=1088
    reclaimed VS COM pid=61844

第 900 帧约 59.9 FPS；这是有闭环读回的 15 秒冒烟，不是胜率，也不表示其余 32 条命令全部丢失。逐位按键准确率包括大量未按下的键。

再次运行 900 帧，加入了仅限自己刚启动子进程、两处固定地址的只读检查。FixMeiling236.Initialize 写入的 0x724316 四字节实读为 `66 b9 0f 00`；MemoryPatch.ini 的 AllowMultiInstance 在 0x7FB5C8 实读为 `b8`。故不是仅凭模块名推定初始化成功。第二次实机下场读回为 **378/422** 次非中立下一帧精确一致、**27** 种动作、最大 HP 损失 **1980**；子进程 PID 119908 已回收。

### 构建、回归和隔离

* MSVC 14.44、dumpbin 14.44.35222.0：两 DLL 均为 **14C machine (x86)，10B (PE32)**。bridge 导出 CheckVersion/Initialize/getPriority (RVA 6130/6160/6C20)，null 导出 SokuNullCreate9/SokuNullEffect (4510/4540)。
* 最终完整 pytest：**30 passed in 5.25s**（包括 x86 RAM texture/surface/锁范围/缓冲区/交换链/状态块引用计数夹具）。另跑 `scripts/mock_pipeline.py` exit 0，产物 `data/mock-ybyuhwva`，独立于真人分片及权重。启用 kill-on-close Job Object 后的额外双进程审计：2/2，22,859 帧，10.11 s，wire 均相同。
* 两个无头副本各有 119 个 rep，实读启用项恰为 FixMeiling236、MemoryPatch、soku_bridge。游戏进程模块清单/早期 dump 中可见三个 DLL 和 soku_null；MemoryPatch.ini 的 AllowMultiInstance=1 与实际两个并存的 th123 进程一致。原包和四份副本的 th123.exe 及原名 d3d9.dll 分别同 SHA-256 且不是同一文件：`f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e`、`15b724d4bcc2a72b11a320fe113db97c361fcd6be1d1fb745080ee504008bdfc`。
* 与 Phase 2 历史记录不同，本次开始时旧前台 runtime 实读 **6** 项（FixMeiling236 已禁用），没有改动其配置或 DLL。原位置替换 bridge 未获执行许可；已部署的 **runtime_gui_fixed** 是含新版 bridge 的独立可见七 Mod 副本，而非声称旧 runtime 已更新。新版 bridge 在 GUI 预览与两个 headless 目录同哈希 `580b2d8c82ed70721e7a36a1a638e758ebab4c22f285d84088109bfc3fcb34d8`。可见预览已准备并检查配置，未在隐藏桌面强行拉起前台观战。
* `--resume` 最终重检 20 个已有分片无补抽；验收后 **remaining th123.exe processes: 0**。原速逐字节对照范围是上述一局，不外推为其余 99 个未测录像、其他 Mod 或平台的确定性保证。

## Phase 2：2026-12-05

**结论：构建、ABI、离线训练与 TCP 闭环通过；交互实机接管、真人整局录制尚未验收。** Phase 1 实机 60fps 是此前操作者的验证（frame 389..869，最多 49 个对象），不是下述 mock 输出。

    scripts/build.cmd -> exit 0
    14C machine (x86)
    10B magic # (PE32)
    1    0 00003C90 CheckVersion
    2    1 00003CC0 Initialize
    3    2 00004570 getPriority
    SHA-256 (build/native 与 runtime/modules/soku_bridge):
    a1f9c40cf160c43dd339ded79c6551105e84063d7851a494bdfaca47c58a43d5
    C:\Python313\python.exe -m pytest -q
    ...........................                                              [100%]
    27 passed in 5.78s

最终配置为 telemetry_only、side=0、port=17023，INI 与源码模板逐字节相同。JSON 实读启用项仅 soku_bridge、FixMeiling236、MemoryPatch、ReplayLabelEx、SokuDirectXOptimizations、th123intl、WindowResizer。manifest / raw 文件 / runtime 录像分别为 119 / 119 / 119；包含灵梦 20 局。

    C:\Python313\python.exe scripts\mock_pipeline.py -> exit 0
    Handshake: 2 0
    epoch 1 train={'loss': 2.7627949714660645, 'direction_acc': 0.6739130434782609, 'button_bit_acc': 0.6322463768115942, 'samples': 92, 'updates': 1} val={'loss': 2.7180540561676025, 'direction_acc': 0.6774193548387096, 'button_bit_acc': 0.7365591397849462, 'samples': 124, 'updates': 1}
    rule frame=19 fps=9221.3 decision_ms=0.06 x=396.0 action=0 executed=(1, 0, 0)
    bc frame=19 fps=2054.4 decision_ms=0.36 x=320.0 action=0 executed=(-1, 0, 38)
    Synthetic artifacts: D:\thsoku\soku-ai\data\mock-xfh9eoi2

上面的 FPS 是不带 60Hz 时钟的合成锁步吞吐，不是实机测量。双 ABI 测试用的是已编译的 wire_fixture.exe。真实抽帧执行记录：

    scripts\extract_replays.py --character reimu --limit 1 --resume --timeout 540
    [1/1] raw/1252262_reimu_vs_reimu.rep
      FAILED: TimeoutError('no battle handshake (title/load/focus)')
    Get-Process: Id=43452 MainWindowTitle=DirectX-Error Path=D:\thsoku\soku-ai\runtime\th123.exe
    裸 exe + 绝对 rep 路径单独探测: Id=103544 MainWindowTitle=DirectX-Error

这是渲染初始化阻塞，不是“已证明 exe 不支持命令行”，也不是“已验证自动回放”。没有把超时时的部分数据写为成功分片；data/shards 当前为空；没有真人 checkpoint。待在可正常渲染的交互桌面执行 README 三步。先核对按键读回、角色动作和暂停/断开恢复，再核对录像两侧角色 / 各回合 / 最终比分，逐帧比对 HUD 预告/读数、双方 hits/damage、graze_frame/timer 与已确认弹幕事件。

---

## Phase 1 历史记录（以下为旧 ABI，不是当前 DLL）

### 原生构建

scripts/build.cmd 首次配置使用 MSVC 19.44.35222.0；编译器路径 F:/vss/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x86/cl.exe。实际构建包含 SokuLib、soku_bridge.dll 和 wire_fixture.exe。最终构建与 dumpbin 命令退出码 0。原始构建记录在本机 build/native.log 和 build/native-final.log。

    14C machine (x86)
          32 bit word machine
    10B magic # (PE32)

        ordinal hint RVA      name
              1    0 00002CD0 CheckVersion
              2    1 00002D00 Initialize
              3    2 00003150 getPriority

build/native 和 runtime/modules/soku_bridge 下 DLL 的 SHA-256 相同：
68767B6A450CF0639B7DAE293F2AA8ADD5A8975B39F3FB34B3003E695AF987D7

## 协议、延迟、学习与隔离

    C:\Python313\python.exe -m pytest -q -s
    ............TCP -> NPZ -> mirrored BC: loss = 2.8730409145355225
    ..........
    22 passed in 3.66s

结果来自最终的公开 HUD 即时、对方动作/位置延迟 14 帧配置。ABI 测试运行 Win32 EXE；不是 Python 对 Python 对照。网络回归经 Windows 本机套接字，模型测试检查所有可训练参数的梯度，含空集合与 150 对象。隔离测试验证副本写分数不改变源文件，并拒绝源目录、其子目录和重用现有目标。

实际准备整包独立副本时得到：

    Prepared isolated game: D:\thsoku\soku-ai\runtime\th123.exe
    Original EXE, loader and both configs: SHA256 unchanged

## 独立 CLI 闭环

    torch 2.15.0+cpu device cpu
    Connected; enter a battle or start replay playback for handshake.
    Handshake: 2 0
    frame 1 weather 0 (x,y,hp,action) [(324.0, 0.0, 10000, 300), (801.0, 0.0, 9900, 0)] objects 1 {'entropy': -0.0, 'top3': 1.0, 'distance': 477.0, 'time_up': None, 'graze_counter': None, 'combo_damage': None}
    BC loss: [2.8741037845611572]
    Synthetic artifacts: D:\thsoku\soku-ai\data\mock-azbhbksf

这里 2 表示 mock 支持 RESET，不是 th123.exe 的输出。两个 loss 使用不同分片与 Elo。实机首帧、录像输入时序和接管效果需在隔离游戏内确认；没有声称验证过真人录像、GPU 性能、回滚兼容、无头/倍速或自博弈强度。
