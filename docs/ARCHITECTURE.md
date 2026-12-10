# Phase 3A | 从战斗帧到人类先验

## 数据流与权限边界

离线 1.10a 游戏 → SokuModLoader → SokuLib 的 BattleManager.onProcess → Win32 loopback → 观测/事件/分片 → BC。不是外部扫内存、屏幕识别或跨桌面注入。依赖锁在 Git submodule；下述少数 1.10a 布局与等待返回地址有反汇编依据。CheckVersion 匹配 SokuLib::targetHash；Initialize 使用 DLL 自身路径找 INI，串接加载时已有回调。控制只允许离线练习、VS COM、VS PLAYER；录像、联机、观战禁止接管战斗按键。插件设计为进程生命周期加载，不支持运行中卸载。

实测整合包的 SWRSToys.ini 声明由 SokuModLoader 自动生成，模块使用相对路径；ModLoaderSettings.json 才是持久化启用状态。PracticeEx.dll 导出 CheckVersion、Initialize、getPriority。PE 名称本身不能证明参数类型：前两者的 C ABI 取自锁定版本 SokuLib/test/main.dll.cpp，即 bool(const BYTE[16])、bool(HMODULE self, HMODULE parent)；本桥额外导出 int getPriority()。

## 线协议 v3：每个偏移均为字节

TCP 不是消息队列。短读要继续收；遇到 EOF、非法版本、过长包或错误方向不尝试猜测同步点。仅绑定 127.0.0.1，单消费者，无鉴权，本机进程不应视作互不信任租户。下表中整数 u/i 后缀为位数，f32 为 IEEE binary32。所有数字小端；无填充、指针、字符串、C++ bool 或变长容器透传。

|kind|负载|方向|
|---|---|---|
|1 Handshake|0: u8 capability（0 只读、1 实时控制、2 mock 锁步、3 本地单侧锁步、4 本地双侧锁步）；1: u8 side（0=P1）；2: u16 cap=128|服务端首包|
|2 FrameTelemetry|0: u16 activeWeather；2: u16 N；4,6,8,10: u16 displayedWeather/weatherCounter/sceneId/subMode；12: i32 matchState；16..18: u8 currentRound/P1 wins/P2 wins；19: P1；84: P2；149: N 个 Obj|服务端→客户端|
|3 InputCommand|0: i8 水平，1: i8 垂直（正为右/下，均限 −1..1），2: u8 按键掩码|客户端→控制端|
|4 Control|0: u8 opcode；1=RESET（mock）；2=CLOSE（原生锁步，须匹配 seq）|客户端→服务端|
|5 DualInput|两个连续的三字节 Input，先 P1 后 P2；共 6 B|客户端→capability 4|

通用头 16 字节：0:u32 magic=0x554B4F53（原始字节 SOKU），4:u16 version=3，6:u16 kind，8:u32 **负载**长度，12:u32 seq。最大 Frame 负载 3989 B，总长 4005 B。真实 seq 是插件战斗更新序号，不是 wall clock；mock RESET 首帧 seq=0。命令 seq 表示决策依赖的帧。仅非锁步游戏端保留最多 6 帧新鲜度，接到命令最多维持 2 个更新，下一次没有续命即释放；同向连按维护按住帧数。回放帧中是已执行的键，不是下一步的训练标签。

|Player（65 B）偏移|内容|
|---|---|
|0,4,8,12|x,y,vx,vy：4×f32，SokuLib 原始位置/速度|
|16,17|朝向 i8，角色 u8|
|18,20,22,24|action, actionBlockId, animationCounter, animationSubFrame：4×u16|
|26,28,30,32|hp:i16，currentSpirit、untech、realLimit:u16|
|34,36|airDashCount:u16，flightTimer:i16（飞行持续计时，不伪称累计飞行次数）|
|38..47|5×u16 手牌 ID；空槽 65535|
|48,50|combo.nbHits、combo.damages：2×u16|
|52,53,54|执行过的水平、垂直、按键，同 InputCommand|
|55,57|i16 Player::grazeTimer、u8 FrameFlags::graze（角色状态，不等于成功擦弹）|

四个 v3 字段追加在每个 Player 尾部：58/60/62 分别为 u16 maxSpirit、spiritRegenDelay、timeWithBrokenOrb；64 为 u8 groundDashCount。以 SDK 原始数值上送，不把红珠修复计数误当剩余秒数。在真人分片 5873649、P2、seq 3893→3894，maxSpirit 从 1000 降到 800，timeWithBrokenOrb 随后是 5、10、15、20，而非向零递减。

按键 bit0..5 = A/B/C/D(飞翔、擦弹)/换卡/符卡；pause、select 不在协议中。角色数据来自 CharacterManager、ObjectManager 和 v2::Player。Obj 为 30 B：0..23 是 x,y,vx,vy,首个攻击框宽、高（6×f32，无攻击框则宽高为 0）；24..27 是 owner、alive、grazable、collisionType（4×u8）；28: i16 v2::GameObject::grazeCounter。遍历双方独立对象链表，滤除非活动项，P1 优先截断；对象不等价于伤害弹，包含子物体。owner 是列表所属方；grazable 是攻击帧属性，不代表已经发生擦弹。v3 没有稳定对象 ID、旋转多框或截断溢出计数，不能据此重建精确碰撞。native wire_fixture 和 Python 双向字节测试是修改布局时的合并门槛。

## 时序与公平

战斗回调前收指令，原回调执行后发帧。交互模式非阻塞；批量录像短写续传、遇背压限时等待，不允许靠丢帧加速。前台实时模式持续运行；SokuEnv 在该模式不保证命令对应下一帧。无头 HeadlessBattleEnv 和 mock 均按命令步进，但只有前者运行真实游戏。无头倍速不提供模拟器快照。

### 隔离与帧节奏

* 原名 d3d9.dll 仍是 SokuModLoader 的 14 导出代理；不更名，不替换，不修改 EXE。标记副本中，bridge.Initialize 在建实体设备之前加载本地 soku_null.dll，限于 **主 EXE 的导入槽**切换 Direct3DCreate9、D3DXCreateEffect、ShowWindow 和 MessageBoxA；后者记录错误并终止批量进程，不伪装成功。加载器和其他模块自己的导入不改。D3DXCreateTexture 和向量数学仍走原库。DirectInput/音频在本次隐藏桌面不阻塞，没有空桩化它们。
* SDK 生成的类型安全 COM 默认方法通过编译器检查 x86 调用约定。Factory 提供 640×480、X8R8G8B8；Device、SwapChain、Surface、Texture/mipmap、VB/IB、StateBlock、着色器及 Effect 是进程内对象。锁返回 RAM；纹理的 surface view 共用对应 mip 内存；draw 和 present 不绘制。未覆盖的 getter 返回错误而非成功加空输出。这是针对游戏实测路径的空设备，不是通用 D3D9 驱动。
* PORT、MODE、SIDE、HEADLESS、FAST_REPLAY 五个 SOKU_BRIDGE_ 环境变量优先于 INI。并发从 17100 起分配端口。**不同端口不代表没有文件竞争**：实机 SokuModLoader 在启动时重写 SWRSToys.ini。因此每个 worker 使用独立完整拷贝（不用硬链接或目录联接），包括 profile、配置、录像与 crash 目录。不能让不同采集任务重叠占用同一 worker 编号。--worker-offset 可给独立任务分配不重叠的目录和端口。
* 00407E33 的时钟读数用于每秒统计；更新后的 00408036/00408059 调用 004195E0，后者在 00419687 等待帧节奏事件。仅当无头 + fast_replay 回放战斗或 rl_lockstep 本地对战，且调用来自对应战斗线程、返回点为 0041968D、超时为 INFINITE 时免除此等待；其他等待交回系统。没有改 Sleep 全局语义、QPC、timeGetTime、战斗步长、回放输入或 RNG 种子。确定性的证据是同录像重放 wire 的逐字节比较，而非仅 FPS 上升。

默认 D=14（人类模式建议 12–16）。Actor 在 t 时刻见自己与己方对象的当前状态，对方动作/运动学与所有敌方对象取 t−D 的快照；不能用当前敌弹数组配旧坐标，因为数量本身泄露新弹。公开 HUD 的 HP/灵力不延迟。屏蔽敌方手牌、原始输入和内部计时等字段。冷启动用未知占位，不用第一帧偷填历史；丢帧拒绝跨缺口继续。Critic 另走当前完整帧编码器，价值不反向作为策略输入。战场左右镜像暂按宽 1280 翻 x，朝向、水平键取反；朝向相对的 vx 不取反；左右不等于敌我交换，手牌、天气、垂直轴、所有者不变。侧别与 Elo 是分片元数据，不从胜负倒推 Elo。

策略头为 9 类方向（中立+8向）、6 个 Bernoulli 键、8 类意图（直接、236、623、214、22、符卡、66、44）。防守是远离对手的方向，不是额外的防御寄存器。宏启动时锁定朝向，每帧仅消耗一个输入；途中不插队。角色标量、天气/手牌/action embedding 产生 query，对无序对象集做 attention；始终追加一个可学习空元素，0 弹也不会 softmax 空集合。变长集合与线路截断独立。GRU 保存策略记忆，Elo/风格分别用数值和离散 embedding；价值独享即时编码。

## 不以花哨动作换分

收益以回合胜负 ±1 为主。每次攻击起手才进入 9 项 stale queue；复读折减下一次有效伤害的权重，连续复读另有小代价。长距离继续主动退避 20 帧起惩罚；环境训练时限截断另罚，和 KO 分开。连段乘数封顶；仅对实际扣血乘算。敌方对象进入 GRAZED 状态后 12 帧内首次有效反打才有反击乘数，窗口用后销毁；单纯飞行、擦弹、空挥、凑动作多样性均不加正分。事件从相邻快照推导，并非战斗引擎内部裁判；同时多弹擦过会合并，未观测到的碰撞不补造。Time-Up 在 v1 指训练方的回合时限，不冒充游戏内时钟。

评估报告按攻击起手分布算 Shannon 熵（bit）与 Top-3 占比；按更新采样水平交战距离；终局中超时占比；确认反打数/擦弹机会数；已结束的多段连段总伤/有效连段数。没有可计分母的比率为 null。用分组留出录像、真人盲评和回合胜率联合评估，不把熵或擦弹次数直接塞进奖励。

## 为什么在角色输入轮询之后接管

证据来自隔离副本 1.10a 的只读 dumpbin /disasm 与锁定的 vendor/SokuLib/src，而不是地址探测。下列指令地址仅供审计，不作为写入目标：

- VTables.hpp / VTables.cpp / SokuAddresses.hpp 的 VTable_BattleManager.onProcess 指向 00482530，按 matchState 经 00482701..00482747 分派。战斗更新在 0047FF82/8A 或 00482245/4D 分别处理左右角色。0046D5E5 调 0046C8E0；该函数沿 CharacterManager::keyManager → KeyManager::keymapManager 找到管理器，**0046C900 先调用其虚表第 1 项**，然后 0046C92E 起把 input 的轴/按钮复制进角色 keyMap，之后才组装运动指令缓冲。仅在原 battle tick 前写 input 不可靠。
- InputManager.hpp 中 readInKeys 是 bool，不是函数。0040A376 起测试该位；为真时从 inKeys 位域更新有符号轴/按住时长并写 outKeys；否则走物理采样分支。桥链入上述已核对的虚表项，先调用原函数，再仅在当前线程、指定 manager、允许的本地 battle tick、有新鲜命令时替换六键与方向；保留原 pause/select。游戏复制并消费后还原物理 input。原始 inKeys、outKeys、readInKeys 归游戏所有，桥不写；菜单、录像、共享 manager、无控制租约不注入。不能据此宣称物理录像编码记录了代理的键，训练标签取角色 keyMap。
- DLL 运行期不可卸载。接管验收看次帧 **executed + x/action**，不能只看 TCP 已发送；且需验断开两 tick 后物理控制、Esc 暂停和 P2 不受影响。

## HUD 与事件的证据边界

Weather.hpp 的 activeWeather 与 displayedWeather 分别是生效/显示天气；weatherCounter 原样传 u16，不在 ABI 内擅改单位。CharacterManager.hpp 的 combo 位于角色上。0047AA85、0047B056..5C 等击中路径通过攻击物 owner2 累加伤害，非把受击方的 combo 当成本方输出。004799B0 会重置攻方 hits/damage/limit；0047AA72..8F 等在判定新链时调用它，故**不保证脱离受击即读到 0**。角色初始化也会清零。Detector 用回落、受击动作段 [50,150) 退出或 KO 结算多段并去重；这是采样估计值。smoke 同时打印双方原始 hits/damage，不需等结算就能比对 HUD。

FrameData.hpp 的 frameFlags.graze 和 Player.hpp 的 grazeTimer 是状态；attackFlags.grazable 是攻击属性。GameObject.cpp::checkGrazed 表明弹幕 collisionType==GRAZED 时 grazeCounter 递增且可能马上清除 collisionType。故以敌弹累计计数加仍可见碰撞的总量上升作为一次机会，而非给所有飞行帧加分；截断、消失、同帧多弹会漏计，不能当成精确命中日志。graze_counter 是 12 帧内反打比例，不是擦弹次数；0 与无样本的 None 不等价。

## 回放与训练

不依赖文件关联、ReplayDnD 或裸 EXE 命令行。批处理仅给子进程传 SOKU_BATCH_REP，并在 Title 等待读取客户端四字节 REP2 就绪标记（仅批量连接在常规握手前有此步骤）。原版在 0044B3F1 读档，成功后 0044B408 写 menuMode=6；Title 在 00427786..004277D2 根据录像类型选择模式、执行原生初始化再返回加载场景。角色、卡组、舞台均由原版读档与加载分支处理，不手填。

崩溃栈中的 0x899CEC **不是舞台/BGM 表**。00442B26..00442BA7 初始化键盘扫描码表；00442CC5 以枚举的手柄数量初始化 0x68 步幅映射；0043E719 和 0043EA4F 对非负设备索引取相应手柄元素，否则走键盘 0x8986A8。自动化没有物理确认键，设备 0 可能根本不存在。bridge 在原生 Title 处理菜单命令的作用域内选键盘（cluster+0x74 = -1），然后恢复；不屏蔽 CRT 越界检查，不虚构数组元素。回合字段按原生初始化 004818F3 和递增 00481A3A 的 BattleManager+0x904 读取，避免新版编译器嵌入结构布局偏差。

达到终盘后，受管录像子进程发送最后一帧、关闭写半端、限时确认读方已关闭，再关闭 socket 并退出。Python 等待子进程成功退出、确认无新 dump 后才从暂存目录原子发布；失败/超时只回收本次 Popen 句柄。每个子进程都绑定到其父持有的 Windows kill-on-close Job Object，父意外终止也不需要按进程名清理。旧 VSCOM_SMOKE 保留为无头原速单侧自动开局；新模式见下。

自动抽取校验 SHA、开局 seq、scene/subMode、两侧角色和最终比分；假设数据源 server 对应 P1，client 对应 P2。KO 不等于整场结束。以首达两胜为结束，将回合边界索引 round_offsets 与来源/Elo/比分留在 NPZ；超时、掉帧、角色不符或截断不发布。load(path) 仍返回 (frames, elo, side)，metadata(path) 给双侧元数据。v1/v2 二进制分片须重新采集到 data/shards_v3；不会用默认满灵补造旧观测。BC 按 match_id 整组切分，双方视角和镜像随原局归组；序列块之间 detach 隐状态，换回合重建延迟历史。方向 CE、六键 BCE、意图 CE；不训无监督的价值头。默认直接动作，--use-macro 开启意图推理；style 仅用 0 训练。decision_ms 是本机决策和发送耗时，不是输入到显示的延迟。

## 演进与验收门

1. **灵梦镜像 / 固定卡组**：从隔离副本录取真实 .rep 回放；每位选手附可追溯 Elo（未知用明确标记的基准值），按整盘而非逐帧拆训练/验证集。连续片段采集实际键，标签严格移一帧；原片+水平镜像 ×2。Phase 1 已实现分片/BC 骨架和 mock 训练闭环，未训练真人模型。初版 BC 监督原始方向和按键，不把未标注的宏意图当作人类真值。
2. **灵梦 vs 全角色**：先逐角色实机核对动作、碰撞和方向；离线验证一步一帧后再加无头/倍速、可重现起局及多实例。冻结人类 BC 策略作先验，PPO 优势来自特权 Critic；策略损失加入仅针对同一公平观测的 KL(π || π_BC)，按目标 KL 调整系数。按对手/风格切片监控胜率、复读和 Time-Up。
3. **多角色 League**：主策略、历史冻结快照、针对弱点的 Exploiter 分池；PFSP 依交手胜率采样，保留均匀探索与真人验证集。晋级同时要求稳定胜率与观赏性门槛，不能仅靠克制单个快照。PPO、League 和 Exploiter 是路线而不是此阶段已跑完的训练。

## Phase 3A：原生对战 API 和证据

* 只在标记过的 headless + agent_control 副本使用环境变量。MATCH_MODE=vscom/selfplay，P1_CHAR/P2_CHAR=0..19，COM_DIFFICULTY=0..3（默认 Normal），RL_LOCKSTEP=1；变量前缀均为 SOKU_BRIDGE_。GUI 不装 null renderer，不触发自动选人或等待屏障。Title 在锁步模式等待客户端的四字节 RL3!，用于排除已失效的 connect 请求；与 REP2 回放标记不可混用。
* 004279B8、004279DB 分别以 mode 2、3 进入原生选人。00422512..00422535 在已解锁列表把左右 PlayerInfo 的角色 ID 转为光标位置，因此设置的是原生选人初值，而非假战斗对象。自博弈无需物理手柄：单独的 P2 键盘 KeymapManager 用在选人（0043E040、00422321），设备号 −1 对应键盘；游戏在 0043F0EB..0043F128 通过两个原生 profile 设置独立战斗 keyManager。每个 receiver 只接受本侧命令、独立维护按住时长、保留原生轮询和物理输入恢复。
* 难度链路：0043EA60..66 及 **0043F13B..148 再读一次**配置 DWORD 008998A4 到 GameStartParams[0]（00899D08）。00481877..79 复制至当前战斗 DWORD 008971D4；0046D7F6..884 按档位和随机阈值决定是否清除 CPU 输入。只在副本子进程设置配置源；不写配置文件，不每帧强改 CPU。启动时校验实际角色、模式和难度，verify_battle.py 另以自己持有的进程句柄读回后者。
* 首帧 seq=1。每发一个非终盘帧，最多等 10 秒收齐**一条**同 seq 的 Input/DualInput；过期/超前/错 kind/非法输入或超时让该受管子进程失败退出，不准自由运行补帧。仅解除原生帧节奏事件的特定等待，不改战斗 dt。读回是游戏实际 keyMap，不是把收到的命令回显给客户端。开场、KO、过场可能忽略输入；应在连续活动状态（matchState=2）验双侧动作精确性。
* 原生 BattleManager 的 leaveCode（SDK +0x84）在 00482567 由原回调返回；已观测胜局结尾从活动状态进入 state 5。它不是已证实的“再战”按钮。SDK 的 MenuResult 是空声明，现有 afterPoll 在菜单刻意不接管；没有把猜测菜单位置或直接改分数当作重开。
* Reset 采用**进程回收**，不是快照或同进程原生再战。首达两胜后客户端确认 EOF，等待退出码 0；提前截断/关闭时发送同 seq 的 CLOSE。故障时 Windows kill-on-close Job Object 兜底。用同一 worker 连续五局自博弈，每局均正常退出，重新到首帧用时 10.66–10.90 秒；未验证同进程再战及长期堆内存行为。不要在每次 round KO 时 reset。HeadlessBattleEnv 默认 100000 tick 保护上限，Fair view 双侧各自 D=14，info["critic"] 为特权帧。
* 3B 冻结先验的接口：用公平观测跑 actor + GRU，然后对三头调用 `human_policy_logits(heads, checkpoint["config"]["intent_loss_weights"])`。这是推理和 KL 共用的意图类别权重修正；不要把为抗类别失衡而上调过的训练 logits 直接当成真人动作频率。方向/按键温度仍独立，验证集意图分类指标用未修正的训练头 argmax。
* 特征版本 3：62 个数值输入，和 action、card、weather embedding 拼接为 142 维；双边共增加 14 项，包含接地、整珠/可施法、碎珠、回灵停滞/红珠修复计数与地冲数。不读三个历史键字段。66/44 固定面向只输出 3 帧双击，**没有续冲尾段**；下一帧可换八方向和 D。必杀起手另外预测的按钮在第 3 帧落下。反标用决策帧的下一帧起手，动作 ID 和后续确认仅用于监督，绝不作为当前 actor 输入。不跨序列缺口、回合或转身拼指令。留出整局，训练与验证共享样本的做法不允许。
