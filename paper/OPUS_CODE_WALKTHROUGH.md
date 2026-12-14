# opus_code_m：Opus 是怎么规划的

模块：`arbiter_kb/opus_code_memory.py`（1067 行，类 `OpusMemory`）。它由 Claude Opus 5.5 一次写成，写的时候没有看任何失败案例（见 `paper/E2_TEST_CONFIRM_REPORT.md` 第 4 节）。下面的例子都来自 val 35-49 的运行日志：`results/e2/val_heldout`，在 pod 上。

## 1. 整体结构

模块每一步做三件事：

- **记录**（每帧，`feed` 和 `_conv`）：把每一帧压缩后保存下来，示范视频的帧和执行阶段的帧分开存。同时记下每个物体最后一次被看到时的世界坐标和像素，以及每条命令的内容、结果和执行期间录到的帧（`chose` 和 `executed`）。
- **分析**（每次决策前，`text()`）：按任务调用一个专门的函数，从记录中算出当前状态和下一步该做什么。
- **输出**：最多 60 行文字。最后一行总是 `NEXT: ... -> choose 'x', point [y, x]`，然后附上最近 6 条命令及其结果。

与 KB 的关系：只有 VideoUnmaskSwap 和 VideoRepick 会建立 `ArbiterKBSystem`。前者用它的 `believe_inside()`，后者在必要时读 `kb.events` 里的 grasp 事件。另外三个任务完全不用 KB，只用自己保存的帧。模块不用 `Detectors`。

| 部分 | 行数 |
|---|---|
| 通用部分：记录、命令解析、目标解析、命令历史 | 约 330 |
| RouteStick（`_path_dir_rot`、`_route_plan`、`_route_text`） | 173 |
| SwingXtimes（`_targets_lr`、`_held_after`、`_swing_text`） | 118 |
| VideoUnmaskSwap（`_own_inside`、`_kb_inside`、`_unmask_text`） | 132 |
| StopCube（`_stop_text`） | 107 |
| VideoRepick（`_demo_picked`、`_repick_text`） | 93 |

## 2. 每个任务：记录什么状态，怎么决定 NEXT

- **RouteStick：**
  - 记录：示范阶段夹爪在世界坐标中的轨迹。它把轨迹切成一段一段的移动，判断每段是往左还是往右、绕障碍物顺时针还是逆时针，再对应到菜单选项，得到一个路线表。执行阶段成功的命令依次划掉路线表中的项。
  - NEXT：路线表中第一个还没做的项。
- **SwingXtimes：**
  - 记录：从目标文字解析出次数 N 和方块颜色；按世界坐标 y 判断左右两个目标；只有在手里拿着方块时，执行过的 move 才计数。
  - NEXT：先拿起方块，然后按“右、左”交替移动，做满 N 轮后放下，最后按按钮。
- **VideoUnmaskSwap：**
  - 记录：每种颜色的方块藏在哪个容器里。它用 KB 的 `believe_inside`，并加上自己在示范里对“盖住”和“交换”的跟踪（`_own_inside`）。
  - NEXT：拿起藏着目标颜色方块的容器，给出它当前的像素点；放下；再处理下一个颜色。
- **StopCube：**
  - 记录：在执行阶段，方块每到达一次目标就计一次数；计算两次到达之间的平均间隔，一次“remain static”持续多少步，并假设按按钮有 15 步延迟。
  - NEXT：先移到按钮上方，然后预测第 N 次到达的时间，用它来比较“现在按”和“再等一次”哪个误差更小。
- **VideoRepick：**
  - 记录：示范中被拿起的方块，用“世界坐标 z 上升最多的那个方块”来认；如果认不出，就退到 KB 的 grasp 事件，再不行就看夹爪闭合时离它最近的方块。执行阶段只有真正抬起了那个方块的 pick 才计数。
  - NEXT：如果手里拿着方块，就放下；如果次数还不够，就拿起那个方块（给出像素点）；次数够了才按按钮。

## 3. 核心 NEXT 逻辑示例（StopCube，`_stop_text` 的最后部分）

```python
if pressed:
    L.append("Button already pressed.")
elif not prepared:
    L.append("NEXT: move above the button first -> choose '%s'" % lab_prep)
elif remaining <= 0:
    L.append("Arrival %d already happened ... -> press NOW: choose '%s'" % (N, lab_press))
else:
    tN = t_next + (remaining - 1) * mean_int if remaining > 1 else t_next   # predicted time of arrival N
    r = tN - now                      # steps until arrival N
    D = Ds if Ds else 20.0            # how many steps one 'remain static' lasts
    err_now = abs(r - Lp)             # error if I press now (Lp = press latency)
    err_wait = abs(r - D - Lp)        # error if I wait once more and then press
    L.append("Predicted arrival %d in ~%.0f steps" % (N, r))
    if err_now <= err_wait:
        L.append("NEXT: press NOW -> choose '%s'" % lab_press)
    else:
        L.append("NEXT: not yet, wait -> choose '%s'" % lab_wait)
```

（为了便于阅读，这里省略了几行检查空值的代码。原文在第 935-972 行。）

## 4. 实际例子：Luna 看到的 memory 文字

### 例 1（成功，且 bsg2 在同一个 episode 失败）：RouteStick val ep38，第 0 步

opus_code_m：

```
MEMORY [RouteStick] decisions so far: 0
Demo route (6 moves, left = robot's left):
  1. LEFT, clockwise -> option a NEXT
  2. LEFT, counterclockwise -> option c
  3. RIGHT, clockwise -> option b
  4. RIGHT, counterclockwise -> option d
  5. RIGHT, clockwise -> option b
  6. LEFT, clockwise -> option a
NEXT: move 1 of 6 = LEFT, clockwise -> choose 'a', point null
>>> Luna: {"choice":"a","point":null}
```

第 1 步时，第 1 项标成 done，第 2 项标成 NEXT（选 'c'），Luna 照做了。这个 episode 共 5 步，成功。

bsg2_m，同一个 episode、同一步（节选）：

```
DEMONSTRATED PATH (decoded from the demonstration's hand motion, oldest first):
  1. t=27 round cube_2 toward the robot's left, clockwise = option a
  2. t=78 round cube_3 toward the robot's left, counterclockwise = option c
  ... (6 items in all: a c b d b a)
TASK PROGRESS (execution only): demonstrated path a c b d b a; executed options (none); remaining: a c b d b a.
... (followed by about 15 lines: demonstration events, executed options, pixel lookup)
>>> Luna: {"choice":"b","point":null}      -> wrong; the episode failed at once
```

两个模块解码出的路线完全一样（a c b d b a）。区别只在于：bsg2 把路线和一大段其他信息放在一起，让 Luna 自己去挑；opus 直接写出“下一步选 a”。

### 例 2（失败）：StopCube val ep37，目标是第 2 次到达时按下

opus_code_m，第 3 步：

```
Goal: press when the cube reaches the target for the 2. time.
Cube cube_0 / target target_0; current distance 0.269 m; cube at target now: False
Arrivals at target so far: 1 (at t=37); now t=90
One 'remain static' lasts ~30 steps; assumed press latency ~15 steps
Predicted arrival 2 in ~49 steps
NEXT: not yet, wait -> choose 'b'
Recent commands:
  #2 b (remain static) -> executed
  #3 b (remain static) -> no_op
```

从第 3 步到第 49 步，这段文字完全没有变化。“remain static”每次都返回 no_op，模拟器的时钟停在 t=90，所以预测值一直是 49 步，NEXT 一直是“wait”。Luna 每次都照做，直到用完 50 步，判为超时。

bsg2_m 在同一个 episode 的第 2 步写的是 `next arrival (number 2) expected at t~119, about 29 steps after now (t=90)`，Luna 选了按按钮（c），成功。

可见两个模块对到达时间的估计不同：opus 估计 49 步，bsg2 估计 29 步。而 opus 的“等还是按”规则在时钟不前进时不会再更新，于是一直卡住。E1 里 bsg2 也遇到过同样的死循环。在 test 上，opus 的 StopCube 有 13 次超时，很可能大多是同一个原因（我没有逐个核对）。

## 5. 与 bsg2 的主要区别

| | bsg2_m | opus_code_m |
|---|---|---|
| 来源 | Opus 在多轮中看了失败日志和任务代码后设计 | Opus 一次写成，只看了任务说明、菜单、接口和 KB 的 API |
| 用到的 KB 部分 | 每个任务都跑 `ArbiterKBSystem`（只用 core 物体），用 `kb.events` 和 `inside()`；另外按阶段用 `Detectors` 检测 pick、release、press | 只在 VideoUnmaskSwap 和 VideoRepick 中跑 KB，用 `believe_inside()` 和 grasp 事件；不用 `Detectors`；有自己的 inside 跟踪 |
| 按任务写的代码 | 约 290 / 585 行 | 约 620 / 1067 行 |
| 输出形式 | 状态和进度：路线、计数、物体身份、示范事件、Inside 概率、像素对照表；少数地方会写出下一个目标或预计到达时间 | 简短的状态，加上一条明确的 `NEXT: choose ..., point ...` |
| Luna 的角色 | 读状态，自己做判断 | 基本上照着 NEXT 做 |
| 结果（val / test） | 68/75，226/250 | 69/75，226/250 |
| 弱项 | VideoRepick 提前按按钮（test 上 12 次失败） | StopCube 等待卡死（test 上 13 次超时） |

结论：两者都是“用代码从感知状态算出任务进度”的 memory。opus 更进一步，把下一步的决策也写进了代码，所以它更像一个脚本化的规划器，Luna 只负责执行。
