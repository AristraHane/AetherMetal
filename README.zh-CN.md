<!-- Copyright (c) 2026 @hane.fly -->
<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# AetherMetal

**AetherMetal 是基于 Mesa Turnip 的 iOS 原生 Metal 驱动，面向高通 Adreno GPU。支持 Metal 3 和 Metal 4，GPU 家族最高支持 Apple7，提供光线追踪、网格着色器和 Tile 着色器。**

[English](README.md) · [功能](docs/FEATURES.md) · [构建](docs/BUILDING.md) · [测试](docs/TESTING.md) · [移植](docs/PORTING.md) · [上游设计文档](docs/upstream/METAL.md)

当 GPU 是 Adreno 而不是苹果自家 GPU 时，`Metal.framework` 加载的就是它。它用 Mesa 的 ir3 编译器把 Metal 的中间代码（AIR）直接编译成 Adreno 机器码，用静态链接进来的 Mesa Turnip（freedreno）录制命令，中间不经过 SPIR-V，也没有 Vulkan 转译层。在我们的手机上，整个 iOS 27 都由它绘制：桌面、Core Animation、Core Image、Metal Performance Shaders，以及 OpenGL ES 应用。

本项目移植并扩展自 [yzddmr6/onepluspad-2pro-macos](https://github.com/yzddmr6/onepluspad-2pro-macos) 的 **TurnipMetal**，它让 macOS 跑在了 Adreno 830 平板上。架构是上游的；这里把它搬到 iOS 和 Adreno 840，并补上了上游明确不支持的那部分 Metal。

> [!IMPORTANT]
> 它不是 App，也不能装到 iPhone 上。它是给运行在骁龙硬件上的 XNU 系统用的驱动，需要内核提供[移植文档](docs/PORTING.md)里描述的 GPU 接口。我们内核的板级部分（上电、固件、页表、命令环）不在本仓库里。

## 相比上游多了什么

上游 v0.15.0（提交 `99d7077`）与本仓库对比：

| | 上游 TurnipMetal | AetherMetal |
| --- | --- | --- |
| 系统 | macOS 27 | iOS 27（arm64e） |
| GPU | Adreno 830（骁龙 8 至尊版） | Adreno 840（第五代骁龙 8 至尊版，SM8850） |
| GPU 家族 | Apple 1–3、Mac 1–2、Common 1–3 | **Apple 1–7、Mac 1–2、Common 1–3、Metal 3 和 Metal 4** |
| Metal 4 接口 | 无 | 命令队列、参数表、计算与渲染通道、编译与归档、时间戳、稀疏资源、纹理视图池、张量和机器学习编码 |
| 光线追踪 | 无 | 加速结构、相交函数、ray query、包围盒、更新、压缩 |
| 网格着色器 | 无 | object 与 mesh 函数、间接绘制 |
| Tile 着色器、imageblock、光栅顺序组 | 仅可编程混合 | 支持 1×、2×、4×、8× 的多层图像块与 Tile 着色 |
| 函数指针、动态库、二进制函数 | 无 | 支持 |
| 间接命令缓冲 | 由 CPU 编码 | CPU 或 GPU 编码 |
| 稀疏纹理、时间戳计数器、顶点放大、可编程采样位置 | 无 | 支持 |
| SIMD 组矩阵、拉取式插值、重心坐标、64 位缓冲原子操作 | 无 | 支持 |
| OpenGL ES | 无（macOS 上是 OpenGL） | OpenGL ES 1–3，走系统自带的渲染器 |

细节和已知限制都写在[功能文档](docs/FEATURES.md)里。

## 现状

以下结果只来自一台设备：小米 17 Pro（SM8850，Adreno 840），iOS 27.2.1，自行编译的 XNU 内核。

- [最新真机测试](docs/TESTING.md#gen8-driver-validation)使用系统驱动并开启可选测试，**135 项图形测试全部通过**。此前使用[内嵌驱动](tests/app)时也通过了全部 135 项。
- 针对 Adreno 840，驱动合并常量读取、复用采样器描述符，只为显式绑定的顶点槽位写入状态，并将适合的临时渲染目标保留在片上内存中。编译器保留缓冲区偏移的符号和严格浮点模式下的矩阵累加顺序。
- 在符合条件的绘制中，编译器和驱动会共享从短内联缓冲区算出的偏移。对于稀疏归约，编译器可以先用开销较低的条件筛选候选项，再按原顺序检查第二个条件并累加。详见[渲染编译器测试](docs/TESTING.md#render-compiler-checks)。
- Gen8 编译器会简化满足条件的片元循环退出判断。应用允许时，较大的可写 2D 纹理可以采用 GPU 无损压缩布局。[纹理传输测试](docs/TESTING.md#texture-transfers)会核对像素内容和行尾填充。
- 在 Gen8 上，部分使用多个颜色附件的渲染过程可以让每块片上内存容纳更多像素。计算内核使用网格坐标时，编译器可以为完整线程组生成专用代码。[网格坐标测试](docs/TESTING.md#compute-grid-positions)覆盖直接派发、间接派发和末尾不完整的线程组。
- 在 Gen8 上，编译器可以合并遍历同一区间的两个独立加权求和循环。对于部分密集采样纹理的片元着色器，驱动会减小每批派发的波次数量。当整数常量能确定整个执行路径时，计算着色器编译器会跳过小型算术函数中用不到的分支。详见[编译器测试](docs/TESTING.md#render-compiler-checks)。
- [26 项 Metal 4 测试](docs/TESTING.md#metal-4)全部通过，包括命令分配器复用、特化和拼接函数归档、光追结构换地址恢复、多重采样 Tile 着色、内联张量及三个机器学习网络。
- [接口检查](docs/TESTING.md#metal-4-interface-inventory)覆盖 15 个类的 278 个入口，其中 239 个由驱动实现，39 个继承自 Metal。这项统计包含私有接口，不能用来衡量完整兼容度。
- **OpenGL ES 测试 70 项全部通过**（那个测试程序还没有放进本仓库）。
- 整个系统都跑在这个驱动上：桌面、控制中心、相机、照片、地图、Safari、视频。
- [参数绑定](docs/TESTING.md#stage-arguments)在高位稀疏绑定、清除高位时的 CPU 编码耗时分别下降 6.09%、10.72%。顶点和片元阶段共享表时增加 0.87%。每项取同一 CPU 核心上六组配对变化的中位数。
- 随后单独测试了[编码阶段的资源引用优化](docs/TESTING.md#encoding-and-resource-lifetimes)。按同一 CPU 核心配对后，5 项负载的 CPU 耗时中位降幅为 6.44% 至 16.96%，交换顺序后为 7.51% 至 14.93%。
- 在 [8× MSAA Tile 测试](docs/TESTING.md#reusing-tile-scratch-storage)中，同一编码器第二次调度复用了 16,220,160 字节暂存空间。目标尺寸为 517 × 299 像素时，该次调用的 CPU 耗时中位数从 950.86 降至 10.60 微秒。
- 冷、热两轮均通过 [18 个内存操作内核](docs/TESTING.md#runtime-byte-counts)，其中 16 个在运行时指定复制、填充或移动的字节数。
- [FP16 矩阵乘加](docs/TESTING.md#fp16-matrix-timing)将同一行的两个半精度元素打包交换。新旧编译器各测六轮热态，按 1×1、2×2、2×4 排列 8×8 输出块时，GPU 中位耗时分别下降 0.11%、1.48%、4.40%。CPU 端往返耗时中位数变化均小于 0.2%。
- 单精度 1,074 GFLOPS，半精度 3,513 GFLOPS；三角形 17.75 亿/秒；填充 429 亿像素/秒，开不开混合都一样。

### 已知限制

- [**Metal 4**](docs/FEATURES.md#metal-4) 暂不支持硬件性能采样和条件式 Tile 调度。机器学习测试覆盖三个固定形状的小型网络。
- **最高声明 Apple7**。有损纹理压缩尚不可用。[8× MSAA](docs/FEATURES.md#8-msaa-on-adreno-840) 已在每像素不超过 64 位的多种格式上通过测试，[示例着色器](tests/app/shaders/split8.metal) 可把 RGBA32Float 或 RGBA32Uint 拆到两个 RG32 附件。需要应用显式使用这种布局，单张 128 位附件暂不支持 8×。
- **只在一台设备、一个系统版本上验证过**。上游支持的 Adreno 830 没有用这些改动测试过。
- 在 Adreno 840 的同机热态对照中，[Metal 4 命令提交至收到回调](docs/TESTING.md#submission-latency)的往返耗时从 66.67 微秒降至 **33.91 微秒**，计时包含编码和回调处理。
- [256 字节缓冲区测试](docs/FEATURES.md#measured)每轮耗时 0.19～0.25 毫秒，包含分配缓冲区、编码、提交和等待完成回调。
- 没有和 iPhone 做过对比；上面的数字只说明驱动能跑到多少，不代表排名。

## 工作原理

结构图见[英文版](README.md#how-it-works)。应用进程里是驱动和作为库链接的 Turnip，系统的 Metal 编译服务里是编译插件，内核负责内存、时间线和调度。上游的原则照旧：每个事实只有一个主人；系统或 Mesa 已有的不重写；**做不到的就点名拒绝**，绝不悄悄忽略。

| 目录 | 内容 |
| --- | --- |
| `userland/metal/driver` | Metal 的对象：资源、编码器、管线、冲突跟踪 |
| `userland/metal/backend` | 用 Turnip 把要画的东西变成 Adreno 命令 |
| `userland/metal/compiler` | 把 Metal 着色器编译成 Adreno 机器码 |
| `userland/metal/mesa` | 对固定版本 Mesa 的补丁 |
| `drivers/soc/gpu/Sm8750Gpu/core` | 内核一侧：内存、时间线、调度 |
| `ports/xnu-sm8850` | 上述核心接到我们内核上的代码，可作移植参考 |
| `tests` | 测试程序、上游的一致性用例、主机测试 |

想看这里改了什么，把上游的 `99d7077` 检出到本仓库旁边，运行 `git diff --no-index ../onepluspad-2pro-macos/userland/metal userland/metal`（`drivers/soc/gpu/Sm8750Gpu/core` 同理）。

驱动包、其中的类和内核公布的名字沿用上游的 `TurnipMetal`：它们是驱动、系统和内核之间的接口。

## 构建

需要 Apple 芯片的 Mac 和 Xcode：

```bash
xcode-select -p && brew install llvm cmake bison glslang
./build.py setup        # 下载固定版本的 Mesa 和 LLVM 到 .cache
./build.py all          # 生成 build/TurnipMetal.bundle
```

各步骤的说明见[构建文档](docs/BUILDING.md)。

## 致谢

感谢设计并写出 TurnipMetal 的 [yzddmr6](https://github.com/yzddmr6/onepluspad-2pro-macos) 与贡献者；感谢 [Mesa](https://mesa3d.org/) 与 freedreno 开发者，最难的部分由 Turnip 和 ir3 完成；感谢 [LLVM](https://llvm.org/)；也感谢 [NOTICE](NOTICE) 中列出的内核部分与补丁的作者：Shad0w23333、UniXNU、Leo Zhang、HuJK、Thxsry 等。

## 许可证

[BSD-2-Clause-Patent](LICENSE)；内核部分和 Mesa 补丁为 MIT，以每个文件的 SPDX 行为准。本仓库不含苹果或高通的文件。

本项目与苹果、高通、小米、Mesa 项目及上游 TurnipMetal 均无隶属关系。
