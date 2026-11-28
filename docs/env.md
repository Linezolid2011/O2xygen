# O₂xygen 环境与气候工作流依赖

本文以实际验证过的**原生 Windows 主路径**和 WSL2 参考构建为准。气候引擎是独立工作进程，
**主程序不增加 FastAPI、SciPy、psutil、Qt 或 SBDART 依赖**。

## 1. 主程序

| 项目 | 配置 |
|---|---|
| 项目目录 | `D:\test3\o2xygen` |
| Python | 3.13.15，`.venv/Scripts/python.exe` |
| NumPy | 2.5.5 |
| REBOUND | 5.2.2 |
| Web 服务 | Python 标准库 `http.server` / `ThreadingHTTPServer` |
| 测试（开发用） | pytest、Playwright |
| 运行时 Python 包 | `numpy>=2.0`；REBOUND 单独安装 |

常用命令（PowerShell，项目根目录）：

```powershell
.\.venv\Scripts\python.exe server\app.py
.\.venv\Scripts\python.exe -m pytest -q
node --check web\js\main.js
```

用户世界位于 `data/worlds/<name>/<name.oxygen`，可用 `O2YGEN_WORLDS_DIR`
覆盖。MIST、MIST III、WDCool、Hipparcos 等参考资料在 `.data`。

## 2. ExoPlaSim / WSL2 构建环境

| 项目 | 配置 |
|---|---|
| WSL | WSL2，发行版 `Ubuntu` |
| Ubuntu | 26.04.1 LTS (resolute) |
| ExoPlaSim 源目录 | `D:\test3\ExoPlaSim-master` |
| Python | 3.14.4 |
| GNU Fortran / GCC / G++ | 15.2.0 |
| OpenMPI | 5.0.10 |
| Meson | 1.10.1 |
| Ninja | 1.13.2 |
| NumPy / SciPy | 2.3.5 / 1.16.3 |
| Matplotlib | 3.10.7 |
| BLAS / LAPACK | 3.12.1 |
| 隔离 Python 环境 | `D:\test3\o2xygen\.climate-venv`（gitignored） |
| 隔离环境中的 REBOUND | 5.2.3 |

源包 `setup.py` 标为 3.4.0，`pyproject.toml` 标为 3.4.2；应同时记录这个
元数据差异，而不是把两个值混成一个未经核对的“官方版本”。本地下载包
`ExoPlaSim-master.zip` 解压到上述源目录，未用 PyPI 的 exoplasim 覆盖它。

Ubuntu 包安装使用 `apt-get update && apt-get install`；实际安装过
`meson ninja-build python3-matplotlib python3-venv python3-pip`。编译不依赖
CMake：ExoPlaSim 使用自己的 `configure.sh` / `compile.sh`。

隔离环境创建与 rebound 安装：

```bash
python3 -m venv --system-site-packages /mnt/d/test3/o2xygen/.climate-venv
/mnt/d/test3/o2xygen/.climate-venv/bin/pip install \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple rebound
```

`--system-site-packages` 只用于复用 Ubuntu 的 NumPy/SciPy/Matplotlib；
rebound 安装在隔离环境，不改主 `.venv`。

## 2A. 原生 Windows 气候环境（当前 worker 默认路径）

PowerShell 能直接启动 WSL，但 Windows Python 子进程调用 `wsl.exe` 在本机返回
`Wsl/E_ACCESSDENIED`；因此当前 worker **不依赖 Python→WSL**，而是在 Windows
直接运行同一套 ExoPlaSim/PlaSim 源码编译出的原生可执行文件。WSL 配置保留作
跨平台参考，不是本机运行的必要条件。

| 项目 | 实际配置 |
|---|---|
| MSYS2 | `D:\test3\msys2`，installer 2026-09-27 |
| 编译环境 | UCRT64，不用 Windows MPI；`NPRO=1` / `mpimod_stub` |
| GNU Fortran / GCC | 16.2.0 |
| binutils | 2.47-5 |
| Make / coreutils | 4.4.1 / 9.0-1 |
| 调试器（仅诊断） | GDB 18.1 |
| 隔离 Python | `D:\test3\o2xygen\.climate-venv-win`（gitignored） |
| Python | 3.13.15 |
| NumPy / SciPy | 2.5.5 / 1.18.1 |
| REBOUND / Matplotlib | 5.2.3 / 3.11.2 |
| Meson / Ninja | 1.12.1 / 1.13.2 |

隔离环境安装：

```powershell
python -m venv .climate-venv-win
.\.climate-venv-win\Scripts\python.exe -m pip install `
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple `
  numpy scipy rebound matplotlib meson ninja
```

原生 forcing、多星辐射和 Windows 兼容修改随仓库保存在
`patches/exoplasim-o2xygen.patch`。先在 **ExoPlaSim-master 根目录**应用补丁，
再编译；worker 会检查关键补丁标记，未打补丁时拒绝静默运行普通 Kepler 强迫：

```powershell
Set-Location D:\test3\ExoPlaSim-master
git apply --check D:\test3\o2xygen\patches\exoplasim-o2xygen.patch
git apply D:\test3\o2xygen\patches\exoplasim-o2xygen.patch
Set-Location D:\test3\o2xygen
```

原生配置、编译和部署：

```powershell
D:\test3\msys2\usr\bin\bash.exe -lc "export PATH=/ucrt64/bin:/usr/bin:/bin; cd /d/test3/ExoPlaSim-master/exoplasim && ./configure.sh && ./compile.sh -n 1 -p 8 -r T21 -v 10"
Copy-Item -Force D:\test3\ExoPlaSim-master\exoplasim\plasim\bin\most_plasim_t21_l10_p1.x `
  D:\test3\ExoPlaSim-master\exoplasim\plasim\run\most_plasim_t21_l10_p1.x.exe
```

当前科学验收使用 `./compile.sh -d -n 1 -p 8 -r T21 -v 10` 的 debug 构建，
以便捕获浮点异常和精确行号；它不是性能基准。MSYS 的 `.x`/`.x.exe` 同名
规则可能使 `compile.sh` 最后一步复制失败，所以上面显式从 `plasim/bin`
部署刚编译的产物，避免误用旧二进制。

本机 MSYS2 的 pacman 没有展开 GCC/binutils 包中的硬链接。已按包内 `link to`
记录补建 25 个链接，包括 `gcc.exe`、`ld.exe`、`liblto_plugin.dll` 等；没有
修改 ACL、所有者或系统执行策略。若重装工具链，应检查：

```powershell
Test-Path D:\test3\msys2\ucrt64\bin\ld.exe
Test-Path D:\test3\msys2\ucrt64\lib\gcc\x86_64-w64-mingw32\16.2.0\liblto_plugin.dll
```

`pumax_stub.c` 的 Windows 资源诊断改用 `GetProcessTimes` 和
`GetProcessMemoryInfo`；这只影响资源统计，不是气候状态输入。ExoPlaSim
初始化、restart 复制等路径操作改用 Python `shutil`/原生路径，避免 Windows
shell 和长路径差异。

### pyfft 与后处理

pyburn 后处理需要 `exoplasim.pyfft`；纯 Python 后处理不需要 Linux `burn7.x`。
已生成 `exoplasim/pyfft.cp313-win_amd64.pyd`。重建时需要：

```powershell
New-Item -ItemType Directory -Force D:\test3\o2xygen\tmp\msys-tmp
$env:TEMP = 'D:\test3\o2xygen\tmp\msys-tmp'
$env:TMP = $env:TEMP
$env:PATH = 'D:\test3\o2xygen\.climate-venv-win\Scripts;D:\test3\msys2\ucrt64\bin;D:\test3\msys2\usr\bin;' + $env:PATH
$env:PYTHONPATH = 'D:\test3\ExoPlaSim-master'
D:\test3\o2xygen\.climate-venv-win\Scripts\python.exe D:\test3\o2xygen\tmp\build_pyfft_win.py
```

Python 3.13 加载该扩展时还要求显式
`os.add_dll_directory(r'D:\test3\msys2\ucrt64\bin')`；worker driver 已包含。
只设置 PATH 不足以保证 `.pyd` 的 Fortran DLL 解析。Meson 的临时目录也不能
依赖本机系统 TEMP 的权限，故上面显式使用项目内目录。

## 3. 运行路径与环境变量

WSL 中需要让原生包和主项目包同时可导入：

```bash
export PYTHONPATH=/mnt/d/test3/ExoPlaSim-master:/mnt/d/test3/o2xygen/src
export OMP_NUM_THREADS=1
/mnt/d/test3/o2xygen/.climate-venv/bin/python your_driver.py
```

若 WSL 默认用户是 root，MPI 测试可临时加：

```bash
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
```

这些 root 兼容变量不是生产环境推荐权限策略；正式 worker 应尽量以普通
Linux 用户运行，并限制可写目录。T21 的 32 个纬带必须能被 MPI 进程数整除；
本次基准使用 2 个 MPI 进程。

## 4. 中国大陆网络与代理

- Python 包下载实际使用了清华镜像：
  `https://pypi.tuna.tsinghua.edu.cn/simple`。
- Ubuntu 官方软件源本次可直连；如速度慢，可改用现有镜像源。
- 其它国际资源不可达时，使用本机 Clash 配置中的实际代理地址和端口，
  通过 `HTTP_PROXY` / `HTTPS_PROXY` 指定；**不要把未知端口号写死在项目里**。
- 构建环境、编译器生成的可执行文件和运行检查点都保留在本地，不需要
  每次重新下载。

## 5. 原生修改与模型边界

当前对 `ExoPlaSim-master/exoplasim/plasim/src/radmod.f90` 的修改用于：

- 读取不可变、按原生 `nstep` 定位的 `#O2XYGEN_FORCING_V1` 分段文件；
- 用外部 N 体网格 zenith cosine、逐星 W/m²、逐星 <0.75 μm 光谱分带；
- 每颗星分别执行原生短波计算并累加 `dfu/dfd/dswfl`，长波只计算一次；
  每颗星计算前清零通量并恢复反照率，避免夜半球和上一颗恒星的状态污染；
- 文件 `start_step` 与 PlaSim 内部 `nstep` 通过本次原生起始步锚点换算：
  `target = start_step + nstep - native_start`，不使用内部历法年；
- 每段结束后使用原生 restart，下一段用相同起始步号继续；`finish()` 后
  不足标准段长的 committed 历史可运行真实的短尾段，不会永久等待；
- Windows Fortran 的 forcing 使用相对原生工作目录的 `../forcing.txt`，
  避免长绝对路径失败；Python 侧仍校验绝对路径和 SHA-256；
- 外部 forcing 下旧单轨道诊断的 `eccf` 只设中性值 1，避免 `1/sqrt(eccf)`
  除零；真实逐星辐照始终来自 N 体的 `L/(4πd²)`，不做二次距离衰减。

协议头部：

```text
#O2XYGEN_FORCING_V1 <nlat> <nlon> <nstars> <start_step>
```

每个数据行包含：绝对秒计数、逐星逐格 mu、逐星通量、逐星短波比例。
外部通量已经是 `L/(4πd²)`，所以调用短波时令 `gdist2=1`，避免重复距离衰减。
不得再用 ExoPlaSim 的 Kepler 轨道年或“每年固定天数”代替 N 体时间。

restart 是 Fortran unformatted 顺序记录。恢复时保持相同分辨率、层数、
精度、编译器、字节序和原生可执行文件；不能只复制 restart 而丢失 forcing
分段、起始步号和配置哈希。

## 6. 可选组件

- **SBDART**：第一版不需要。原生 GCM、辐射、降水、顶层净辐射和 NPZ
  输出都不依赖它；只有后续高分辨率光谱/独立辐射校验再考虑。
- **Koppenpasta**：作为柯本分类算法参考，不作为气候动力核依赖。
- **netCDF4 / HDF5**：第一版用 NPZ，故不要求安装。
- **Sonora**：不是地球型全海洋 PlaSim 的依赖；用于适用的亚恒星一维
  大气结构/光谱，不能直接替代三维 GCM。

## 7. 已完成的实际验证

- Ubuntu 原生 gfortran/OpenMPI 编译成功。
- T21、10 层、2 MPI 进程的全海洋基准成功，产生
  `tmp/climate-baseline/MOST.00000.npz`。
- 已读取原生 `ua/va/ta/ts/pr/ntr/evap`，纬度为北到南的 32 个 Gaussian
  点，经度为 64 个等间距点；输出数组使用原生分辨率。
- Windows UCRT64 单进程原生编译成功；多星和单星对照的 48 步分段均产生
  原生 restart、有限 NPZ 字段和统计 JSON。
- 第二段从 `start_step=48` 和第一段 restart 连续运行到 `native_step=96`；
  forcing、restart、NPZ 均带 SHA-256，不是重新冷启动的假连续段。
- 实时 EvolutionJob 的 2 天 N 体任务已产生并消费 2 个原生段；另一项暂停/
  取消测试把未提交 journal 尾部从 seq 50 截到 seq 42，随后真实短尾段
  drain 完成。不到一个原生步的亚步滞后允许存在并明确显示，不能补帧伪造。
- `ts/pr/ntr/evap` 的 NPZ 布局为 `(time,lat,lon)`，`ua/va` 为
  `(time,level,lat,lon)`。`pr` 与 `evap` 是液态水当量深度 `m/s`，换算
  mm/日必须乘 `86400*1000`；净水量使用 `pr-evap`，缺 evap 不补零。
- 统计 bin 只是秒数簿记，不是物理月/年。窗口覆盖、能量漂移、水收支、
  分类 readiness 与 climate equilibrium 分别报告；短时间冷启动输出不得
  用来宣称平衡或 Köppen 分类。分类参考仅是 simplified Koppen-like，不是
  完整 Koppenpasta，也不替代动力学验证。
- 完整 Python 回归为 `190 passed`；真实 Edge/Playwright 验证通过五类变量、
  2048 格点、顶层减近地层风切变、双时钟、水收支/分类状态、非气候天体
  自动收起及模式切换，控制台无错误。截图：`tmp/climate-ui.png`。
- 运行时必须继续保留：外部步号/时间对齐、能量和水分诊断、暂停/取消时
  不发布未提交未来帧。不得以“进程返回 0”替代这些科学验收。
