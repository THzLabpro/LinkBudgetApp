# LinkBudgetApp

毫米波与太赫兹通信链路预算桌面工具（Windows 便携版 + Python 源码）。在同一页面配置两端射频与天线参数，支持单向或双向链路计算，求解链路余量、所需发射功率/天线尺寸、最高支持速率或最大通信距离，并导出中文 Excel 预算表与扫描结果包。

## 快速开始（Windows 免安装）

1. 在本仓库 [Releases](https://github.com/THzLabpro/LinkBudgetApp/releases) 页面下载 `LinkBudgetApp_Windows_Portable.zip`。
2. 完整解压到本地目录，保持 `LinkBudgetApp.exe`、`_internal` 和 `设备库` 在同一目录中。
3. 双击 `LinkBudgetApp.exe` 启动。

界面基本用法：

1. 启动时显示空白方案；可点击左上角「打开方案 → 示例」加载 **110 GHz 地面示例**、**220 GHz 地面示例** 或 **E 波段设备** 快速熟悉界面。
2. 在「两端」页设置 A、B 两端的平台、海拔、天线和射频参数；未填项会原位标红，点「还差 N 项」可逐个定位。
3. 点击「计算」查看各频点逐项预算；点击「导出 Excel」导出完整预算表，或切换到「扫描」「选频」页比较距离、口径、指向误差与天气影响。
4. 自建器件可按 [设备库/录入说明.md](设备库/录入说明.md) 写入 JSON 放入 `设备库/` 目录，界面中点「从设备库选…」即可调用。

## 从源码运行与命令行模式

建议使用 Python 3.10+：

```powershell
pip install -r requirements.txt
python run_app.py
```

命令行批处理示例（打包后的 `LinkBudgetApp.exe` 同样支持）：

```powershell
python run_app.py --preset synthetic --excel .\110GHz示例.xlsx
python run_app.py --preset thz220 --save-case .\220GHz地面方案.json --excel .\220GHz示例.xlsx
python run_app.py --open .\220GHz地面方案.json
python run_app.py --case .\220GHz地面方案.json --excel .\预算结果.xlsx
python run_app.py --check-device .\设备库\EH-8010FX.json --frequency 73,83
```

参数扫描与默认水平网格说明见 [FREQUENCY_OPTIMIZATION_RUN.md](FREQUENCY_OPTIMIZATION_RUN.md)。

## 传播与噪声模型

- **大气剖面**：默认采用 ITU-R P.835-7 分层大气，按地面站海拔与纬度计算温度、气压、水汽与背景亮温。
- **气体吸收**：采用 ITU-R P.676-13 逐谱线法（随程序附带氧气 44 条、水汽 35 条谱线表）。
- **雨雾衰减**：分别采用 ITU-R P.838-3 与 ITU-R P.840-9，200 GHz 以上结果明确标注工程外推。
- **几何与噪声**：球面分层射线跟踪与曲率/第一 Fresnel 区净空检查；接收机输入功率以天线口面扣除接收馈线损耗为参考面，一致计算 SNR、余量、C/N₀ 与 G/T。

## 本地测试与自行打包

```powershell
python -m pytest tests -q
.\build_portable.ps1
```

打包脚本会在 `dist_metrics/` 下生成便携目录 `LinkBudgetApp/` 和压缩包 `LinkBudgetApp_Windows_Portable.zip`。
