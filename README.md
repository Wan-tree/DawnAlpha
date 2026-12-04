# QUANT

A 股量化研究工作区。目前保存日线数据说明，并将 Microsoft Qlib 作为上游依赖。行情数据保留在本地，不上传到此仓库。

## 获取项目

```bash
git clone --recurse-submodules <本仓库地址>
```

如果已经克隆了仓库，可以运行 `git submodule update --init --recursive` 获取 Qlib 源码。子模块固定在 Qlib v0.9.7 对应的提交。

## 数据

本地日线文件放在 `stock_daily/stock_daily_YYYY.parquet`；其字段、来源与口径见 [stock_daily/README.md](stock_daily/README.md)。逐日原始分片和复权因子分片也存放在本地。仓库只跟踪说明文档，不跟踪行情、分钟数据及实验产物。

当前项目没有提供数据下载脚本、Qlib 数据转换脚本或训练配置。克隆后需要自行准备合法的数据源；安装 Qlib 不会自动生成行情或交易信号。
