@echo off
echo ====================================
echo 家庭医疗机构数据分析启动器
echo ====================================
echo.

echo [1/3] 检查Python环境...
python --version
if %errorlevel% neq 0 (
    echo 错误: 未找到Python!
    echo 请先安装Python 3.12或更高版本
    pause
    exit /b 1
)

echo.
echo [2/3] 运行数据分析...
python healthcare_analysis.py

if %errorlevel% neq 0 (
    echo.
    echo 分析过程出现错误!
    pause
    exit /b 1
)

echo.
echo [3/3] 打开分析结果...
start "" "Home Health Agency Cost Report\visualizations\index.html"

echo.
echo ====================================
echo 分析完成! 已自动打开HTML报告
echo ====================================
echo.
echo 其他文件位置:
echo - 图表: visualizations\*.png
echo - 文本报告: visualizations\analysis_summary.txt
echo.
pause
