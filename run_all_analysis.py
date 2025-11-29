"""
=================================================================================
ECE-9063 Project - 完整分析管道主运行脚本
=================================================================================
作者：Healthcare Data Analysis Team
日期：2025-11-29
描述：按正确顺序执行所有分析模块，生成完整的项目输出

执行顺序：
1. healthcare_analysis.py      - 数据清洗和基础统计分析（9个可视化）
2. predictive_modeling.py      - 预测建模对比（1个可视化）
3. clustering_analysis.py      - K-Means聚类分析（1个可视化）
4. dbscan_outlier_detection.py - DBSCAN异常检测（1个可视化）

输出位置：
- PNG图表：Home Health Agency Cost Report/visualizations/
- 文本报告：Home Health Agency Cost Report/visualizations/
=================================================================================
"""

import subprocess
import sys
import time
import os
from pathlib import Path
from datetime import datetime


# 修复Windows控制台UTF-8编码问题
if sys.platform == 'win32':
    # 设置环境变量强制使用UTF-8
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    # 尝试设置控制台代码页为UTF-8
    try:
        os.system('chcp 65001 > nul 2>&1')
    except:
        pass


class AnalysisPipeline:
    """分析管道执行器"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.scripts = [
            {
                'name': '基础数据分析与可视化',
                'script': 'healthcare_analysis.py',
                'description': '数据清洗（50%阈值）+ 9个基础可视化图表',
                'outputs': [
                    '1_Annual_Trends_Analysis.png',
                    '2_Cost_Structure_Analysis.png',
                    '3_Geographic_Distribution_Analysis.png',
                    '4_Profitability_Analysis.png',
                    '5_Correlation_Analysis.png',
                    '6_Visit_Analysis.png',
                    '7_Episodes_Analysis.png',
                    '8_Institution_Type_Analysis.png',
                    'analysis_summary.txt'
                ]
            },
            {
                'name': '预测建模分析',
                'script': 'predictive_modeling.py',
                'description': '线性回归 vs 神经网络预测模型对比',
                'outputs': [
                    '9_Predictive_Models_Comparison.png',
                    'model_comparison.txt'
                ]
            },
            {
                'name': 'K-Means聚类分析',
                'script': 'clustering_analysis.py',
                'description': '识别4个州市场群组，55个州完整分类',
                'outputs': [
                    '10_KMeans_Clustering_Analysis.png',
                    'clustering_report.txt',
                    'state_clustering_results.csv'
                ]
            },
            {
                'name': 'DBSCAN异常检测',
                'script': 'dbscan_outlier_detection.py',
                'description': '密度聚类识别4个异常州（GU, NJ, NM, NY）',
                'outputs': [
                    '12_DBSCAN_Outlier_Detection.png',
                    'outlier_states_report.txt'
                ]
            }
        ]
        
        self.results = []
        self.start_time = None
        self.total_duration = 0
    
    def print_header(self):
        """打印标题"""
        print("\n" + "="*80)
        print("ECE-9063 PROJECT - 完整分析管道")
        print("Healthcare Data Analysis Pipeline")
        print("="*80)
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Python版本: {sys.version.split()[0]}")
        print(f"项目路径: {self.project_root}")
        print("="*80 + "\n")
    
    def print_step_header(self, step_num, total_steps, script_info):
        """打印步骤标题"""
        print("\n" + "─"*80)
        print(f"步骤 [{step_num}/{total_steps}]: {script_info['name']}")
        print("─"*80)
        print(f"📄 脚本: {script_info['script']}")
        print(f"📝 描述: {script_info['description']}")
        print(f"📊 输出: {len(script_info['outputs'])} 个文件")
        print("─"*80)
    
    def run_script(self, script_path):
        """执行单个脚本"""
        try:
            # 创建环境变量副本，设置UTF-8编码
            env = os.environ.copy()
            env['PYTHONIOENCODING'] = 'utf-8'
            
            # 使用subprocess运行Python脚本
            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=self.project_root,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',  # 替换无法编码的字符
                timeout=600,  # 10分钟超时
                env=env
            )
            
            # 打印脚本输出
            if result.stdout:
                print(result.stdout)
            
            if result.returncode == 0:
                return True, "成功"
            else:
                print(f"\n⚠️  脚本返回错误码: {result.returncode}")
                if result.stderr:
                    print(f"错误信息:\n{result.stderr}")
                return False, f"错误码 {result.returncode}"
                
        except subprocess.TimeoutExpired:
            return False, "超时（>10分钟）"
        except Exception as e:
            return False, str(e)
    
    def verify_outputs(self, outputs):
        """验证输出文件是否生成"""
        viz_dir = self.project_root / "Home Health Agency Cost Report" / "visualizations"
        missing = []
        found = []
        
        for output_file in outputs:
            file_path = viz_dir / output_file
            if file_path.exists():
                found.append(output_file)
            else:
                missing.append(output_file)
        
        return found, missing
    
    def run_all(self):
        """执行所有脚本"""
        self.start_time = time.time()
        self.print_header()
        
        total_steps = len(self.scripts)
        
        for idx, script_info in enumerate(self.scripts, 1):
            self.print_step_header(idx, total_steps, script_info)
            
            script_path = self.project_root / script_info['script']
            
            # 检查脚本是否存在
            if not script_path.exists():
                print(f"❌ 错误: 脚本文件不存在: {script_path}")
                self.results.append({
                    'step': idx,
                    'name': script_info['name'],
                    'status': 'FAILED',
                    'reason': '文件不存在',
                    'duration': 0
                })
                continue
            
            # 执行脚本
            print(f"\n🚀 正在执行...")
            step_start = time.time()
            
            success, message = self.run_script(script_path)
            
            step_duration = time.time() - step_start
            
            # 验证输出
            found, missing = self.verify_outputs(script_info['outputs'])
            
            # 记录结果
            result = {
                'step': idx,
                'name': script_info['name'],
                'status': 'SUCCESS' if success else 'FAILED',
                'reason': message,
                'duration': step_duration,
                'outputs_found': len(found),
                'outputs_total': len(script_info['outputs']),
                'missing_files': missing
            }
            self.results.append(result)
            
            # 打印结果
            if success:
                print(f"\n✅ 成功! 用时: {step_duration:.1f}秒")
                print(f"   输出文件: {len(found)}/{len(script_info['outputs'])} 个已生成")
                if missing:
                    print(f"   ⚠️  缺失文件: {', '.join(missing)}")
            else:
                print(f"\n❌ 失败! 原因: {message}")
                print(f"   用时: {step_duration:.1f}秒")
            
            # 短暂暂停，避免资源竞争
            if idx < total_steps:
                time.sleep(1)
        
        self.total_duration = time.time() - self.start_time
        self.print_summary()
    
    def print_summary(self):
        """打印执行摘要"""
        print("\n" + "="*80)
        print("执行摘要 - EXECUTION SUMMARY")
        print("="*80)
        
        success_count = sum(1 for r in self.results if r['status'] == 'SUCCESS')
        failed_count = len(self.results) - success_count
        
        print(f"\n总步骤: {len(self.results)}")
        print(f"✅ 成功: {success_count}")
        print(f"❌ 失败: {failed_count}")
        print(f"⏱️  总用时: {self.total_duration:.1f}秒 ({self.total_duration/60:.1f}分钟)")
        
        print("\n" + "─"*80)
        print("详细结果:")
        print("─"*80)
        
        for result in self.results:
            status_icon = "✅" if result['status'] == 'SUCCESS' else "❌"
            print(f"{status_icon} [{result['step']}] {result['name']}")
            print(f"    状态: {result['status']}")
            print(f"    用时: {result['duration']:.1f}秒")
            print(f"    输出: {result['outputs_found']}/{result['outputs_total']} 个文件")
            if result['missing_files']:
                print(f"    缺失: {', '.join(result['missing_files'])}")
            if result['status'] == 'FAILED':
                print(f"    原因: {result['reason']}")
            print()
        
        print("="*80)
        print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        if failed_count == 0:
            print("🎉 所有分析模块执行成功！")
            print("📂 输出位置: Home Health Agency Cost Report/visualizations/")
        else:
            print(f"⚠️  {failed_count} 个模块执行失败，请检查错误信息")
        
        print("="*80 + "\n")
        
        return success_count == len(self.results)


def main():
    """主函数"""
    try:
        pipeline = AnalysisPipeline()
        success = pipeline.run_all()
        
        # 返回适当的退出码
        sys.exit(0 if success else 1)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断执行 (Ctrl+C)")
        sys.exit(130)
    except Exception as e:
        print(f"\n\n❌ 致命错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
