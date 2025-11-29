"""
=================================================================================
ECE-9063 Project - Complete Analysis Pipeline Main Script
=================================================================================
Author: Healthcare Data Analysis Team
Date: 2025-11-29
Description: Execute all analysis modules in the correct order to generate complete project output

Execution Order:
1. healthcare_analysis.py      - Data cleaning and basic statistical analysis (9 visualizations)
2. predictive_modeling.py      - Predictive modeling comparison (1 visualization)
3. clustering_analysis.py      - K-Means clustering analysis (1 visualization)
4. dbscan_outlier_detection.py - DBSCAN outlier detection (1 visualization)

Output Location:
- PNG Charts: Home Health Agency Cost Report/visualizations/
- Text Reports: Home Health Agency Cost Report/visualizations/
=================================================================================
"""

import subprocess
import sys
import time
import os
from pathlib import Path
from datetime import datetime


# Fix Windows console UTF-8 encoding issue
if sys.platform == 'win32':
    # Set environment variable to force UTF-8
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    # Try to set console code page to UTF-8
    try:
        os.system('chcp 65001 > nul 2>&1')
    except:
        pass


class AnalysisPipeline:
    """Analysis pipeline executor"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.scripts = [
            {
                'name': 'Basic Data Analysis & Visualization',
                'script': 'healthcare_analysis.py',
                'description': 'Data cleaning (50% threshold) + 9 basic visualization charts',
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
                'name': 'Predictive Modeling Analysis',
                'script': 'predictive_modeling.py',
                'description': 'Linear Regression vs Neural Network prediction model comparison',
                'outputs': [
                    '9_Predictive_Models_Comparison.png',
                    'model_comparison.txt'
                ]
            },
            {
                'name': 'K-Means Clustering Analysis',
                'script': 'clustering_analysis.py',
                'description': 'Identify 4 state market groups, complete classification of 55 states',
                'outputs': [
                    '10_KMeans_Clustering_Analysis.png',
                    'clustering_report.txt',
                    'state_clustering_results.csv'
                ]
            },
            {
                'name': 'DBSCAN Outlier Detection',
                'script': 'dbscan_outlier_detection.py',
                'description': 'Density-based clustering identifies 4 outlier states (GU, NJ, NM, NY)',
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
        """Print header"""
        print("\n" + "="*80)
        print("ECE-9063 PROJECT - Complete Analysis Pipeline")
        print("Healthcare Data Analysis Pipeline")
        print("="*80)
        print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Python Version: {sys.version.split()[0]}")
        print(f"Project Path: {self.project_root}")
        print("="*80 + "\n")
    
    def print_step_header(self, step_num, total_steps, script_info):
        """Print step header"""
        print("\n" + "─"*80)
        print(f"Step [{step_num}/{total_steps}]: {script_info['name']}")
        print("─"*80)
        print(f"📄 Script: {script_info['script']}")
        print(f"📝 Description: {script_info['description']}")
        print(f"📊 Outputs: {len(script_info['outputs'])} files")
        print("─"*80)
    
    def run_script(self, script_path):
        """Execute a single script"""
        try:
            # Create environment variable copy, set UTF-8 encoding
            env = os.environ.copy()
            env['PYTHONIOENCODING'] = 'utf-8'
            
            # Run Python script using subprocess
            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=self.project_root,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',  # Replace characters that cannot be encoded
                timeout=600,  # 10 minute timeout
                env=env
            )
            
            # Print script output
            if result.stdout:
                print(result.stdout)
            
            if result.returncode == 0:
                return True, "Success"
            else:
                print(f"\n⚠️  Script returned error code: {result.returncode}")
                if result.stderr:
                    print(f"Error message:\n{result.stderr}")
                return False, f"Error code {result.returncode}"
                
        except subprocess.TimeoutExpired:
            return False, "Timeout (>10 minutes)"
        except Exception as e:
            return False, str(e)
    
    def verify_outputs(self, outputs):
        """Verify that output files are generated"""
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
        """Execute all scripts"""
        self.start_time = time.time()
        self.print_header()
        
        total_steps = len(self.scripts)
        
        for idx, script_info in enumerate(self.scripts, 1):
            self.print_step_header(idx, total_steps, script_info)
            
            script_path = self.project_root / script_info['script']
            
            # Check if script exists
            if not script_path.exists():
                print(f"❌ Error: Script file does not exist: {script_path}")
                self.results.append({
                    'step': idx,
                    'name': script_info['name'],
                    'status': 'FAILED',
                    'reason': 'File not found',
                    'duration': 0
                })
                continue
            
            # Execute script
            print(f"\n🚀 Executing...")
            step_start = time.time()
            
            success, message = self.run_script(script_path)
            
            step_duration = time.time() - step_start
            
            # Verify outputs
            found, missing = self.verify_outputs(script_info['outputs'])
            
            # Record result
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
            
            # Print result
            if success:
                print(f"\n✅ Success! Duration: {step_duration:.1f}s")
                print(f"   Output files: {len(found)}/{len(script_info['outputs'])} generated")
                if missing:
                    print(f"   ⚠️  Missing files: {', '.join(missing)}")
            else:
                print(f"\n❌ Failed! Reason: {message}")
                print(f"   Duration: {step_duration:.1f}s")
            
            # Short pause to avoid resource contention
            if idx < total_steps:
                time.sleep(1)
        
        self.total_duration = time.time() - self.start_time
        self.print_summary()
    
    def print_summary(self):
        """Print execution summary"""
        print("\n" + "="*80)
        print("Execution Summary - EXECUTION SUMMARY")
        print("="*80)
        
        success_count = sum(1 for r in self.results if r['status'] == 'SUCCESS')
        failed_count = len(self.results) - success_count
        
        print(f"\nTotal Steps: {len(self.results)}")
        print(f"✅ Success: {success_count}")
        print(f"❌ Failed: {failed_count}")
        print(f"⏱️  Total Duration: {self.total_duration:.1f}s ({self.total_duration/60:.1f}min)")
        
        print("\n" + "─"*80)
        print("Detailed Results:")
        print("─"*80)
        
        for result in self.results:
            status_icon = "✅" if result['status'] == 'SUCCESS' else "❌"
            print(f"{status_icon} [{result['step']}] {result['name']}")
            print(f"    Status: {result['status']}")
            print(f"    Duration: {result['duration']:.1f}s")
            print(f"    Outputs: {result['outputs_found']}/{result['outputs_total']} files")
            if result['missing_files']:
                print(f"    Missing: {', '.join(result['missing_files'])}")
            if result['status'] == 'FAILED':
                print(f"    Reason: {result['reason']}")
            print()
        
        print("="*80)
        print(f"Completion Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        if failed_count == 0:
            print("🎉 All analysis modules executed successfully!")
            print("📂 Output location: Home Health Agency Cost Report/visualizations/")
        else:
            print(f"⚠️  {failed_count} module(s) failed, please check error messages")
        
        print("="*80 + "\n")
        
        return success_count == len(self.results)


def main():
    """Main function"""
    try:
        pipeline = AnalysisPipeline()
        success = pipeline.run_all()
        
        # Return appropriate exit code
        sys.exit(0 if success else 1)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  User interrupted execution (Ctrl+C)")
        sys.exit(130)
    except Exception as e:
        print(f"\n\n❌ Fatal error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
