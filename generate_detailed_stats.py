"""
快速统计摘要生成器
生成更多详细的统计信息
"""

import pandas as pd
import numpy as np
from pathlib import Path

def generate_detailed_stats():
    """生成详细统计信息"""
    
    print("="*80)
    print("生成详细统计摘要...")
    print("="*80)
    
    # Use script's directory
    script_dir = Path(__file__).parent
    base_path = script_dir / 'Home Health Agency Cost Report'
    
    # 加载数据
    print("\n加载数据...")
    data_2020 = pd.read_csv(base_path / '2020' / 'CostReporthha_Final_20.csv', low_memory=False)
    data_2021 = pd.read_csv(base_path / '2021' / 'CostReporthha_Final_21.csv', low_memory=False)
    data_2022 = pd.read_csv(base_path / '2022' / 'CostReporthha_Final_22.csv', low_memory=False)
    
    data_2020['Year'] = 2020
    data_2021['Year'] = 2021
    data_2022['Year'] = 2022
    
    combined = pd.concat([data_2020, data_2021, data_2022], ignore_index=True)
    
    output_path = base_path / 'visualizations' / 'detailed_statistics.txt'
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("家庭医疗机构成本报告 - 详细统计信息\n")
        f.write("="*80 + "\n\n")
        
        # 1. 年度对比
        f.write("【1】年度对比分析\n")
        f.write("-"*80 + "\n")
        
        for year in [2020, 2021, 2022]:
            year_data = combined[combined['Year'] == year]
            cost_data = year_data[year_data['Total Cost'] > 0]
            visit_data = year_data[year_data['Total, Medicare Title XVIII Visits'] > 0]
            
            f.write(f"\n{year}年:\n")
            f.write(f"  - 记录数: {len(year_data):,}\n")
            f.write(f"  - 有效成本记录: {len(cost_data):,}\n")
            f.write(f"  - 总成本: ${cost_data['Total Cost'].sum()/1e9:.2f}B\n")
            f.write(f"  - 平均成本: ${cost_data['Total Cost'].mean():,.2f}\n")
            f.write(f"  - Medicare访问量: {visit_data['Total, Medicare Title XVIII Visits'].sum()/1e6:.2f}M\n")
            f.write(f"  - 平均访问量: {visit_data['Total, Medicare Title XVIII Visits'].mean():,.0f}\n")
        
        # 2. 州排名(多维度)
        f.write("\n\n【2】各州排名分析\n")
        f.write("-"*80 + "\n")
        
        # 按机构数量
        f.write("\nTOP20州 - 按机构数量:\n")
        state_count = combined.groupby('State Code')['Provider CCN'].count().sort_values(ascending=False).head(20)
        for i, (state, count) in enumerate(state_count.items(), 1):
            f.write(f"  {i:2d}. {state}: {count:,} 个机构\n")
        
        # 按总成本
        f.write("\nTOP20州 - 按总成本:\n")
        cost_data = combined[combined['Total Cost'] > 0]
        state_cost = cost_data.groupby('State Code')['Total Cost'].sum().sort_values(ascending=False).head(20) / 1e9
        for i, (state, cost) in enumerate(state_cost.items(), 1):
            f.write(f"  {i:2d}. {state}: ${cost:.2f}B\n")
        
        # 按Medicare访问量
        f.write("\nTOP20州 - 按Medicare访问量:\n")
        visit_data = combined[combined['Total, Medicare Title XVIII Visits'] > 0]
        state_visits = visit_data.groupby('State Code')['Total, Medicare Title XVIII Visits'].sum().sort_values(ascending=False).head(20) / 1e6
        for i, (state, visits) in enumerate(state_visits.items(), 1):
            f.write(f"  {i:2d}. {state}: {visits:.2f}M 次\n")
        
        # 3. 机构类型分析
        f.write("\n\n【3】机构控制类型详细分析\n")
        f.write("-"*80 + "\n")
        
        control_type_map = {
            '2': '政府', '3': '非营利', '4': '营利-个人',
            '5': '营利-公司', '6': '营利-合伙', '9': '其他'
        }
        
        combined['Control_Type_Name'] = combined['Type of Control'].astype(str).map(
            lambda x: control_type_map.get(x, '未知')
        )
        
        type_stats = combined.groupby('Control_Type_Name').agg({
            'Provider CCN': 'count',
            'Total Cost': lambda x: x[x > 0].sum() / 1e9,
            'Total, Medicare Title XVIII Visits': lambda x: x[x > 0].sum() / 1e6
        })
        
        f.write("\n各类型统计:\n")
        for idx, row in type_stats.iterrows():
            f.write(f"\n{idx}:\n")
            f.write(f"  - 机构数量: {row['Provider CCN']:,}\n")
            f.write(f"  - 总成本: ${row['Total Cost']:.2f}B\n")
            f.write(f"  - Medicare访问量: {row['Total, Medicare Title XVIII Visits']:.2f}M\n")
        
        # 4. 成本组成详细分析
        f.write("\n\n【4】成本组成详细分析\n")
        f.write("-"*80 + "\n")
        
        cost_components = {
            '护理成本(RN)': 'Skilled Nursing Care-RN, Cost',
            'LPN护理': 'Skilled Nursing Care-LPN, Cost',
            '物理治疗': 'Physical Therapy, Cost',
            '物理治疗助理': 'Physical Therapy Asst, Cost',
            '职业治疗': 'Occupational Therapy, Cost',
            '职业治疗助理': 'Occupational Therapy Asst, Cost',
            '语言治疗': 'Speech-Language-Path, Cost',
            '医疗社会服务': 'Medical Social Service, Cost',
            '家庭护理': 'Home Health Aide, Cost'
        }
        
        f.write("\n各服务项平均成本:\n")
        cost_data = combined[combined['Total Cost'] > 0]
        total_avg = 0
        for name, col in cost_components.items():
            if col in cost_data.columns:
                avg_cost = cost_data[col].mean()
                f.write(f"  - {name}: ${avg_cost:,.2f}\n")
                total_avg += avg_cost
        f.write(f"\n  总计: ${total_avg:,.2f}\n")
        
        # 5. Episodes详细统计
        f.write("\n\n【5】医疗事件(Episodes)详细统计\n")
        f.write("-"*80 + "\n")
        
        episode_data = combined[combined['Total Episodes-Total Visits'] > 0]
        
        episode_types = {
            '常规完整': 'Full Episodes without Outliers-Total Visits',
            '异常完整': 'Full Episodes with Outliers-Total Visits',
            'LUPA': 'Lupa Episodes-Total Visits',
            'PEP': 'PEP Episodes-Total Visits'
        }
        
        charge_types = {
            '常规完整': 'Full Episodes without Outliers-Total Charges',
            '异常完整': 'Full Episodes with Outliers-Total Charges',
            'LUPA': 'Lupa Episodes-Total Charges',
            'PEP': 'PEP Episodes-Total Charges'
        }
        
        total_episodes = 0
        total_charges = 0
        
        f.write("\n各类Episodes统计:\n")
        for (e_name, e_col), (c_name, c_col) in zip(episode_types.items(), charge_types.items()):
            if e_col in episode_data.columns and c_col in episode_data.columns:
                episodes = episode_data[e_col].sum()
                charges = episode_data[c_col].sum()
                avg_charge = charges / episodes if episodes > 0 else 0
                
                total_episodes += episodes
                total_charges += charges
                
                f.write(f"\n{e_name}:\n")
                f.write(f"  - 数量: {episodes:,.0f}\n")
                f.write(f"  - 总费用: ${charges/1e9:.2f}B\n")
                f.write(f"  - 平均费用: ${avg_charge:,.2f}\n")
        
        f.write(f"\n总计:\n")
        f.write(f"  - Episodes总数: {total_episodes:,.0f}\n")
        f.write(f"  - 总费用: ${total_charges/1e9:.2f}B\n")
        f.write(f"  - 平均每Episode: ${total_charges/total_episodes:,.2f}\n")
        
        # 6. 财务健康度分析
        f.write("\n\n【6】财务健康度分析\n")
        f.write("-"*80 + "\n")
        
        financial_data = combined[
            (combined['Total Cost'] > 0) & 
            (combined['Net Income or Loss for the period (line 18 plus line 32)'].notna())
        ]
        
        # 按净收益分组
        financial_data['Income_Group'] = pd.cut(
            financial_data['Net Income or Loss for the period (line 18 plus line 32)'] / 1e6,
            bins=[-np.inf, -1, 0, 1, 5, 10, np.inf],
            labels=['严重亏损(<-$1M)', '轻微亏损(-$1M-0)', 
                   '微盈利(0-$1M)', '适度盈利($1M-$5M)', 
                   '良好盈利($5M-$10M)', '优秀盈利(>$10M)']
        )
        
        income_dist = financial_data['Income_Group'].value_counts().sort_index()
        
        f.write("\n按净收益分组:\n")
        for group, count in income_dist.items():
            pct = count / len(financial_data) * 100
            f.write(f"  - {group}: {count:,} 家 ({pct:.1f}%)\n")
        
        # 7. 关键指标统计
        f.write("\n\n【7】关键财务指标统计\n")
        f.write("-"*80 + "\n")
        
        key_metrics = {
            '总资产': 'Total Assets',
            '现金余额': 'Cash on Hand and in Banks',
            '应收账款': 'Accounts Receivable',
            '应付账款': 'Accounts Payable',
            '患者净收入': 'Net Patient Revenues (line 1 minus line 2) Total'
        }
        
        f.write("\n各指标平均值:\n")
        for name, col in key_metrics.items():
            if col in combined.columns:
                valid_data = combined[combined[col] > 0][col]
                if len(valid_data) > 0:
                    avg = valid_data.mean()
                    median = valid_data.median()
                    f.write(f"\n{name}:\n")
                    f.write(f"  - 平均值: ${avg:,.2f}\n")
                    f.write(f"  - 中位数: ${median:,.2f}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("详细统计完成!\n")
        f.write("="*80 + "\n")
    
    print(f"\n✓ 详细统计报告已保存: {output_path}")
    print(f"\n生成完成!")

if __name__ == "__main__":
    try:
        generate_detailed_stats()
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
