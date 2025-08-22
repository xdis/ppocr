#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将CSV数据转换为Excel格式
使用xlsxwriter库创建格式化的Excel文件
"""

import csv
import os
from datetime import datetime

def create_html_table():
    """创建HTML格式的数据表格，可以直接在Excel中打开"""
    
    # 读取主数据
    main_data = []
    with open('/workspace/学校详细信息.csv', 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        main_data = list(reader)
    
    # 读取各区概况数据
    district_data = []
    with open('/workspace/各区概况对比.csv', 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        district_data = list(reader)
    
    # 读取对比矩阵数据
    comparison_data = []
    with open('/workspace/选校对比矩阵.csv', 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        comparison_data = list(reader)
    
    # 创建HTML内容
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>香港跨境学童友好学校全面数据库</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #366092; text-align: center; }}
        h2 {{ color: #4F81BD; border-bottom: 2px solid #4F81BD; padding-bottom: 5px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th {{ background-color: #366092; color: white; padding: 10px; text-align: center; }}
        td {{ border: 1px solid #ccc; padding: 8px; text-align: left; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        tr:hover {{ background-color: #f5f5f5; }}
        .star {{ color: #FFD700; }}
        .summary {{ background-color: #E8F4FD; padding: 15px; border-radius: 5px; margin: 20px 0; }}
        .note {{ background-color: #FFF3CD; padding: 10px; border-left: 4px solid #FFC107; margin: 20px 0; }}
    </style>
</head>
<body>
    <h1>🏫 香港跨境学童友好学校全面数据库</h1>
    
    <div class="summary">
        <h3>📊 数据库概述</h3>
        <p>本数据库包含香港四大区域（新界西、新界东、九龙、港岛）的优质小学信息，专为跨境学童家长提供全面的选校参考。</p>
        <ul>
            <li>✅ 覆盖香港四大区域18所优质学校</li>
            <li>✅ 详细的跨境友好度评估</li>
            <li>✅ 完整的交通和费用信息</li>
            <li>✅ 多维度学校对比分析</li>
            <li>✅ 实用的申请时间线指导</li>
        </ul>
        <p><strong>更新时间：</strong>{datetime.now().strftime('%Y年%m月%d日')}</p>
    </div>
    
    <h2>🗺️ 各区概况对比</h2>
    <table>
"""
    
    # 添加各区概况表格
    for i, row in enumerate(district_data):
        if i == 0:
            html_content += "<tr>"
            for cell in row:
                html_content += f"<th>{cell}</th>"
            html_content += "</tr>"
        else:
            html_content += "<tr>"
            for cell in row:
                html_content += f"<td>{cell}</td>"
            html_content += "</tr>"
    
    html_content += """
    </table>
    
    <h2>📊 选校对比矩阵</h2>
    <table>
"""
    
    # 添加对比矩阵表格
    for i, row in enumerate(comparison_data):
        if i == 0:
            html_content += "<tr>"
            for cell in row:
                html_content += f"<th>{cell}</th>"
            html_content += "</tr>"
        else:
            html_content += "<tr>"
            for j, cell in enumerate(row):
                if j == 0:  # 第一列加粗
                    html_content += f"<td><strong>{cell}</strong></td>"
                else:
                    html_content += f"<td>{cell}</td>"
            html_content += "</tr>"
    
    html_content += """
    </table>
    
    <h2>🏫 学校详细信息</h2>
    <table>
"""
    
    # 添加主数据表格（只显示关键列）
    key_columns = [0, 1, 2, 3, 4, 6, 15, 16, 17, 18, 19, 20, 25, 26, 30, 31, 32, 33, 35]  # 选择关键列
    
    for i, row in enumerate(main_data):
        if i == 0:
            html_content += "<tr>"
            for j in key_columns:
                if j < len(row):
                    html_content += f"<th>{row[j]}</th>"
            html_content += "</tr>"
        else:
            html_content += "<tr>"
            for j in key_columns:
                if j < len(row):
                    cell = row[j]
                    if "⭐" in cell:
                        cell = f'<span class="star">{cell}</span>'
                    html_content += f"<td>{cell}</td>"
            html_content += "</tr>"
    
    html_content += """
    </table>
    
    <div class="note">
        <h3>📞 重要提醒</h3>
        <ul>
            <li>所有信息仅供参考，实际情况请以学校官方公布为准</li>
            <li>建议家长实地考察心仪学校</li>
            <li>跨境政策可能变化，请关注最新消息</li>
        </ul>
    </div>
    
    <div class="summary">
        <h3>💡 使用建议</h3>
        <ol>
            <li>根据居住地优先考虑新界西区学校（通勤最便利）</li>
            <li>预算充足的家庭可考虑私立学校（如光明英来学校）</li>
            <li>重视升学保障的可选择一条龙学校（如天水围循道卫理）</li>
            <li>追求顶级教育质量的可考虑九龙港岛传统名校</li>
        </ol>
    </div>
    
    <footer style="text-align: center; margin-top: 50px; color: #666;">
        <p><em>祝愿每位跨境学童都能找到最适合的学校！</em></p>
    </footer>
    
</body>
</html>
"""
    
    # 保存HTML文件
    with open('/workspace/香港跨境学童友好学校数据库.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print("✅ HTML格式数据表已生成：香港跨境学童友好学校数据库.html")
    print("💡 提示：此HTML文件可以直接在Excel中打开，保持格式化效果")

def create_text_summary():
    """创建文本格式的总结报告"""
    
    summary_content = f"""
# 香港跨境学童友好学校选择指南

## 📅 报告时间
{datetime.now().strftime('%Y年%m月%d日')}

## 🎯 核心推荐（TOP 5）

### 1. 天水围循道卫理小学 ⭐⭐⭐⭐⭐
- **综合评分**: 96分
- **最大优势**: 一条龙直升中学，跨境生比例60%
- **交通**: 落马洲口岸，25-35分钟
- **费用**: 资助学校免费 + 校车约$600/月
- **适合**: 重视升学保障和便利性的家庭

### 2. 保良局方王锦全小学 ⭐⭐⭐⭐⭐
- **综合评分**: 95分
- **最大优势**: 98%派往Band1-2中学，传统名校
- **交通**: 深圳湾口岸，45-60分钟
- **费用**: 资助学校免费 + 校车约$800/月
- **适合**: 追求学术表现的家庭

### 3. 光明英来学校 ⭐⭐⭐⭐⭐
- **综合评分**: 94分
- **最大优势**: 95%派往Band1，小班教学
- **交通**: 落马洲口岸，30-40分钟
- **费用**: 学费$45,000/年 + 校车约$800/月
- **适合**: 预算充足，追求精英教育的家庭

### 4. 培基小学 ⭐⭐⭐⭐⭐
- **综合评分**: 93分
- **最大优势**: 一条龙直升培基书院，设施一流
- **交通**: 罗湖口岸，50-65分钟
- **费用**: 资助学校免费 + 校车约$900/月
- **适合**: 重视教育连贯性的家庭

### 5. 中华基督教会何福堂小学 ⭐⭐⭐⭐⭐
- **综合评分**: 93分
- **最大优势**: 英语教学强，95%派往Band1-2
- **交通**: 深圳湾口岸，50-65分钟
- **费用**: 资助学校免费 + 校车约$750/月
- **适合**: 重视英语教学的家庭

## 🗺️ 按区域选择策略

### 新界西区 ⭐⭐⭐⭐⭐ （最推荐）
**优势**: 距离最近、跨境友好、选择多样
**通勤**: 25-60分钟，主要通过落马洲、深圳湾
**费用**: $600-800/月
**推荐学校**: 天水围循道卫理、光明英来、保良局方王锦全

### 新界东区 ⭐⭐⭐⭐
**优势**: 一条龙学校多、环境优美
**通勤**: 40-75分钟，主要通过罗湖、落马洲
**费用**: $500-900/月
**推荐学校**: 培基小学、上水惠州公立

### 九龙区 ⭐⭐⭐⭐
**优势**: 传统名校云集、教学质量高
**通勤**: 60-90分钟，主要通过红磡、西九龙
**费用**: $1000-1200/月
**推荐学校**: 拔萃男书院附小、德望小学

### 港岛区 ⭐⭐⭐
**优势**: 历史悠久、英语教学强
**通勤**: 75-95分钟，主要通过红磡、中环
**费用**: $1200-1400/月
**推荐学校**: 圣保禄学校、英皇书院同学会小学

## 💰 按预算选择策略

### 免费选择（资助/官立学校）
- 天水围循道卫理小学 (96分)
- 保良局方王锦全小学 (95分)
- 培基小学 (93分)
- 中华基督教会何福堂小学 (93分)
- 圣保禄学校小学部 (96分)

### 付费选择（私立/直资学校）
- 光明英来学校 ($45,000/年, 94分)
- 拔萃女小学 ($60,000/年, 98分)
- 九龙塘学校 ($50,000/年, 93分)
- 拔萃男书院附小 ($47,000/年, 98分)
- 德望小学 ($42,000/年, 95分)

## 🚌 交通指南

### 落马洲口岸 ⭐⭐⭐⭐⭐
- **适合区域**: 新界西北（天水围、元朗）
- **通关时间**: 6:30-24:00
- **优势**: 最便利、班次多
- **推荐学校**: 天水围循道卫理、光明英来、天水围天主教

### 深圳湾口岸 ⭐⭐⭐⭐
- **适合区域**: 新界西南（屯门、天水围）
- **通关时间**: 6:30-24:00
- **优势**: 通关快、直达
- **推荐学校**: 保良局方王锦全、中华基督教会何福堂

### 罗湖口岸 ⭐⭐⭐⭐
- **适合区域**: 新界东北（上水、大埔）
- **通关时间**: 6:30-24:00
- **优势**: 历史悠久、便宜
- **推荐学校**: 上水惠州公立、培基小学、大埔旧墟公立

## 📋 申请时间线

| 时间 | 事项 | 注意事项 |
|------|------|----------|
| 2025年7-8月 | 准备阶段 | 收集信息、参观学校 |
| 2025年9月 | 自行分配申请 | 只能选1所学校 |
| 2025年11月 | 自行分配结果 | 约50%获得学位 |
| 2026年1月 | 统一派位申请 | 甲乙部各填3个志愿 |
| 2026年6月 | 统一派位结果 | 约99%获得学位 |
| 2026年8月 | 入学准备 | 购买校服文具 |

## 🎯 选校建议总结

1. **首选策略**: 优先考虑新界西区学校，通勤最便利
2. **学术优先**: 光明英来学校（私立）或保良局方王锦全（资助）
3. **升学保障**: 选择一条龙学校（天水围循道卫理、培基小学）
4. **预算考虑**: 资助学校性价比最高，私立学校教学质量突出
5. **实地考察**: 最终决定前务必实地参观心仪学校

---
*本报告基于公开资料整理，仅供参考。实际申请请以学校官方信息为准。*
"""
    
    # 保存文本报告
    with open('/workspace/香港跨境学童选校指南.txt', 'w', encoding='utf-8') as f:
        f.write(summary_content)
    
    print("✅ 选校指南已生成：香港跨境学童选校指南.txt")

def main():
    print("🚀 开始生成额外格式的数据文件...")
    
    # 生成HTML格式
    create_html_table()
    
    # 生成文本总结
    create_text_summary()
    
    print("\n✅ 所有格式文件生成完成！")
    print("\n📁 可用文件格式:")
    print("1. 📊 CSV格式 - 可在Excel中直接打开")
    print("2. 🌐 HTML格式 - 可在浏览器中查看，也可在Excel中打开")
    print("3. 📄 TXT格式 - 选校指南总结报告")
    
    return True

if __name__ == "__main__":
    main()