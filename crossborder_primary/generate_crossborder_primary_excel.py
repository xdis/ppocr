#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨境友好小学 Excel 生成器（全港版，无需 pandas）
- 生成以下工作表：
  1) 学校详细信息
  2) 区域汇总
  3) 选校对比分析
  4) 申请时间线
  5) 跨境友好排行榜
- 仅依赖 openpyxl，避免 pandas 在 Python 3.13 的编译问题
"""

import os
from typing import List, Dict, Any, Tuple

import openpyxl
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
from openpyxl.workbook import Workbook


# ------------------------------- 数据区：可按需扩展 ---------------------------------

def create_school_data() -> List[Dict[str, Any]]:
    """创建全港跨境友好小学的基础数据样例。"""
    rows: List[Dict[str, Any]] = [
        {
            "区域": "新界西",
            "学校名称": "保良局方王锦全小学",
            "英文名称": "PLK Fong Wong Kam Chuen Primary School",
            "地址": "屯门区良景邨第三校舍",
            "校网": "70",
            "学校类型": "资助小学",
            "办学团体": "保良局",
            "宗教背景": "无",
            "学生性别": "男女",
            "教学语言": "中文（英文科除外）",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:30",
            "是否提供校车": "是",
            "校车路线": "深圳湾口岸→屯门市中心→学校",
            "校车费用": "约$800/月",
            "到口岸通勤时间": "45-60分钟(深圳湾)",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（资助）",
            "升中优势": "98%派往Band1-2",
            "联系中学": "保良局百周年李兆忠纪念中学等",
            "班数": "30班",
            "师生比例": "1:15",
            "特色项目": "STEM、数学精英",
            "网址": "http://www.plkfwkc.edu.hk",
            "电话": "2463 2855",
            "综合评分": 95,
            "推荐等级": "⭐⭐⭐⭐⭐",
            "交通便利度": "8/10",
            "跨境友好度": "9/10",
            "备注": "屯门名校，资助学校"
        },
        {
            "区域": "新界西",
            "学校名称": "中华基督教会何福堂小学",
            "英文名称": "CCC Hoh Fuk Tong Primary School",
            "地址": "屯门区龙门路41号",
            "校网": "70",
            "学校类型": "资助小学",
            "办学团体": "中华基督教会",
            "宗教背景": "基督教",
            "学生性别": "男女",
            "教学语言": "中英并重",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:25",
            "是否提供校车": "是",
            "校车路线": "深圳湾口岸→屯门龙门路→学校",
            "校车费用": "约$750/月",
            "到口岸通勤时间": "50-65分钟(深圳湾)",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（资助）",
            "升中优势": "95%派往Band1-2",
            "联系中学": "中基谭李丽芬纪念中学等",
            "班数": "24班",
            "师生比例": "1:16",
            "特色项目": "英语强化、音乐",
            "网址": "http://www.hftps.edu.hk",
            "电话": "2441 3114",
            "综合评分": 93,
            "推荐等级": "⭐⭐⭐⭐⭐",
            "交通便利度": "7/10",
            "跨境友好度": "8/10",
            "备注": "英语教学强，资助学校"
        },
        {
            "区域": "新界西",
            "学校名称": "天水围循道卫理小学",
            "英文名称": "Tin Shui Wai Methodist Primary School",
            "地址": "天水围天颂苑",
            "校网": "72",
            "学校类型": "资助小学",
            "办学团体": "循道卫理联合教会",
            "宗教背景": "基督教",
            "学生性别": "男女",
            "教学语言": "中英并重",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:30",
            "是否提供校车": "是",
            "校车路线": "落马洲口岸→天水围→学校",
            "校车费用": "约$600/月",
            "到口岸通勤时间": "25-35分钟(落马洲)",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（资助）",
            "升中优势": "一条龙直升中学",
            "联系中学": "天水围循道卫理中学",
            "班数": "30班",
            "师生比例": "1:14",
            "特色项目": "一条龙、英语强化",
            "网址": "http://www.tswmps.edu.hk",
            "电话": "2445 0101",
            "综合评分": 96,
            "推荐等级": "⭐⭐⭐⭐⭐",
            "交通便利度": "10/10",
            "跨境友好度": "10/10",
            "备注": "跨境生热门选择"
        },
        {
            "区域": "新界西",
            "学校名称": "光明英来学校",
            "英文名称": "Kwong Ming Ying Loi School",
            "地址": "元朗区水边围邨",
            "校网": "72",
            "学校类型": "私立小学",
            "办学团体": "私立",
            "宗教背景": "无",
            "学生性别": "男女",
            "教学语言": "中英并重",
            "全日制": "是",
            "上学时间": "7:50-8:10",
            "放学时间": "15:40",
            "是否提供校车": "是",
            "校车路线": "落马洲口岸→元朗→学校",
            "校车费用": "约$800/月",
            "到口岸通勤时间": "30-40分钟(落马洲)",
            "香港身份学费": "$45,000/年",
            "非香港身份学费": "$45,000/年",
            "升中优势": "95%派往Band1",
            "联系中学": "多所Band1中学",
            "班数": "24班",
            "师生比例": "1:12",
            "特色项目": "小班、英语强化",
            "网址": "http://www.kmyls.edu.hk",
            "电话": "2476 2616",
            "综合评分": 94,
            "推荐等级": "⭐⭐⭐⭐⭐",
            "交通便利度": "9/10",
            "跨境友好度": "10/10",
            "备注": "学术强，但需学费"
        },
        {
            "区域": "新界西",
            "学校名称": "天水围天主教小学",
            "英文名称": "Tin Shui Wai Catholic Primary School",
            "地址": "天水围天柏路28号",
            "校网": "72",
            "学校类型": "资助小学",
            "办学团体": "天主教香港教区",
            "宗教背景": "天主教",
            "学生性别": "男女",
            "教学语言": "中文",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:30",
            "是否提供校车": "是",
            "校车路线": "落马洲口岸→天水围天柏路→学校",
            "校车费用": "约$600/月",
            "到口岸通勤时间": "30-40分钟(落马洲)",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（资助）",
            "升中优势": "80%派往Band1-2",
            "联系中学": "天主教崇德英文书院等",
            "班数": "30班",
            "师生比例": "1:15",
            "特色项目": "德育、小班",
            "网址": "http://www.tswcps.edu.hk",
            "电话": "2445 0101",
            "综合评分": 88,
            "推荐等级": "⭐⭐⭐⭐",
            "交通便利度": "9/10",
            "跨境友好度": "9/10",
            "备注": "性价比高，资助"
        },
        {
            "区域": "新界西",
            "学校名称": "天水围官立小学",
            "英文名称": "Tin Shui Wai Government Primary School",
            "地址": "天水围天瑞路10号",
            "校网": "72",
            "学校类型": "官立小学",
            "办学团体": "政府",
            "宗教背景": "无",
            "学生性别": "男女",
            "教学语言": "中文",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:30",
            "是否提供校车": "是",
            "校车路线": "落马洲口岸→天瑞路→学校",
            "校车费用": "约$600/月",
            "到口岸通勤时间": "30-40分钟(落马洲)",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（官立）",
            "升中优势": "75%派往Band1-2",
            "联系中学": "区内官立中学",
            "班数": "30班",
            "师生比例": "1:16",
            "特色项目": "全面发展",
            "网址": "https://www.tswgps.edu.hk",
            "电话": "2448 0688",
            "综合评分": 85,
            "推荐等级": "⭐⭐⭐",
            "交通便利度": "9/10",
            "跨境友好度": "8/10",
            "备注": "稳定官立选择"
        },
        {
            "区域": "新界西",
            "学校名称": "元朗朗屏邨惠州学校",
            "英文名称": "Yuen Long Long Ping Estate Wai Chow School",
            "地址": "元朗区朗屏邨",
            "校网": "72",
            "学校类型": "资助小学",
            "办学团体": "惠州同乡会",
            "宗教背景": "无",
            "学生性别": "男女",
            "教学语言": "中文",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:30",
            "是否提供校车": "是",
            "校车路线": "落马洲口岸→元朗朗屏邨→学校",
            "校车费用": "约$700/月",
            "到口岸通勤时间": "35-45分钟(落马洲)",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（资助）",
            "升中优势": "90%派往Band1-2",
            "联系中学": "元朗公立中学等",
            "班数": "24班",
            "师生比例": "1:15",
            "特色项目": "数学强、德育",
            "网址": "http://www.ylwc.edu.hk",
            "电话": "2474 2678",
            "综合评分": 90,
            "推荐等级": "⭐⭐⭐⭐",
            "交通便利度": "8/10",
            "跨境友好度": "8/10",
            "备注": "元朗优质选择"
        },
        {
            "区域": "新界北",
            "学校名称": "上水官立小学",
            "英文名称": "Sheung Shui Government Primary School",
            "地址": "上水龙琛路",
            "校网": "80",
            "学校类型": "官立小学",
            "办学团体": "政府",
            "宗教背景": "无",
            "学生性别": "男女",
            "教学语言": "中文",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:20",
            "是否提供校车": "是",
            "校车路线": "罗湖/落马洲→上水→学校",
            "校车费用": "约$550/月",
            "到口岸通勤时间": "15-25分钟(罗湖/落马洲)",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（官立）",
            "升中优势": "对口区内中学",
            "联系中学": "上水官立中学等",
            "班数": "24班",
            "师生比例": "1:16",
            "特色项目": "阅读、STEM",
            "网址": "",
            "电话": "",
            "综合评分": 86,
            "推荐等级": "⭐⭐⭐⭐",
            "交通便利度": "10/10",
            "跨境友好度": "9/10",
            "备注": "距离口岸近、通勤短"
        },
        {
            "区域": "新界北",
            "学校名称": "粉岭官立小学",
            "英文名称": "Fanling Government Primary School",
            "地址": "粉岭一带",
            "校网": "81",
            "学校类型": "官立小学",
            "办学团体": "政府",
            "宗教背景": "无",
            "学生性别": "男女",
            "教学语言": "中文",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:20",
            "是否提供校车": "是",
            "校车路线": "罗湖/落马洲→粉岭→学校",
            "校车费用": "约$550/月",
            "到口岸通勤时间": "20-30分钟(罗湖/落马洲)",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（官立）",
            "升中优势": "对口区内中学",
            "联系中学": "粉岭官立中学等",
            "班数": "24班",
            "师生比例": "1:16",
            "特色项目": "品格教育、体艺",
            "网址": "",
            "电话": "",
            "综合评分": 84,
            "推荐等级": "⭐⭐⭐",
            "交通便利度": "9/10",
            "跨境友好度": "9/10",
            "备注": "上/下水跨境通学便捷"
        },
        {
            "区域": "新界东",
            "学校名称": "保良局田家炳小学",
            "英文名称": "PLK Tin Ka Ping Primary School",
            "地址": "大埔区",
            "校网": "84",
            "学校类型": "资助小学",
            "办学团体": "保良局",
            "宗教背景": "无",
            "学生性别": "男女",
            "教学语言": "中英并重",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:25",
            "是否提供校车": "是",
            "校车路线": "落马洲/莲塘→大埔→学校",
            "校车费用": "约$650/月",
            "到口岸通勤时间": "30-40分钟(莲塘/落马洲)",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（资助）",
            "升中优势": "对接区内Band1中学比例高",
            "联系中学": "大埔官立中学等",
            "班数": "24班",
            "师生比例": "1:15",
            "特色项目": "STEM、阅读",
            "网址": "",
            "电话": "",
            "综合评分": 89,
            "推荐等级": "⭐⭐⭐⭐",
            "交通便利度": "8/10",
            "跨境友好度": "8/10",
            "备注": "学术与通勤平衡"
        },
        {
            "区域": "新界东",
            "学校名称": "沙田官立小学",
            "英文名称": "Sha Tin Government Primary School",
            "地址": "沙田区",
            "校网": "88",
            "学校类型": "官立小学",
            "办学团体": "政府",
            "宗教背景": "无",
            "学生性别": "男女",
            "教学语言": "中文",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:20",
            "是否提供校车": "是",
            "校车路线": "莲塘/罗湖→沙田→学校",
            "校车费用": "约$650/月",
            "到口岸通勤时间": "35-50分钟(莲塘/罗湖)",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（官立）",
            "升中优势": "区内升中资源丰富",
            "联系中学": "多所名校",
            "班数": "24班",
            "师生比例": "1:16",
            "特色项目": "体艺、阅读",
            "网址": "",
            "电话": "",
            "综合评分": 85,
            "推荐等级": "⭐⭐⭐",
            "交通便利度": "7/10",
            "跨境友好度": "7/10",
            "备注": "通勤时间可接受"
        },
        {
            "区域": "九龙",
            "学校名称": "保良局何锦添小学",
            "英文名称": "PLK Ho Kam Tin Primary School",
            "地址": "深水埗区",
            "校网": "40",
            "学校类型": "资助小学",
            "办学团体": "保良局",
            "宗教背景": "无",
            "学生性别": "男女",
            "教学语言": "中英并重",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:30",
            "是否提供校车": "是",
            "校车路线": "深圳湾/莲塘→九龙西→学校",
            "校车费用": "约$850/月",
            "到口岸通勤时间": "45-65分钟",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（资助）",
            "升中优势": "九龙区资源丰富",
            "联系中学": "保良局属校等",
            "班数": "24班",
            "师生比例": "1:15",
            "特色项目": "STEM、服务学习",
            "网址": "",
            "电话": "",
            "综合评分": 86,
            "推荐等级": "⭐⭐⭐⭐",
            "交通便利度": "6/10",
            "跨境友好度": "6/10",
            "备注": "跨境距离较远，但整体资源佳"
        },
        {
            "区域": "九龙",
            "学校名称": "圣公会基爱小学",
            "英文名称": "SKH Kei Oi Primary School",
            "地址": "深水埗区",
            "校网": "40",
            "学校类型": "资助小学",
            "办学团体": "圣公会",
            "宗教背景": "基督教",
            "学生性别": "男女",
            "教学语言": "中英并重",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:25",
            "是否提供校车": "是",
            "校车路线": "深圳湾/莲塘→九龙西→学校",
            "校车费用": "约$850/月",
            "到口岸通勤时间": "45-65分钟",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（资助）",
            "升中优势": "宗教网络升中支援",
            "联系中学": "圣公会属校",
            "班数": "24班",
            "师生比例": "1:16",
            "特色项目": "德育、服务学习",
            "网址": "",
            "电话": "",
            "综合评分": 82,
            "推荐等级": "⭐⭐⭐",
            "交通便利度": "6/10",
            "跨境友好度": "6/10",
            "备注": "可供跨区备选"
        },
        {
            "区域": "港岛",
            "学校名称": "香港岛官立小学(示例)",
            "英文名称": "Hong Kong Island Government Primary (Sample)",
            "地址": "香港岛",
            "校网": "12",
            "学校类型": "官立小学",
            "办学团体": "政府",
            "宗教背景": "无",
            "学生性别": "男女",
            "教学语言": "中文",
            "全日制": "是",
            "上学时间": "8:00-8:15",
            "放学时间": "15:20",
            "是否提供校车": "是",
            "校车路线": "深圳湾/莲塘→港岛→学校",
            "校车费用": "约$950/月",
            "到口岸通勤时间": "60-80分钟",
            "香港身份学费": "免费",
            "非香港身份学费": "免费（官立）",
            "升中优势": "港岛学额优质",
            "联系中学": "多所名校",
            "班数": "24班",
            "师生比例": "1:16",
            "特色项目": "英语环境",
            "网址": "",
            "电话": "",
            "综合评分": 80,
            "推荐等级": "⭐⭐⭐",
            "交通便利度": "5/10",
            "跨境友好度": "5/10",
            "备注": "跨境通学时间较长"
        },
    ]
    return rows


# ------------------------------- 基础写入与样式 ---------------------------------

def write_detail_sheet(wb: Workbook, data: List[Dict[str, Any]]) -> None:
    ws = wb.create_sheet("学校详细信息")
    headers = [
        "区域", "学校名称", "英文名称", "地址", "校网", "学校类型", "办学团体", "宗教背景", "学生性别",
        "教学语言", "全日制", "上学时间", "放学时间", "是否提供校车", "校车路线", "校车费用",
        "到口岸通勤时间", "香港身份学费", "非香港身份学费", "升中优势", "联系中学", "班数", "师生比例",
        "特色项目", "网址", "电话", "综合评分", "推荐等级", "交通便利度", "跨境友好度", "备注"
    ]
    ws.append(headers)
    for row in data:
        ws.append([row.get(h, "") for h in headers])

    header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    thin_border = Border(left=Side(style='thin'), right=Side(style='thin'), top=Side(style='thin'), bottom=Side(style='thin'))

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border
        cell.alignment = Alignment(horizontal='center', vertical='center')

    column_widths = {
        'A': 10, 'B': 20, 'C': 28, 'D': 26, 'E': 8, 'F': 12, 'G': 15, 'H': 10,
        'I': 8, 'J': 15, 'K': 8, 'L': 12, 'M': 12, 'N': 12, 'O': 30, 'P': 12,
        'Q': 20, 'R': 12, 'S': 20, 'T': 15, 'U': 20, 'V': 8, 'W': 10, 'X': 16,
        'Y': 26, 'Z': 12, 'AA': 10, 'AB': 12, 'AC': 12, 'AD': 12, 'AE': 30
    }
    for col, width in column_widths.items():
        ws.column_dimensions[col].width = width

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        for cell in row:
            cell.border = thin_border
            cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)

    for r in range(2, ws.max_row + 1):
        ws.row_dimensions[r].height = 28

    ws.freeze_panes = 'A2'


def sheet_to_dicts(ws) -> List[Dict[str, Any]]:
    """将工作表数据读取为字典列表（第一行为表头）。"""
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []
    headers = [str(h) if h is not None else "" for h in rows[0]]
    out: List[Dict[str, Any]] = []
    for r in rows[1:]:
        out.append({headers[i]: (r[i] if i < len(r) else None) for i in range(len(headers))})
    return out


def parse_score10(v: Any) -> float:
    """解析 'x/10' 或数字为 0-10 区间分值。"""
    if v is None:
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v)
    if s.endswith("/10"):
        try:
            return float(s.split("/")[0])
        except Exception:
            return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0


# ------------------------------- 区域汇总 ---------------------------------

def create_region_summary(wb: Workbook) -> None:
    src = wb["学校详细信息"]
    data = sheet_to_dicts(src)

    # 按 (区域, 校网) 汇总
    groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in data:
        key = (str(row.get("区域", "")), str(row.get("校网", "")))
        g = groups.setdefault(key, {"学校数量": 0, "综合评分总": 0.0, "交通总": 0.0, "友好总": 0.0})
        g["学校数量"] += 1
        comp = row.get("综合评分", 0)
        g["综合评分总"] += float(comp) if isinstance(comp, (int, float)) else float(str(comp).replace("分", "") if isinstance(comp, str) else 0)
        g["交通总"] += parse_score10(row.get("交通便利度", 0))
        g["友好总"] += parse_score10(row.get("跨境友好度", 0))

    ws = wb.create_sheet("区域汇总")
    ws.append(["区域", "校网", "学校数量", "平均综合评分", "平均交通(10)", "平均友好(10)"])

    for (region, net), g in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1])):
        n = g["学校数量"] or 1
        ws.append([
            region, net, g["学校数量"], round(g["综合评分总"] / n, 1), round(g["交通总"] / n, 1), round(g["友好总"] / n, 1)
        ])

    header_fill = PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center', vertical='center')
    for col in ["A","B","C","D","E","F"]:
        ws.column_dimensions[col].width = 16


# ------------------------------- 选校对比 ---------------------------------

def create_comparison_sheet(wb: Workbook) -> None:
    ws2 = wb.create_sheet("选校对比分析")
    comparison_data = [
        ["选校维度", "权重", "天水围循道卫理", "光明英来学校", "保良局方王锦全", "天水围天主教", "说明"],
        ["学术表现", "30%", "85分", "95分", "90分", "80分", "升中成绩、校内表现"],
        ["交通便利", "25%", "95分", "90分", "80分", "90分", "到口岸距离、校车"],
        ["教学特色", "20%", "90分", "85分", "85分", "75分", "语言、特色课程"],
        ["费用考虑", "15%", "95分", "60分", "95分", "95分", "学费与杂费"],
        ["跨境支持", "10%", "95分", "90分", "85分", "85分", "跨境支援措施"],
        ["综合得分", "100%", "92分", "84分", "86分", "83分", "加权平均"],
        ["", "", "", "", "", "", ""],
        ["推荐指数", "", "⭐⭐⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐", ""],
        ["适合家庭", "", "重视升学保障", "预算充足", "追求名校", "注重性价比", ""],
        ["主要优势", "", "一条龙直升", "学术最强", "传统名校", "小班教学", ""],
        ["主要劣势", "", "竞争激烈", "需要学费", "位置相对远", "升学相对弱", ""],
    ]
    for row in comparison_data:
        ws2.append(row)

    header_fill = PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws2[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center', vertical='center')

    ws2.column_dimensions['A'].width = 15
    ws2.column_dimensions['B'].width = 10
    ws2.column_dimensions['C'].width = 18
    ws2.column_dimensions['D'].width = 18
    ws2.column_dimensions['E'].width = 18
    ws2.column_dimensions['F'].width = 18
    ws2.column_dimensions['G'].width = 25


# ------------------------------- 时间线 ---------------------------------

def create_timeline_sheet(wb: Workbook) -> None:
    ws3 = wb.create_sheet("申请时间线")
    timeline_data = [
        ["时间", "事项", "具体内容", "备注", "完成状态"],
        ["2025年7-8月", "准备阶段", "收集学校信息，确定目标学校", "了解政策与校网", "☐"],
        ["2025年9月", "派发申请表", "小学派发小一入学申请表", "留意学校网站公告", "☐"],
        ["2025年9月下旬", "递交申请", "自行分配学位申请截止", "只能选择1所学校", "☐"],
        ["2025年11月", "公布结果", "自行分配学位结果公布", "约50%学生获得学位", "☐"],
        ["2025年11月", "注册入学", "获得学位者办理注册手续", "备齐文件", "☐"],
        ["2026年1月上旬", "统一派位通知", "未获学位者收到选校表格", "准备填写志愿", "☐"],
        ["2026年1月中旬", "统一派位报名", "提交统一派位志愿表", "甲乙部各填3个志愿", "☐"],
        ["2026年6月", "公布结果", "统一派位结果公布", "约99%学生获得学位", "☐"],
        ["2026年6月下旬", "注册入学", "办理入学注册手续", "准备开学用品", "☐"],
        ["2026年9月", "正式开学", "小一新生正式入学", "开始小学生涯", "☐"],
    ]
    for row in timeline_data:
        ws3.append(row)

    header_fill = PatternFill(start_color="8064A2", end_color="8064A2", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws3[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center', vertical='center')

    ws3.column_dimensions['A'].width = 15
    ws3.column_dimensions['B'].width = 18
    ws3.column_dimensions['C'].width = 35
    ws3.column_dimensions['D'].width = 25
    ws3.column_dimensions['E'].width = 12


# ------------------------------- 排行榜 ---------------------------------

def create_toplist_sheet(wb: Workbook) -> None:
    src = wb["学校详细信息"]
    data = sheet_to_dicts(src)

    def comp_score(v: Any) -> float:
        if isinstance(v, (int, float)):
            return float(v)
        try:
            return float(str(v).replace("分", ""))
        except Exception:
            return 0.0

    ranked = []
    for r in data:
        traffic = parse_score10(r.get("交通便利度", 0))
        friendly = parse_score10(r.get("跨境友好度", 0))
        comp = comp_score(r.get("综合评分", 0))
        rank_score = traffic * 0.35 + friendly * 0.25 + comp * 0.40
        ranked.append({
            "区域": r.get("区域", ""),
            "学校名称": r.get("学校名称", ""),
            "英文名称": r.get("英文名称", ""),
            "校网": r.get("校网", ""),
            "到口岸通勤时间": r.get("到口岸通勤时间", ""),
            "交通便利度": r.get("交通便利度", ""),
            "跨境友好度": r.get("跨境友好度", ""),
            "综合评分": r.get("综合评分", ""),
            "排名分": round(rank_score, 2),
        })

    ranked.sort(key=lambda x: x["排名分"], reverse=True)

    ws = wb.create_sheet("跨境友好排行榜")
    headers = ["区域", "学校名称", "英文名称", "校网", "到口岸通勤时间", "交通便利度", "跨境友好度", "综合评分", "排名分"]
    ws.append(headers)
    for r in ranked:
        ws.append([r[h] for h in headers])

    header_fill = PatternFill(start_color="9BBB59", end_color="9BBB59", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center', vertical='center')

    for col in ["A","B","C","D","E","F","G","H","I"]:
        ws.column_dimensions[col].width = 18


# ------------------------------- 主流程 ---------------------------------

def main() -> str:
    base_dir = "/workspace/crossborder_primary"
    output_dir = os.path.join(base_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    filename = os.path.join(output_dir, "全港跨境友好小学对比表.xlsx")

    data = create_school_data()

    wb = openpyxl.Workbook()
    # 删除默认工作表
    del wb[wb.sheetnames[0]]

    write_detail_sheet(wb, data)
    create_region_summary(wb)
    create_comparison_sheet(wb)
    create_timeline_sheet(wb)
    create_toplist_sheet(wb)

    wb.save(filename)

    print(f"✅ Excel表格已生成: {filename}")
    print("包含工作表: 学校详细信息 / 区域汇总 / 选校对比分析 / 申请时间线 / 跨境友好排行榜")
    return filename


if __name__ == "__main__":
    main()