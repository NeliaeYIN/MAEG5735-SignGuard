"""Build the 3-minute presentation script (.docx) with Chinese translation."""
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Cm

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
NAVY = RGBColor(0x12, 0x26, 0x3A)
TEAL = RGBColor(0x1B, 0x7F, 0x79)
GRAY = RGBColor(0x6B, 0x72, 0x80)

SCRIPT = [
    ("0:00", "Hello everyone. My project is SignGuard: a traffic sign recognition system for "
             "self-driving cars. It is small, it works in bad weather, and it knows when it is "
             "not sure.",
     "大家好。我的项目叫 SignGuard，是一个用于自动驾驶的交通标志识别系统。它很小，能在恶劣天气下工作，"
     "而且它知道自己什么时候“不确定”。"),
    ("0:12", "Why does this matter? About 1.2 million people die on the road every year. "
             "A self-driving car must read every sign correctly. On clean test images, modern AI "
             "already reaches 99 percent. So what is the problem?",
     "为什么这件事重要？每年约有 120 万人死于道路交通事故。自动驾驶汽车必须正确识别每一个标志。"
     "在干净的测试图片上，现代 AI 已经能做到 99%。那问题在哪里？"),
    ("0:30", "The problem is the real world. Please look at these pictures. Blur, fog, night, "
             "and compression. In these conditions, a normal network drops to about 85 percent. "
             "That is not safe. A missed stop sign is not a small mistake.",
     "问题在真实世界。请看这些图片：模糊、雾天、夜间、压缩。在这些条件下，普通网络会掉到 85% 左右。"
     "这不安全。如果汽车漏掉一个停车标志，后果不是小错误。"),
    ("0:50", "My idea is simple. Do not make the network bigger. Make it ready for bad weather, "
             "and let it say \u201cI am not sure\u201d. So SignGuard has three parts: the small network "
             "SGNet, training with real degradations, and a decision layer.",
     "我的想法很简单：不是把网络做大，而是让它为坏天气做好准备，并允许它说“我不确定”。"
     "所以 SignGuard 有三个部分：小网络 SGNet、带真实退化的训练、以及一个决策层。"),
    ("1:10", "SGNet has only 0.2 million parameters. That is 0.79 megabyte. It takes a 48 by 48 "
             "image and outputs 43 sign classes. In training, I add six kinds of damage: blur, "
             "motion blur, fog, low light, noise, and JPEG compression.",
     "SGNet 只有 20 万个参数，也就是 0.79 MB。它输入一张 48×48 的图片，输出 43 类标志。"
     "训练时我加入六种损伤：失焦模糊、运动模糊、雾、低光、噪声和 JPEG 压缩。"),
    ("1:30", "The decision layer is the safety part. If the confidence is too low, the system "
             "does not guess. It sends the frame to a human check. It also votes over three "
             "frames, so the output does not flicker.",
     "决策层是安全相关的部分。如果置信度太低，系统不会去猜，而是把这一帧交给人工复核。"
     "它还会对连续三帧做投票，这样输出不会跳来跳去。"),
    ("1:45", "Here is the demo. The sign comes closer. When it is far, it is small, so the system "
             "says CHECK. When it is big enough, confidence goes up, and it says ACCEPT: speed "
             "limit thirty. Even in rain and at dusk, it stays correct.",
     "这是演示。标志逐渐靠近。距离远时标志很小，系统显示 CHECK；当它足够大时，置信度上升，"
     "系统显示 ACCEPT：限速 30。即使在雨天和黄昏，它依然正确。"),
    ("2:10", "Now the results. Clean accuracy is 99.0 percent. Under thirty corruption conditions, "
             "it is 95.0 percent. The same network without my training method gets 84.8. So we "
             "gain more than ten points, and the model size does not change.",
     "现在看结果。干净图片上的准确率是 99.0%；在 30 种退化条件下是 95.0%。"
     "同样的网络如果不用我的训练方法，只有 84.8%。也就是说我们提升了 10 个百分点以上，而模型大小没有变。"),
    ("2:30", "The cost is small too. 0.79 megabyte, and 1.1 milliseconds per sign on one CPU core. "
             "With a two percent error budget, 98 percent of frames are answered automatically, "
             "and stop-sign recall is 99.6 percent.",
     "代价也很小：0.79 MB，在单个 CPU 核心上每个标志 1.1 毫秒。在 2% 的错误预算下，"
     "98% 的画面可以自动给出答案，停车标志的召回率是 99.6%。"),
    ("2:48", "To conclude: a small model, trained for bad weather, with a safe decision layer, "
             "can run on a cheap camera board. Thank you for listening. The video, the code, and "
             "these slides are on the last page.",
     "总结：一个为坏天气训练的小模型，加上一个安全的决策层，就可以跑在便宜的摄像头板子上。"
     "谢谢大家。演示视频、代码和幻灯片都在最后一页。"),
]

PRON = [
    ("robustness", "ro-BUST-ness", "重音在第二音节；“ro” 读轻一点"),
    ("degradation", "de-gra-DAY-shun", "重音在 DAY，不要读成 “de-gra-da-tion”"),
    ("confidence", "CON-fi-dence", "重音在第一音节"),
    ("calibration", "ka-li-BRAY-shun", "重音在 BRAY"),
    ("threshold", "THRESH-old", "th 咬舌尖，别读成 “treshold”"),
    ("autonomous", "aw-TON-o-mous", "重音在 TON"),
    ("parameter", "pa-RAM-e-ter", "重音在 RAM"),
    ("accuracy", "AC-cu-ra-cy", "重音在第一音节，结尾是 -cy 不是 -see"),
]


def set_cell_font(cell, size=9.5, bold=False, color=None):
    for p in cell.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size)
            r.font.bold = bold
            if color:
                r.font.color.rgb = color


def add_heading(doc, text, size=15, color=NAVY, space_before=14, space_after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = color
    r.font.name = "Calibri"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    return p


def add_body(doc, text, size=11, color=None, bold=False, space_after=4, indent=0):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.3
    if indent:
        p.paragraph_format.left_indent = Cm(indent)
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.bold = bold
    if color:
        r.font.color.rgb = color
    r.font.name = "Calibri"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    return p


def main():
    metrics = json.load(open(ROOT / "results" / "eval_sgnet_degrade.json"))
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.3)
    sec.right_margin = Cm(2.3)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

    # ---- title block
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("SignGuard — 3-Minute Presentation Script")
    r.font.size = Pt(20)
    r.font.bold = True
    r.font.color.rgb = NAVY
    add_body(doc, "MAEG5735 Applied Computational Intelligence  |  Course Project Demo",
             size=10.5, color=GRAY).alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_body(doc, "Target length: 2 min 50 s – 3 min 00 s   |   Words: ≈ 375   |   "
                  "Speaking speed: ≈ 130 words / minute",
             size=10, color=TEAL).alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading(doc, "How to use this file / 使用方法")
    for line in [
        "1. 先通读英文稿，把不认识或读不顺的句子标出来，只改到“能顺口”为止，不要改写结构。",
        "2. 方括号里的 0:00、1:30 是时间点，用来对表；每段之间换气停顿半秒。",
        "3. 每段第一句都是“路标句”（听众一秒知道你在讲什么），语速可以稍慢，中间数字要放慢。",
        "4. 中文对照只用来理解，不要背中文再翻译——中文语序会让你在英语里卡住。",
    ]:
        add_body(doc, line, size=10.5, space_after=2)

    # ---- timing table
    add_heading(doc, "Timing plan / 时间分配")
    rows = [
        ("0:00–0:12", "Opening: what the project is", "22"),
        ("0:12–0:30", "Why it matters: road deaths, clean accuracy", "34"),
        ("0:30–0:50", "The real problem: corrupted images", "40"),
        ("0:50–1:10", "Idea: three parts of SignGuard", "38"),
        ("1:10–1:30", "SGNet: size, input, six degradations", "40"),
        ("1:30–1:45", "Decision layer: reject option + voting", "33"),
        ("1:45–2:10", "Demo walk-through", "44"),
        ("2:10–2:30", "Results: clean 99.0, corrupted 95.0", "41"),
        ("2:30–2:48", "Cost and safety budget", "39"),
        ("2:48–3:00", "Conclusion + links on the last page", "30"),
    ]
    table = doc.add_table(rows=1, cols=3)
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for row in table.rows:
        row.cells[0].width = Cm(2.6)
        row.cells[1].width = Cm(11.2)
        row.cells[2].width = Cm(1.8)
    hdr = table.rows[0].cells
    for c, t in zip(hdr, ("Time", "What you say", "Words")):
        c.text = t
    set_cell_font(hdr[0], 9.5, True)
    set_cell_font(hdr[1], 9.5, True)
    set_cell_font(hdr[2], 9.5, True)
    for t0, what, n in rows:
        cells = table.add_row().cells
        cells[0].width = Cm(2.6)
        cells[1].width = Cm(11.2)
        cells[2].width = Cm(1.8)
        cells[0].text = t0
        cells[1].text = what
        cells[2].text = n
        set_cell_font(cells[0], 9.5)
        set_cell_font(cells[1], 9.5)
        set_cell_font(cells[2], 9.5)

    # ---- script
    doc.add_page_break()
    add_heading(doc, "The script / 逐字稿", size=16)
    add_body(doc, "Read at a natural pace. Slow down on every number. Look at the camera at the "
                  "end of each paragraph, not in the middle.",
             size=10, color=GRAY, space_after=8)

    for t, en, zh in SCRIPT:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(f"[{t}]  ")
        run.font.size = Pt(10)
        run.font.bold = True
        run.font.color.rgb = TEAL
        run2 = p.add_run(en)
        run2.font.size = Pt(12)
        run2.font.color.rgb = NAVY
        p.paragraph_format.line_spacing = 1.45
        add_body(doc, "        " + zh, size=9.5, color=GRAY, space_after=2)

    # ---- pronunciation
    doc.add_page_break()
    add_heading(doc, "Pronunciation guide / 发音提示")
    add_body(doc, "只练这 8 个词。每个词读 5 遍，录音回听一次，比整篇念 10 遍更有效。",
             size=10, color=GRAY, space_after=6)
    t2 = doc.add_table(rows=1, cols=3)
    t2.style = "Light Grid Accent 1"
    t2.autofit = False
    for row in t2.rows:
        row.cells[0].width = Cm(3.2)
        row.cells[1].width = Cm(4.6)
        row.cells[2].width = Cm(7.8)
    for c, t in zip(t2.rows[0].cells, ("Word", "Say it like", "Tip / 提示")):
        c.text = t
    for c in t2.rows[0].cells:
        set_cell_font(c, 9.5, True)
    for w, say, tip in PRON:
        cells = t2.add_row().cells
        cells[0].width = Cm(3.2)
        cells[1].width = Cm(4.6)
        cells[2].width = Cm(7.8)
        cells[0].text = w
        cells[1].text = say
        cells[2].text = tip
        set_cell_font(cells[0], 9.5, True, NAVY)
        set_cell_font(cells[1], 9.5)
        set_cell_font(cells[2], 9.5)

    add_heading(doc, "Before you record / 录制前检查")
    for line in [
        "□ 用秒表跑 3 遍，第 3 遍在 2:50–3:00 之间再录。",
        "□ 语速不要快：数字（99.0、95.0、0.79、1.1）比句子慢一半。",
        "□ 每段结尾抬头看镜头一次，避免全程盯稿。",
        "□ 准备一句“卡住了”的过渡：\"Let me show you the result.\"（直接翻页，不解释卡顿）。",
        "□ 录屏布局：右上角摄像头小窗 + 主画面 PPT；播 demo 时切全屏视频。",
        "□ 最后 3 秒再说一次：\"The links are on the last page.\"（评委最常找不到链接）。",
    ]:
        add_body(doc, line, size=10.5, space_after=3)

    add_heading(doc, "Numbers you must never misread / 关键数字")
    add_body(doc, f"clean accuracy  {metrics['test_acc'] * 100:.1f} %   |   "
                  f"corrupted (30 conditions)  {metrics['mean_severity_acc'] * 100:.1f} %   |   "
                  f"baseline without augmentation  84.8 %", size=10.5, space_after=2)
    add_body(doc, f"model size  {metrics['size_mb']:.2f} MB   |   "
                  f"latency  {metrics['latency']['single_ms']:.2f} ms on one CPU thread   |   "
                  f"reject budget  2 %  ->  {metrics['coverage'] * 100:.0f} % answered, "
                  f"stop-sign recall {metrics['stop_recall'] * 100:.1f} %", size=10.5, space_after=2)

    out = DOCS / "Presentation_Script_EN.docx"
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
