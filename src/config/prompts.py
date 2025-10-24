"""Prompt统一在这里改，不要改其他地方"""

TEXT_REVISION_PROMPT_DEFAULT = """你是一个专业的文档处理专家。请将以下Gemini OCR提取的原始文本内容处理成高质量的markdown格式文档。

原始OCR文本：
{{text}}

处理要求：
1. **结构化组织**：
   - 识别并标记标题层次（# ## ### 等）
   - 整理段落结构，确保逻辑清晰
   - 组织列表和编号项目
   - 分离不同内容区块

2. **内容清理**：
   - 修正明显的OCR识别错误和字符误识
   - 清理多余的空行和格式噪音
   - 修复断行和连字符问题
   - 统一标点符号和空格使用

3. **技术内容保护**：
   - 准确保留所有数学公式，用适当的markdown格式标记
   - 保持表格结构，转换为markdown表格格式
   - 保留所有数字、参数、计算结果
   - 维护技术术语的准确性

4. **格式优化**：
   - 使用合适的markdown语法增强可读性
   - 为重要内容添加适当的强调标记
   - 确保代码块和公式有正确的标记
   - 保持一致的格式风格

5. **语言保持**：
   - 严格保持原文语言（中文保持中文）
   - 绝对不要添加英文翻译或解释
   - 保持专业术语的原始表达

6. **完整性检查**：
   - 确保所有重要信息都被保留
   - 检查公式和表格的完整性
   - 维护页面引用和编号

请直接输出处理后的markdown格式文本，不要添加任何解释或说明。"""


TEXT_REVISION_PROMPT_FALLBACK = """Please review the following text and fix any obvious OCR errors, maintain technical accuracy, and preserve the original language. Format equations in LaTeX when appropriate, and keep the original structure intact:"""


IMAGE_CLASSIFICATION_PROMPT = """分析这个图像并按以下格式输出：

如果是表格数据：
- 直接输出Markdown表格格式，提取所有数据
- 保持原始数据的精确性，不要遗漏任何数字或文字
- 格式示例：| 列1 | 列2 | 列3 |
- 不要添加"表格："前缀或任何描述文字

如果是数学公式或方程式：
- 只输出LaTeX代码，不要任何额外文字
- 例如：$\\sigma = 25.5$ 或 $$\\frac{{a}}{{b}} = c$$

如果是技术图表、流程图、示意图：
- 输出格式：图表类型：一句话描述主要内容和用途
- 例如：流程图：显示数据处理的三个主要步骤及其顺序关系

如果是技术图纸、工程图、建筑图：
- 输出格式：图纸类型：一句话描述主要结构和关键尺寸标注
- 例如：机械零件图：螺纹紧固件尖端设计，锥角45°±5°，长度y

如果是包含文字的图像：
- 准确提取所有文字内容，保持原始格式

{context_section}

请分析图像并按上述格式输出："""


FORMULA_ANALYSIS_PROMPT = """Extract and convert all mathematical formulas from this image to LaTeX format.

Requirements:
1. Use inline math ($...$) for inline formulas - EXACTLY ONE $ on each side
2. Use display math ($$...$$) for block formulas - EXACTLY TWO $$ on each side
3. DO NOT use $$$$...$$$$  (four dollar signs) - this is WRONG
4. Preserve all mathematical symbols and notation
5. Maintain formula structure and relationships
6. Output ONLY the LaTeX code, no explanations or extra text

Example correct output:
$$c = \\frac{h}{l} \\times 100$$

Formula:"""


TABLE_ANALYSIS_PROMPT = """Extract this table data and convert to Markdown table format.

Requirements:
1. Preserve all data accurately (numbers, text, symbols)
2. Maintain table structure (rows and columns)
3. Use proper Markdown table syntax: | Column 1 | Column 2 |
4. Do NOT add "Table:" prefix or descriptions
5. Output ONLY the Markdown table

Table:"""


def build_context_enhanced_prompt(base_prompt: str, block_context: dict = None) -> str:
    """
    Build a context-enhanced prompt using surrounding text information.
    
    Args:
        base_prompt: Base prompt template (should contain {context_section} placeholder)
        block_context: Dictionary containing context information:
            - before_text: Text before the element
            - after_text: Text after the element
            - original_alt_text: Original alt text/description
            - block_type: Detected block type
            
    Returns:
        Enhanced prompt with context information
    """
    if not block_context:
        return base_prompt.format(context_section="")
    
    # Extract context information
    before_text = block_context.get('before_text', '').strip()
    after_text = block_context.get('after_text', '').strip()
    original_alt_text = block_context.get('original_alt_text', '').strip()
    block_type = block_context.get('block_type', '').strip()
    
    # Build context section if we have surrounding text
    context_parts = []
    
    if before_text or after_text or original_alt_text:
        context_parts.append("**文档上下文信息：**")
        
        if before_text:
            # Limit context length to avoid overwhelming the prompt
            truncated_before = before_text[-200:] if len(before_text) > 200 else before_text
            context_parts.append(f"前文：{truncated_before}")
        
        if after_text:
            # Limit context length to avoid overwhelming the prompt
            truncated_after = after_text[:200] if len(after_text) > 200 else after_text
            context_parts.append(f"后文：{truncated_after}")
        
        if original_alt_text:
            context_parts.append(f"原始描述：{original_alt_text}")
        
        if block_type:
            context_parts.append(f"推断类型：{block_type}")
        
        context_parts.append("请结合上下文信息来理解图像的用途和含义。")
    
    # Build the context section
    if context_parts:
        context_section = "\n".join(context_parts) + "\n"
    else:
        context_section = ""
    
    return base_prompt.format(context_section=context_section)

