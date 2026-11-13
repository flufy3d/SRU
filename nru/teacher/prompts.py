"""B1 reference-image prompts for the three visual styles.

The character design is reused as-is (author-approved): adult Mingyue with the
blue hair, whale-fin ears, blue eyes and white/navy outfit.  Only the rendering
style changes so the comparison is fair.
"""

from __future__ import annotations

from pathlib import Path

STYLE_LABELS = {
    "anime": "二次元赛璐璐",
    "3dcg": "3D CG 卡通",
    "photo": "真人写实",
}

STYLE_PROMPTS = {
    "anime": (
        "日系赛璐璐动画风格，干净线稿，平涂为主，柔和渐变阴影，轻微厚涂高光；"
        "色彩通透，电影级布光；官方角色设定图质感。"
    ),
    "3dcg": (
        "高品质 3D CG 卡通风格，现代游戏角色的三渲二/卡通渲染，体积感强，"
        "柔和次表面散射，精细发丝与布料质感，电影级景深与轮廓光；避免塑料感。"
    ),
    "photo": (
        "真人写实电影感，真实皮肤质感与发丝，真实布料，浅景深，电影级灯光；"
        "保留蓝发、鲸鳍耳、蓝眼、白蓝礼服的识别点；避免 CG 感和过度磨皮。"
    ),
}

_IDENTITY = (
    "图1是角色身份参考：成年女性「溟月」，20岁出头，7.5头身，成年比例，"
    "不是Q版、不是萝莉。深海军蓝长发，发尾青色渐变，长侧刘海，后发到腰；"
    "青蓝色虹膜，深蓝虹膜环，清澈高光；头两侧有鲸鱼鳍状耳，深蓝外缘、"
    "半透明青色膜、边缘微光。服装：白色高领衬衫、海军蓝束腰马甲、黄铜扣、"
    "蓝宝石领结、深蓝百褶裙、白色荷叶边围裙、短海军披肩，小鲸尾胸针。"
    "不要帽子、眼镜、手持物。"
)

_COMPOSITION = (
    "图2是构图参考：请严格保持图2的相机、人物位置、头部大小、肩线、景别和"
    "1:1方形构图；把图2中的灰色人偶替换为图1的角色。"
)

_SCENE = (
    "场景：深夜深海观测休息室。身后是弧形玻璃舷窗，深蓝海水、远处鲸影、"
    "柔和焦散光斑；左侧黄铜台灯提供暖色轮廓光；深蓝/青色主调，金色点缀；"
    "背景大结构简洁，竖向窗框，低频细节；无文字、无水印、无多余人物。"
)

_FRAMING = (
    "构图：1:1方形，半身胸像，人物居中，头顶留约8-10%边距，下巴约在画面55%，"
    "肩线在底部；不要露手。"
)


def build_b1_prompt(style: str) -> str:
    try:
        style_text = STYLE_PROMPTS[style]
    except KeyError as exc:
        raise KeyError(f"unknown style {style!r}; choose from {sorted(STYLE_PROMPTS)}") from exc
    return "\n\n".join([_IDENTITY, _COMPOSITION, _SCENE, _FRAMING, "风格：" + style_text])


def build_b1_payload(identity_url: str, composition_url: str, style: str) -> dict:
    return {
        "imageUrls": [identity_url, composition_url],
        "prompt": build_b1_prompt(style),
        "aspectRatio": "1:1",
        "resolution": "2k",
        "thinkingLevel": "high",
    }


def default_identity_ref(project_root: Path) -> Path:
    # Exact face crop from the author-approved Live2D texture.
    return project_root / "data" / "teacher" / "refs" / "mingyue_face.png"


def default_composition_ref(project_root: Path) -> Path:
    # Grey-frame-matched bust crop used as the B1 composition reference.
    return project_root / "data" / "teacher" / "refs" / "mingyue_b1_comp.png"
