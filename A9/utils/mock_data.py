import random
from typing import List


POSITIVE_COMMENTS = [
    "物流非常快，第二天就收到了。",
    "这款手机真的太棒了，运行非常流畅。",
    "客服态度很好，问题处理得很及时。",
    "包装很精致，送人也很有面子。",
    "拍照效果清晰，夜景表现超出预期。",
    "音质很好，低音很有力量。",
]

NEGATIVE_COMMENTS = [
    "包装破损严重，里面还有划痕。",
    "电池续航太差，用半小时就没电了。",
    "屏幕画质太垃圾了，看视频很难受。",
    "发热明显，玩游戏十分钟就开始烫手。",
    "售后响应很慢，等了三天还没解决。",
    "在太阳底下根本看不清屏幕上的字。",
]

NEUTRAL_COMMENTS = [
    "价格还可以，和同类产品差不多。",
    "今天收到快递了。",
    "外观和图片基本一致。",
    "功能比较常规，没有特别惊喜。",
    "说明书内容比较简单。",
    "颜色是黑色，机身重量适中。",
]


def generate_mock_comments() -> List[str]:
    """Generate 10 to 15 mock product comments with mixed sentiments."""
    comments = []
    comments.extend(random.sample(POSITIVE_COMMENTS, 3))
    comments.extend(random.sample(NEGATIVE_COMMENTS, 3))
    comments.extend(random.sample(NEUTRAL_COMMENTS, 3))

    all_comments = POSITIVE_COMMENTS + NEGATIVE_COMMENTS + NEUTRAL_COMMENTS
    target_size = random.randint(10, 15)
    remaining = [comment for comment in all_comments if comment not in comments]
    comments.extend(random.sample(remaining, target_size - len(comments)))
    random.shuffle(comments)
    return comments
