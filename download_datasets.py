import os
import pandas as pd
import random


def create_sample_datasets():
    """创建示例数据集"""
    data_dir = "../data"
    os.makedirs(data_dir, exist_ok=True)

    print("创建示例数据集...")

    # 英语评论模板
    english_templates = [
        "This is a {adjective} product {sentiment}",
        "I {verb} this {noun} {sentiment}",
        "The {noun} is {adjective} {sentiment}",
        "{adjective} quality and {adjective} service {sentiment}",
        "Would {verb} recommend this {noun} {sentiment}",
        "Not what I expected but {adjective} {sentiment}",
        "Very {adjective} experience with this {noun} {sentiment}",
        "The {noun} arrived {adjective} and works {adjective} {sentiment}",
        "{adjective} value for money {sentiment}",
        "I am {adjective} with this purchase {sentiment}"
    ]

    english_adjectives = ["great", "excellent", "good", "average", "poor", "terrible", "amazing", "disappointing",
                          "fantastic", "ok"]
    english_verbs = ["love", "like", "enjoy", "dislike", "hate", "recommend", "appreciate", "value", "admire", "regret"]
    english_nouns = ["product", "item", "service", "experience", "quality", "delivery", "customer service", "purchase",
                     "value", "performance"]

    # 生成大量英语评论数据
    english_data = []
    for i in range(10000):  # 生成10000条英语评论
        template = random.choice(english_templates)
        adjective = random.choice(english_adjectives)
        verb = random.choice(english_verbs)
        noun = random.choice(english_nouns)

        # 根据形容词确定情感倾向和标签
        if adjective in ["great", "excellent", "good", "amazing", "fantastic"]:
            sentiment = ""
            label = random.choices([4, 5], weights=[0.3, 0.7])[0]  # 偏向5星
        elif adjective in ["average", "ok"]:
            sentiment = ""
            label = 3
        else:
            sentiment = ""
            label = random.choices([1, 2], weights=[0.7, 0.3])[0]  # 偏向1星

        text = template.format(
            adjective=adjective,
            verb=verb,
            noun=noun,
            sentiment=sentiment
        )

        english_data.append(f"{text}\t{label}")

    english_path = os.path.join(data_dir, "english_reviews.tsv")
    with open(english_path, 'w', encoding='utf-8') as f:
        f.write("text\tlabel\n")
        for line in english_data:
            f.write(line + "\n")

    print(f"创建英语示例数据集: {english_path} (共{len(english_data)}条数据)")

    # 尼泊尔语评论模板
    nepali_templates = [
        "यो {adjective} उत्पादन हो {sentiment}",
        "मलाई यो {noun} {verb} {sentiment}",
        "यो {noun} {adjective} छ {sentiment}",
        "{adjective} गुणस्तर र {adjective} सेवा {sentiment}",
        "यस {noun} को सिफारिस गर्छु {sentiment}",
        "मैले सोचेको जस्तो तथापि {adjective} {sentiment}",
        "यो {noun} संग {adjective} अनुभव {sentiment}",
        "यो {noun} {adjective} आयो र {adjective} काम गर्छ {sentiment}",
        "पैसाको लागि {adjective} मूल्य {sentiment}",
        "म यस खरिदबाट {adjective} छु {sentiment}"
    ]

    nepali_adjectives = ["राम्रो", "उत्कृष्ट", "ठीक", "सामान्य", "नराम्रो", "भयानक", "आश्चर्यजनक", "निराशाजनक",
                         "अद्भुत", "मध्यम"]
    nepali_verbs = ["मन पर्छ", "मन पर्यो", "रुचाउँछ", "रुचाएन", "घृणा गर्छु", "सिफारिस गर्छु", "कदर गर्छु",
                    "मूल्याङ्कन गर्छु", "प्रशंसा गर्छु", "पछुतो छ"]
    nepali_nouns = ["उत्पादन", "वस्तु", "सेवा", "अनुभव", "गुणस्तर", "वितरण", "ग्राहक सेवा", "खरिद", "मूल्य", "प्रदर्शन"]

    # 生成大量尼泊尔语评论数据
    nepali_data = []
    for i in range(10000):  # 生成10000条尼泊尔语评论
        template = random.choice(nepali_templates)
        adjective = random.choice(nepali_adjectives)
        verb = random.choice(nepali_verbs)
        noun = random.choice(nepali_nouns)

        # 根据形容词确定情感倾向和标签
        if adjective in ["राम्रो", "उत्कृष्ट", "ठीक", "आश्चर्यजनक", "अद्भुत"]:
            sentiment = ""
            label = random.choices([4, 5], weights=[0.3, 0.7])[0]  # 偏向5星
        elif adjective in ["सामान्य", "मध्यम"]:
            sentiment = ""
            label = 3
        else:
            sentiment = ""
            label = random.choices([1, 2], weights=[0.7, 0.3])[0]  # 偏向1星

        text = template.format(
            adjective=adjective,
            verb=verb,
            noun=noun,
            sentiment=sentiment
        )

        nepali_data.append(f"{text}\t{label}")

    nepali_path = os.path.join(data_dir, "nepali_reviews.tsv")
    with open(nepali_path, 'w', encoding='utf-8') as f:
        f.write("text\tlabel\n")
        for line in nepali_data:
            f.write(line + "\n")

    print(f"创建尼泊尔语示例数据集: {nepali_path} (共{len(nepali_data)}条数据)")
    print("数据集创建完成!")


if __name__ == "__main__":
    create_sample_datasets()