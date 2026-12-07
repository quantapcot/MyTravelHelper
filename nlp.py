
import gc
import re
from datetime import date
from threading import RLock

from transformers import pipeline


MODELS = {
    'sentiment': (
        'text-classification',
        '5CD-AI/Vietnamese-Sentiment-visobert'
    ),
    'zero_shot': (
        'zero-shot-classification',
        'MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli'
    ),
    'ner': (
        'token-classification',
        'Keithsel/Aster-Vietnamese-NER-MiniLM'
    ),
}


SENTIMENT_NAMES = {
    'POS': 'Tích cực',
    'NEG': 'Tiêu cực',
    'NEU': 'Trung lập',
    'LABEL_0': 'Tiêu cực',
    'LABEL_1': 'Tích cực',
    'LABEL_2': 'Trung lập'
}


INTENTS = [
    'tìm khách sạn',
    'đặt tour du lịch',
    'hỏi đường',
    'tìm nhà hàng',
    'tìm phương tiện di chuyển',
    'hỏi thông tin du lịch khác'
]


TOPICS = [
    'giá cả và chi phí',
    'dịch vụ và nhân viên',
    'phòng nghỉ và lưu trú',
    'ẩm thực và đồ ăn',
    'phương tiện di chuyển',
    'địa điểm tham quan'
]


ASPECTS = TOPICS[:4]

THRESHOLD = 0.85
MIN_MARGIN = 0.15


# Từ khóa hỗ trợ xác định chủ đề và khía cạnh.
TOPIC_KEYWORDS = {
    'giá cả và chi phí': [
        'giá', 'chi phí', 'đắt', 'rẻ',
        'tiền', 'phụ thu', 'ngân sách',
        'giá cả', 'giá tiền', 'tốn kém',
        'phải chăng', 'giá vé'
    ],

    'dịch vụ và nhân viên': [
        'dịch vụ', 'nhân viên', 'phục vụ',
        'lễ tân', 'thái độ', 'hỗ trợ',
        'chăm sóc khách hàng', 'hướng dẫn viên'
    ],

    'phòng nghỉ và lưu trú': [
        'phòng', 'khách sạn', 'homestay',
        'resort', 'chỗ ở', 'lưu trú',
        'giường', 'nệm', 'nhà nghỉ',
        'phòng tắm', 'điều hòa'
    ],

    'ẩm thực và đồ ăn': [
        'đồ ăn', 'món ăn', 'thức ăn',
        'ẩm thực', 'nhà hàng', 'quán ăn',
        'bữa sáng', 'bữa trưa', 'bữa tối',
        'hải sản', 'buffet', 'đồ uống'
    ],

    'phương tiện di chuyển': [
        'xe', 'vé xe', 'taxi',
        'xe buýt', 'máy bay', 'tàu',
        'di chuyển', 'phương tiện',
        'vé máy bay', 'xe khách',
        'thuê xe', 'xe đưa đón'
    ],

    'địa điểm tham quan': [
        'tham quan', 'địa điểm', 'danh lam',
        'thắng cảnh', 'cảnh đẹp',
        'bãi biển', 'bảo tàng',
        'khu du lịch', 'điểm đến',
        'công viên', 'phong cảnh'
    ]
}


# Các cụm từ thể hiện ý định của người dùng.
INTENT_KEYWORDS = {
    'tìm khách sạn': [
        'tìm khách sạn', 'đặt khách sạn',
        'đặt phòng', 'tìm phòng',
        'tìm homestay', 'đặt homestay',
        'tìm chỗ ở', 'thuê phòng',
        'gợi ý khách sạn'
    ],

    'đặt tour du lịch': [
        'đặt tour', 'book tour',
        'mua tour', 'đăng ký tour',
        'tìm tour', 'tham gia tour',
        'gợi ý tour'
    ],

    'hỏi đường': [
        'hỏi đường', 'chỉ đường',
        'đường đi', 'đi đường nào',
        'đến bằng đường nào',
        'đi như thế nào', 'ở đâu'
    ],

    'tìm nhà hàng': [
        'tìm nhà hàng', 'đặt bàn',
        'tìm quán ăn', 'ăn ở đâu',
        'gợi ý nhà hàng', 'quán ăn ngon',
        'tìm chỗ ăn'
    ],

    'tìm phương tiện di chuyển': [
        'thuê xe', 'đặt xe',
        'tìm xe', 'bắt xe',
        'mua vé xe', 'đặt vé xe',
        'đặt vé máy bay', 'tìm taxi',
        'mua vé máy bay', 'đặt vé tàu'
    ],

    'hỏi thông tin du lịch khác': [
        'thời tiết', 'kinh nghiệm du lịch',
        'thông tin du lịch', 'mùa du lịch',
        'lịch trình du lịch'
    ]
}


# Nhận diện ngày tháng dạng dd/mm/yyyy, dd-mm-yyyy.
DATE_PATTERN = re.compile(
    r'\b(\d{1,2})([/-])(\d{1,2})\2(\d{4})\b'
)


class TravelNLP:
    """Xử lý văn bản du lịch bằng các model Hugging Face."""

    def __init__(self):
        self._name = None
        self._pipe = None
        self._lock = RLock()

    def _load(self, name):
        # Chỉ giữ một pipeline trong RAM tại một thời điểm.
        if self._name != name or self._pipe is None:
            self._pipe = None
            self._name = None

            gc.collect()

            task, model = MODELS[name]

            self._pipe = pipeline(
                task,
                model=model,
                device=-1,
                model_kwargs={'use_safetensors': True},
                trust_remote_code=False
            )

            self._name = name

        return self._pipe

    def _run(self, name, text, **kwargs):
        with self._lock:
            return self._load(name)(text, **kwargs)

    def _split_clauses(self, text):
        # Tách câu và các mệnh đề có ý nghĩa đối lập.
        parts = re.split(
            r'[.!?;\n,]+|'
            r'\b(?:nhưng|tuy nhiên|mặc dù|còn|song)\b',
            text,
            flags=re.I
        )

        return [
            part.strip()
            for part in parts
            if part.strip()
        ]

    def _match_keywords(self, text, keyword_map):
        text = text.casefold()
        matches = []

        for label, keywords in keyword_map.items():
            for keyword in keywords:
                pattern = (
                    r'(?<!\w)'
                    + re.escape(keyword.casefold())
                    + r'(?!\w)'
                )

                if re.search(pattern, text):
                    matches.append(label)
                    break

        return matches

    # 1. Sentiment Analysis
    def sentiment(self, text):
        result = self._run(
            'sentiment',
            text,
            truncation=True,
            max_length=256
        )[0]

        return {
            'label': SENTIMENT_NAMES.get(
                result['label'],
                result['label']
            ),
            'score': float(result['score'])
        }

    # Hàm Zero-Shot Classification dùng chung.
    def _classify(self, text, labels, multi_label, template):
        result = self._run(
            'zero_shot',
            text,
            candidate_labels=labels,
            multi_label=multi_label,
            hypothesis_template=template
        )

        return [
            {
                'label': label,
                'score': float(score)
            }
            for label, score in zip(
                result['labels'],
                result['scores']
            )
        ]

    # Lọc kết quả Zero-Shot bằng từ khóa và score.
    def _select_topics(self, text, labels):
        keyword_matches = self._match_keywords(
            text,
            TOPIC_KEYWORDS
        )

        result = self._classify(
            text,
            labels,
            True,
            'Nội dung này đề cập đến {}.'
        )

        # Nếu có từ khóa rõ ràng, chỉ giữ các chủ đề phù hợp.
        if keyword_matches:
            return [
                item for item in result
                if item['label'] in keyword_matches
            ]

        # Nếu không có từ khóa, sử dụng dự đoán của model.
        if not result:
            return []

        best = result[0]

        second_score = (
            result[1]['score']
            if len(result) > 1
            else 0.0
        )

        # Tránh trả về quá nhiều nhãn khi model không chắc chắn.
        if (
            best['score'] >= THRESHOLD
            and best['score'] - second_score >= MIN_MARGIN
        ):
            return [best]

        return []

    # 2. Intent Classification
    def intent(self, text):
        result = self._classify(
            text,
            INTENTS,
            False,
            'Mục đích của yêu cầu này là {}.'
        )

        keyword_matches = self._match_keywords(
            text,
            INTENT_KEYWORDS
        )

        # Ưu tiên ý định có bằng chứng từ cụm từ trong câu.
        if keyword_matches:
            selected = [
                item for item in result
                if item['label'] in keyword_matches
            ]

            if selected:
                return selected[0]

        # Nếu không khớp từ khóa, dùng kết quả của model.
        return result[0]

    # 3. Topic Classification
    def topics(self, text):
        clauses = self._split_clauses(text)
        topic_scores = {}

        for clause in clauses:
            selected = self._select_topics(
                clause,
                TOPICS
            )

            for item in selected:
                label = item['label']
                score = item['score']

                # Một chủ đề xuất hiện nhiều lần chỉ lưu một lần.
                if label not in topic_scores:
                    topic_scores[label] = score
                else:
                    topic_scores[label] = max(
                        topic_scores[label],
                        score
                    )

        result = [
            {
                'label': label,
                'score': score
            }
            for label, score in topic_scores.items()
        ]

        return sorted(
            result,
            key=lambda item: item['score'],
            reverse=True
        )

    # 4. Named Entity Recognition
    def entities(self, text):
        result = self._run(
            'ner',
            text,
            aggregation_strategy='simple'
        )

        dates = []

        # Regex bổ sung ngày tháng đầy đủ.
        for match in DATE_PATTERN.finditer(text):
            day = int(match.group(1))
            month = int(match.group(3))
            year = int(match.group(4))

            # Kiểm tra ngày tháng hợp lệ.
            try:
                date(year, month, day)
            except ValueError:
                continue

            dates.append({
                'entity': 'DATETIME',
                'text': match.group(),
                'score': None,
                'source': 'Regex',
                'start': match.start(),
                'end': match.end()
            })

        rows = []

        for item in result:
            start = item['start']
            end = item['end']

            if start is None or end is None:
                continue

            # Loại bỏ thực thể bị trùng với ngày tháng
            # đã được Regex nhận diện đầy đủ.
            overlap = any(
                start < d['end'] and end > d['start']
                for d in dates
            )

            if overlap:
                continue

            rows.append({
                'entity': item['entity_group'],
                'text': text[start:end],
                'score': float(item['score']),
                'source': 'NER',
                'start': start,
                'end': end
            })

        rows.extend(dates)

        # Sắp xếp theo thứ tự xuất hiện trong văn bản.
        rows.sort(key=lambda item: item['start'])

        return [
            {
                'entity': item['entity'],
                'text': item['text'],
                'score': item['score'],
                'source': item['source']
            }
            for item in rows
        ]

    # 5. Aspect-Based Sentiment Analysis
    def aspects(self, text):
        clauses = self._split_clauses(text)
        matches = []

        # Hoàn thành Zero-Shot trước để hạn chế đổi model.
        for clause in clauses:
            selected = self._select_topics(
                clause,
                ASPECTS
            )

            if selected:
                matches.append((clause, selected))

        rows = []

        # Phân tích cảm xúc của từng mệnh đề.
        for clause, selected in matches:
            sentiment = self.sentiment(clause)

            for item in selected:
                rows.append({
                    'aspect': item['label'],
                    'evidence': clause,
                    'aspect_score': item['score'],
                    'sentiment': sentiment['label'],
                    'sentiment_score': sentiment['score']
                })

        return rows
