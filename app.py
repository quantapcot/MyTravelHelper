
import streamlit as st
import torch
from nlp import TravelNLP


st.set_page_config(
    page_title='MyTravelHelper',
    page_icon='🌍',
    layout='wide'
)


@st.cache_resource
def get_engine():
    torch.set_num_threads(2)
    return TravelNLP()


st.title('🌍 MyTravelHelper')

st.caption(
    'Ứng dụng hỗ trợ phân tích đánh giá '
    'và nhu cầu của khách du lịch.'
)


mode = st.radio(
    'Chọn chức năng',
    [
        'Phân tích đánh giá chuyến đi',
        'Phân tích yêu cầu du lịch',
        'Xác định chủ đề đánh giá'
    ]
)

st.divider()


# Thay đổi hướng dẫn nhập liệu theo chức năng.
if mode == 'Phân tích yêu cầu du lịch':
    input_label = 'Bạn đang cần hỗ trợ gì cho chuyến đi?'
    placeholder = 'Ví dụ: Tôi muốn đặt tour đi Đà Lạt vào ngày 20/12/2026.'
else:
    input_label = 'Nhập đánh giá về chuyến đi'
    placeholder = 'Ví dụ: Phòng sạch, nhân viên nhiệt tình nhưng giá hơi cao.'


text = st.text_area(
    input_label,
    height=150,
    max_chars=400,
    placeholder=placeholder
)


# Tên hiển thị của các loại thực thể.
ENTITY_NAMES = {
    'LOCATION': 'Địa điểm',
    'DATETIME': 'Thời gian',
    'PERSON': 'Tên người',
    'ORGANIZATION': 'Tổ chức',
    'MONEY': 'Số tiền',
    'QUANTITY': 'Số lượng',
    'DATE': 'Ngày tháng',
    'TIME': 'Thời gian'
}


if st.button('Phân tích', type='primary'):

    if not text.strip():
        st.warning('Vui lòng nhập nội dung cần phân tích.')

    else:
        try:
            with st.spinner('Đang phân tích nội dung...'):

                engine = get_engine()

                # 1. Phân tích đánh giá chuyến đi.
                if mode == 'Phân tích đánh giá chuyến đi':

                    overall = engine.sentiment(text)
                    rows = engine.aspects(text)

                    st.subheader('Đánh giá chung')

                    col1, col2 = st.columns(2)

                    col1.metric(
                        'Kết quả đánh giá',
                        overall['label']
                    )

                    col2.metric(
                        'Điểm dự đoán của mô hình',
                        f"{overall['score']:.3f}"
                    )

                    st.subheader('Đánh giá chi tiết')

                    if rows:

                        table = [
                            {
                                'Tiêu chí': row['aspect'].capitalize(),
                                'Nội dung đánh giá': row['evidence'],
                                'Kết quả': row['sentiment'],
                                'Điểm nhận diện tiêu chí': round(
                                    row['aspect_score'], 4
                                ),
                                'Điểm phân tích cảm xúc': round(
                                    row['sentiment_score'], 4
                                )
                            }
                            for row in rows
                        ]

                        st.dataframe(
                            table,
                            hide_index=True,
                            use_container_width=True
                        )

                    else:
                        st.info(
                            'Chưa xác định được tiêu chí '
                            'cụ thể trong đánh giá.'
                        )

                # 2. Phân tích yêu cầu du lịch.
                elif mode == 'Phân tích yêu cầu du lịch':

                    intent = engine.intent(text)
                    entities = engine.entities(text)

                    st.subheader('Nhu cầu của khách du lịch')

                    col1, col2 = st.columns(2)

                    col1.metric(
                        'Nhu cầu được xác định',
                        intent['label'].capitalize()
                    )

                    col2.metric(
                        'Điểm dự đoán của mô hình',
                        f"{intent['score']:.3f}"
                    )

                    st.subheader('Thông tin chuyến đi')

                    if entities:

                        table = [
                            {
                                'Loại thông tin': ENTITY_NAMES.get(
                                    item['entity'],
                                    item['entity']
                                ),
                                'Nội dung': item['text'],
                                'Điểm nhận diện': (
                                    round(item['score'], 4)
                                    if item['score'] is not None
                                    else None
                                ),
                                'Phương pháp nhận diện': (
                                    'Quy tắc ngày tháng (Regex)'
                                    if item.get('source') == 'Regex'
                                    else 'Mô hình NER'
                                )
                            }
                            for item in entities
                        ]

                        st.dataframe(
                            table,
                            hide_index=True,
                            use_container_width=True
                        )

                    else:
                        st.info(
                            'Chưa tìm thấy thông tin cụ thể '
                            'về địa điểm, thời gian hoặc các thông tin khác.'
                        )

                # 3. Xác định chủ đề đánh giá.
                else:

                    topics = engine.topics(text)

                    st.subheader('Các chủ đề được đề cập')

                    if topics:

                        table = [
                            {
                                'Chủ đề': item['label'].capitalize(),
                                'Điểm nhận diện': round(
                                    item['score'], 4
                                )
                            }
                            for item in topics
                        ]

                        st.dataframe(
                            table,
                            hide_index=True,
                            use_container_width=True,
                            column_config={
                                'Điểm nhận diện':
                                    st.column_config.ProgressColumn(
                                        'Điểm nhận diện',
                                        min_value=0.0,
                                        max_value=1.0,
                                        format='%.4f'
                                    )
                            }
                        )

                    else:
                        st.info(
                            'Chưa xác định được chủ đề '
                            'trong nội dung đánh giá.'
                        )

        except Exception as exc:
            st.error(
                'Không thể phân tích nội dung. '
                'Vui lòng kiểm tra kết nối và bộ nhớ máy.'
            )
            st.exception(exc)


st.divider()

st.caption(
    'Kết quả được phân tích bằng các mô hình Hugging Face '
    'chạy trực tiếp trên CPU, kết hợp với các quy tắc xử lý văn bản. '
    'Điểm dự đoán phản ánh kết quả của mô hình, '
    'không phải độ chính xác tuyệt đối. '
    'Thông tin nhận diện bằng Regex không có điểm dự đoán.'
)
