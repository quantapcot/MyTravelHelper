# MyTravelHelper

Ứng dụng phân tích review và yêu cầu du lịch bằng tiếng Việt, inference CPU tại máy chạy ứng dụng. Không sử dụng Inference Providers hoặc API trả phí.

## Chạy trên Windows (PowerShell/Anaconda Prompt)

```powershell
conda create -n travelhelper python=3.11 -y
conda activate travelhelper
python -m pip install -r requirements.txt
python -m pip install ipykernel jupyter
python -m ipykernel install --user --name travelhelper --display-name "Python (travelhelper)"
```

Mở `MyTravelHelper.ipynb` trong VS Code, chọn kernel `Python (travelhelper)`, chạy tuần tự và lưu output. Model tự tải lần đầu, cần Internet và dung lượng đĩa trống. Không nộp model cache.

```powershell
python -m streamlit run app.py
```

## Deploy

1. Tạo GitHub repository và đẩy các file trong thư mục này (không đẩy cache).
2. Vào https://share.streamlit.io/ và đăng nhập, chọn Create app, chọn repo và branch, main file `app.py`.
3. Chọn Python 3.11 trong Advanced settings nếu có. Deploy và xem logs.
4. Thử cả ba chế độ, ghi URL thật, ảnh chụp/kết quả test thực tế vào notebook.

Ứng dụng chỉ giữ một model trong RAM để giảm bộ nhớ; đổi task sẽ tải lại từ cache đĩa. Không bảo đảm luôn nằm trong giới hạn RAM cloud. Nếu lỗi tài nguyên, kiểm tra logs, reboot và thử từng chức năng; cần tối ưu thêm nếu vẫn lỗi. Các model chưa được chạy thực tế trong môi trường tạo bộ code này.
