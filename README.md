# fraud-stream

Đồ án đa ngành, nhóm 8: học máy trực tuyến trên dữ liệu dòng cho phát hiện gian lận thẻ tín dụng thời gian thực.

Thành viên: Phạm Anh Quân, Tôn Vĩnh.

## Cấu trúc

```
src/fraudstream/   code chính (import được: from fraudstream import ...)
  evaluation.py    vòng prequential + metric (PR-AUC, Precision@k, Card Precision@k, latency)
notebooks/         EDA, thí nghiệm
tests/             test (pytest)
scripts/           check_env.ps1 và script tiện ích
report/            báo cáo (bản chính trên Overleaf)
data/              dữ liệu sinh ra (không đưa lên git)
external/          repo ngoài, ví dụ fraud-detection-handbook (không đưa lên git)
```

## Cài đặt (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
git clone https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook external/fraud-detection-handbook
powershell -ExecutionPolicy Bypass -File .\scripts\check_env.ps1
pytest
```

## Quy ước

- Dữ liệu dùng đúng tên cột của generator handbook: `TRANSACTION_ID`, `TX_DATETIME`, `CUSTOMER_ID`, `TERMINAL_ID`, `TX_AMOUNT`, `TX_FRAUD`.
- Mô hình theo API của River: `predict_proba_one(x)` và `learn_one(x, y)`.
- Mỗi người làm trên branch riêng (`vinh/...`, `quan/...`), merge vào `main` qua pull request.
- Không commit dữ liệu, `.venv` hay kết quả chạy.

## Sử dụng module đánh giá

```python
from river import linear_model, preprocessing
from fraudstream.evaluation import prequential, summarize

model = preprocessing.StandardScaler() | linear_model.LogisticRegression()
records = prequential(df, model, features=["TX_AMOUNT"], label_delay_days=7)
print(summarize(records, k=100))
```
