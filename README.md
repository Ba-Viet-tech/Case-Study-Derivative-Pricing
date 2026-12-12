## Stock Price Forecasting — VIC

### English

This project was completed as part of a three-member group assignment for the Financial Mathematics Models course. It applies supervised regression models to forecast the daily closing price of VIC, a stock listed on the Vietnamese stock market.

#### My contribution
I was responsible for the **Supervised Learning: Regression** section, including Case Study 2 and selected exercises. The work covers data preprocessing, feature engineering, model training, and performance comparison.

#### Methodology
- Prepared daily stock data and created price-based and technical indicator features.
- Selected features and scaled the data using `StandardScaler`, fitted on the training set.
- Split the data chronologically into training (80%) and test (20%) sets.
- Compared 11 regression models, including Linear Regression, Lasso, ElasticNet, Decision Tree, KNN, SVR, Random Forest, Gradient Boosting, Extra Trees, AdaBoost, and MLP.
- Evaluated model performance using cross-validation and test-set error metrics.

#### Data and best result
- Stock: VIC
- Data period: June 25, 2025 – June 24, 2026
- Observations: 249 trading days
- Best-performing model in the reported comparison: **Lasso**
- Test RMSE: **6,495.91 VND**
- Test MAE: **4,927.54 VND**
- Test MAPE: **2.34%**

The results describe this dataset and experimental setup; they should not be interpreted as a guarantee of future stock prices.

---

## Dự báo giá cổ phiếu VIC

### Tiếng Việt

Đây là một nội dung trong đồ án nhóm ba thành viên của học phần **Mô hình Toán Tài chính**. Dự án áp dụng các mô hình hồi quy học có giám sát để dự báo giá đóng cửa hằng ngày của cổ phiếu VIC trên thị trường chứng khoán Việt Nam.

#### Phần tôi phụ trách
Tôi phụ trách nội dung **Supervised Learning: Regression**, bao gồm Case Study 2 và một số bài tập được phân công. Công việc gồm tiền xử lý dữ liệu, xây dựng đặc trưng, huấn luyện mô hình và so sánh hiệu suất dự báo.

#### Phương pháp thực hiện
- Tiền xử lý dữ liệu giá cổ phiếu theo ngày và xây dựng các đặc trưng từ giá cùng các chỉ báo kỹ thuật.
- Lựa chọn đặc trưng và chuẩn hóa dữ liệu bằng `StandardScaler`, chỉ khớp bộ chuẩn hóa trên tập huấn luyện.
- Chia dữ liệu theo thứ tự thời gian thành tập huấn luyện (80%) và tập kiểm tra (20%).
- So sánh 11 mô hình hồi quy, gồm Linear Regression, Lasso, ElasticNet, Decision Tree, KNN, SVR, Random Forest, Gradient Boosting, Extra Trees, AdaBoost và MLP.
- Đánh giá mô hình bằng kiểm định chéo và các chỉ số sai số trên tập kiểm tra.

#### Dữ liệu và kết quả nổi bật
- Mã cổ phiếu: VIC
- Thời gian dữ liệu: 25/06/2025 – 24/06/2026
- Số quan sát: 249 phiên giao dịch
- Mô hình có kết quả tốt nhất trong phần so sánh được báo cáo: **Lasso**
- RMSE trên tập kiểm tra: **6.495,91 VND**
- MAE trên tập kiểm tra: **4.927,54 VND**
- MAPE trên tập kiểm tra: **2,34%**

Các kết quả này phản ánh bộ dữ liệu và thiết lập thực nghiệm của dự án, không bảo đảm giá cổ phiếu trong tương lai.
