# geomem-lab — Ngưỡng bộ nhớ hình học reach-r

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế trong
*Geometric Memory Thresholds and Hidden Bias in Learning Equilibrium States*
(Kim-Morgen, Wang, Ma; arXiv:2612.40083, nộp 23/12/2026). Lab chỉ đọc
abstract của bài báo: **không** tái lập chứng minh, thứ tự folded-shell/
Karakhanyan-Riordan, ESS > 0,9 trên lưới Ising 12³ hay số mũ tới hạn gốc.
Mọi định nghĩa dưới đây là hình thức hoá của lab; số liệu là của lab.

## Hình thức hoá

- Spin `s_i ∈ {+1, -1}` trên đồ thị tương tác; trọng số Boltzmann exact
  `w(s) = q^(số cạnh bất đồng) · u^(số spin +1)`, `q, u` hữu tỉ dương
  (`q = e^(-2βJ)`; `q < 1` sắt từ, `q = 1` nhiệt độ vô hạn, `q > 1` phản
  sắt từ; `u` là trường ngoài).
- Thứ tự sinh `π`: mô hình **reach-r** yêu cầu điều kiện
  `P(s_{π_k} | các spin đã sinh)` chỉ phụ thuộc `r` spin sinh gần nhất.
  `R(π)` là span dài nhất của một cạnh theo vị trí trong `π`.
- Dưới ngưỡng, mô hình khớp tốt nhất theo KL (chiếu KL: điều kiện mô hình =
  điều kiện biên thật cho trước `r` spin gần nhất); đo TV exact, KL,
  hệ số Walsh của `log P` mô hình (tương tác bù trừ/nhiều hạt), và tỉ số
  chéo cục bộ `OR = P(++)P(--)/(P(+-)P(-+))` cố định mọi spin còn lại
  (dạng exact của hiệu log-xác suất hỗn hợp: `log OR`).

## Phát hiện chính (số liệu lab, benchmark 10 bảng ~42 giây)

1. **Ngưỡng = R(π) exact trên mọi census**: reach tối thiểu bằng `R(π)` ở
   cả 720 thứ tự sinh của path6/cycle6/grid2x3/star6 và 120 thứ tự của
   complete5 (q=1/2), và vẫn đúng ở q=1/3, phản sắt từ q=2, có trường
   u=2 — ngưỡng không phụ thuộc nhiệt độ hữu hạn. Ngoại lệ duy nhất là
   nhiệt độ vô hạn q=1: reach tối thiểu 0 dù R tới 5.
2. **Tương tác ba hạt cũng theo span siêu cạnh**: với trọng số
   `v^(s_a s_b s_c = -1)`, reach tối thiểu bằng
   `max - min` vị trí trong siêu cạnh (kết hợp cạnh cặp) ở cả 720 thứ tự,
   v=1/2 lẫn v=2, kể cả khi không có cạnh cặp nào.
3. **Dưới ngưỡng, sai số có cao nguyên và TV không đơn điệu**: cycle8
   thứ tự chẵn-lẻ có span cạnh chỉ {3,4,7} nên TV đứng yên 0,1318 ở
   r=4,5,6 rồi rơi thẳng về 0 tại r=7=R; tăng r mà không "mở" thêm cạnh
   nào thì không cải thiện gì. TV còn có thể *tăng* khi r tăng (path8
   stride3: 0,3441 → 0,3480 → 0,3520 ở r=0,1,2; census grid3x3 30 thứ tự
   ngẫu nhiên: TV tăng ở 6/223 bước, tối đa +0,0208) trong khi KL giảm
   đơn điệu — chiếu KL không tối ưu TV.
4. **Test cục bộ nhận diện đúng cạnh bị bỏ sót**: trong mô hình chiếu KL,
   OR không phụ thuộc cấu hình các spin còn lại, và phân loại exact theo
   span: cạnh span > r có OR = 1 (mất coupling trực tiếp, so với OR thật
   q⁻² = 4), cạnh span ≤ r giữ OR = 4 trong ví dụ cycle8, cặp không cạnh
   span > r có OR = 1, còn cặp không cạnh span ≤ r nhận OR bù trừ
   0,862..1,562 (kể cả OR < 1, tức bù trừ phản sắt từ giả). Chỉ nhìn OR
   của mô hình đã biết cạnh nào bị bỏ sót, không cần mẫu tham chiếu.
5. **Bù trừ chủ yếu là cặp, nhiều hạt xuất hiện ở đồ thị tổng quát**:
   hệ số Walsh bậc ≥3 của log P mô hình bằng 0 exact trong các ví dụ có
   cấu trúc (cycle6 chẵn-lẻ, grid3x3 hàng) nhưng hệ số cặp không cạnh đạt
   0,1239–0,2336; đồ thị ngẫu nhiên 14 cạnh cho hệ số 4 hạt tới 0,01735
   từ r=3, và trường ngoài u=2 tạo hệ số 3 hạt 0,00669 ngay ở grid2x3.
6. **Quan sát chuẩn có thể đúng exact dù sai cấu trúc**: cycle8 chẵn-lẻ
   r=4 (R=7): corr(0,1) khớp exact giá trị thật 0,3337 và exp(-KL)=0,956
   trong khi TV còn 0,1318 và số cạnh bất đồng kỳ vọng lệch 2,7969 so
   2,6650. Ở r=1, corr cặp không cạnh (0,2) đã khớp exact 0,1125 trong
   khi corr cạnh thật gần như mất sạch (0,0001 so 0,3337) — tương quan
   được "chuyển" sang cặp bù trừ.
7. **Thứ tự sinh quyết định chi phí**: census bandwidth cho R tối thiểu
   path7=1, cycle7=2 (thứ tự tự nhiên R=6), grid2x4=2, star8=4,
   cube3=4, complete6=5; số trạng thái ngữ cảnh tăng ~2^r (n=12:
   r=3 → 79, r=7 → 767 tham số điều kiện).
8. **Nhiệt độ cao, bù trừ là bậc hai**: OR bù trừ của cặp không cạnh
   thoả (OR-1)/(1-q)² → 1 khi q→1 (1,0102 tại q=99/100; 1,1173 tại
   q=9/10; 2,5664 tại q=1/2) — tương tác bù trừ là hiệu ứng bậc hai theo
   độ mạnh coupling, đúng tinh thần dự đoán nhiệt độ cao trong abstract.

## Chạy

```bash
PYTHONPATH=. python3 -m unittest discover -s tests   # 24 test
PYTHONPATH=. python3 benchmarks/bench.py             # 10 bảng, ~42 giây
```

## English summary

Exact rational-arithmetic lab for geometric memory thresholds in
autoregressive equilibrium samplers (abstract of arXiv:2612.40083 only;
no reproduction of the proof, folded-shell/Karakhanyan-Riordan orders, or
12³ Ising ESS results). Census over all generation orders of small graphs
confirms the minimal exact reach equals the longest bond span R(π) at
every finite temperature tested (including antiferromagnetic q=2 and an
external field), with q=1 the sole exception; three-body interactions
follow hyperedge span. Below threshold, the KL-projected reach-r model
shows TV plateaus between bond spans, non-monotone TV in r, compensating
pair interactions (many-body Walsh terms on generic graphs or with a
field), and an exact local odds-ratio test: omitted bonds have OR = 1
versus q⁻² for kept bonds, identifying them without reference samples.
Standard observables can match exactly while TV stays at 0.13.
