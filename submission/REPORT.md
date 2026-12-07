# Báo cáo Lab 21: tra giao dịch tương tự trong luồng phê duyệt thẻ

Họ tên: Nguyễn Minh Phương · MSSV: 2A202603997 · Mã học viên (`--team`): `2A202603997`

Máy đo: Intel Core Ultra 5 125H, 18 CPU logic, tổng RAM hiển thị 15 GiB theo `free -h`, Ubuntu 24.04.4 LTS, dùng `compose.yaml` (container Postgres ghim 4 CPU/tập lõi theo cấu hình lab, không chạy container khác trong lúc đo).

> Lưu ý độ trung thực bộ sinh (`lab.py bank-prepare`): tỉ lệ gian lận PaySim `0.00296` vs bộ sinh `0.00297`; tỉ lệ `TRANSFER` `0.1924` vs `0.19`; thống kê KS `log1p(amount)` là `0.0053` (hợp lệ) và `0.0324` (gian lận); 70 021 khách hàng, trung bình 2,86 dòng/khách, tỉ lệ chi nhánh lớn nhất/nhỏ nhất `0.1906` / `0.00175`.

---

## Phần A: ngân sách SLO

**A1.** Bảng chia ngân sách 100 ms cho luồng phê duyệt thẻ đồng bộ:

| Bước trong luồng phê duyệt | Ước lượng (ms) | Lý do |
|---|---:|---|
| Mạng, TLS, API gateway (POS/switch → fraud service) | 12 | Truyền gói tin qua mạng nội bộ/liên kết thanh toán và xác thực đầu vào |
| Đọc & tổng hợp 10 feature tiền giao dịch (velocity 24h, số dư trước) | 15 | Truy vấn kho trạng thái/cache tài khoản để dựng vector đúng thời điểm trước giao dịch |
| Tra vector tương tự (`k=10`) | **≤ 25 (p99)** | Ràng buộc của technical lead; giới hạn chặt để không chiếm quá 1/4 ngân sách tổng |
| Chấm điểm ML, rule engine và quyết định chặn/duyệt | 25 | Tổng hợp điểm hàng xóm gần nhất, mô hình rủi ro và tập luật nghiệp vụ |
| Ghi log audit, trả phản hồi và biên dự phòng (jitter) | 23 | Ghi nhận sự kiện kiểm toán và hấp thụ dao động nhỏ của các khâu |

- **Vì sao đặt SLO trên p99 chứ không phải trung bình:** Ở mức 2 000 giao dịch/giây, 1% chậm đuôi tương đương 20 giao dịch mỗi giây vượt ngân sách 100 ms và bị đẩy sang giám sát bất đồng bộ (lọt gian lận trước khi phát hiện). Giá trị trung bình (hoặc p50) che lấp hiện tượng xếp hàng, tranh chấp khoá và bùng phát độ trễ đuôi khi có tải ghi/bảo trì nền.

**A2.** Exact kNN trên PaySim ([results/fraud.csv](results/fraud.csv), dòng `index=none, setting=exact`, 1 client, ~70 000 dòng × 10 chiều): **p50 = 9,07 ms**, **p99 = 10,22 ms** (`recall=1,0`, `catch_at_fpr=0,8915`, `roc_auc=0,9796`).
- Ở quy mô ~70 000 × 10 chiều với 1 client, p99 = 10,22 ms vẫn nằm dưới ngưỡng 25 ms nên **chưa bắt buộc** dùng ANN nếu chỉ chạy đơn luồng ở kích thước này.
- **Ngưỡng quy mô bắt buộc ANN:** Chi phí exact kNN tăng tuyến tính theo $N \times d$. Nếu giữ 10 chiều, mốc 25 ms chạm giới hạn vào khoảng **~170 000 dòng** (ước lượng tuyến tính $70\,000 \times 25 / 10{,}22$) ở 1 client và giảm mạnh hơn nữa khi đồng thời nhiều client ở giờ cao điểm. Nếu dùng vector nhúng chiều cao (như 768 chiều trên Cohere, gấp 76,8× phép nhân và băng thông), ngay ở vài chục nghìn đến **~100 000 dòng** exact đã vượt xa 25 ms. Thực tế từ **vài trăm nghìn dòng trở lên** (hoặc từ ~50 000–100 000 dòng với vector chiều lớn) bắt buộc dùng ANN.

**A3.** Đường cong tải `pg-hnsw` (`ef_search=40`) trên Cohere ([results/ramp.csv](results/ramp.csv) và [results/ramp.png](results/ramp.png)):
- `conc=1→4`: QPS tăng gần tuyến tính (`778,0 → 1565,8 → 2518,6`), `p99` thấp (`1,99 → 1,89 → 3,63 ms`).
- **Đầu gối tại `conc = 8`**: QPS đạt đỉnh **`2899,5`**, `p99 = 6,63 ms`, `server_cores = 3,81`. Từ `conc = 16` trở đi, QPS bão hoà và giảm nhẹ (`2530,8 → 2605,3 → 2544,0`), trong khi `p99` tăng vọt (`17,79 → 41,81 → 93,45 ms`, vượt trần 25 ms từ `conc = 32`).
- **Kiểm định luật Little (`L = X * R`):** Cột `littles_L` đo được là `1,0`, `2,0`, `4,0`, `8,0`, `16,02`, `32,02`, `64,16` — khớp sát với `conc` ở mọi mức, xác nhận hệ thống vận hành theo đúng mô hình hàng đợi closed-loop.
- **Số replica cho 2 000 TPS giờ cao điểm:** Một replica `pg-hnsw` (`ef_search=40`, 4 CPU container) đạt `2899,5 QPS` tại đầu gối `conc = 8` (`p99 = 6,63 ms ≤ 25 ms`). Về thuần thông lượng đọc Cohere, $2000 / 2899{,}5 \approx 0{,}69 \Rightarrow 1$ node đủ gánh, nhưng để chịu lưu lượng **open-loop** thực tế, tải ghi/xoá đồng thời và dự phòng mất 1 node (N+1, tránh vượt đầu gối đẩy p99 quá 25 ms), cần tối thiểu **2 replica**.

---

## Phần B: index và đánh đổi

**B1.** Bảng cấu hình trên Cohere 100K tại điểm `--set` rẻ nhất đạt `recall ≥ 0,90` ([results/sweep.csv](results/sweep.csv), `conc=8`, kèm [results/pareto.png](results/pareto.png)):

| engine | `--opt` | build (s) | dung lượng (MB) | RAM (MB) | `--set` rẻ nhất đạt recall ≥ 0,90 | recall | QPS |
|---|---|---:|---:|---:|---|---:|---:|
| `pg-hnsw` | _(mặc định)_ | 77,2 | 371,1 | 845,4 | `ef_search=20` | 0,9050 | 4012,1 |
| `pg-halfvec` | _(mặc định)_ | 51,1 | 185,6 | 976,3 | `ef_search=20` | 0,9021 | 4968,5 |
| `pg-vchordrq` | _(mặc định)_ | 17,6 | 394,4 | 847,8 | `probes=20` | 0,9519 | 1853,6 |
| `qd-int8` | _(mặc định)_ | 7,0 | 754,0 | 326,5 | `ef=32` | 0,9051 | 6545,2 |

*(Ghi chú: với `pg-vchordrq`, `probes=10` đạt `recall=0,8998`, sát dưới 0,90 nên điểm đạt chuẩn là `probes=20`; `size_mb` của Qdrant trong `sweep.csv` là dung lượng thư mục collection gồm cả vector gốc và bản lượng tử hoá).*

- **VectorChord so với HNSW (`pg-hnsw`):** `pg-vchordrq` build nhanh hơn **4,39×** (`17,6 s` so với `77,2 s`) nhờ phân cụm IVF + mã hoá RaBitQ chạy đa luồng (`build_threads=4`) thay vì dựng đồ thị nhiều tầng tuần tự. Cái giá phải trả là QPS thấp hơn tại cùng vùng recall (`1853,6 QPS` tại `recall=0,9519` so với `2591,6–2792,1 QPS` của `pg-hnsw` ở `recall=0,9554`) và độ trễ đuôi cao hơn (`p99=11,84 ms` vs `4,47 ms` tại điểm đạt 0,90) do phải quét mã RaBitQ trong `probes` cụm rồi chấm lại từ vector gốc trong bảng heap.
- **`halfvec` so với `pg-hnsw` float32:** Dung lượng index giảm đúng **50%** (từ `371,1 MB` xuống `185,6 MB`), thời gian build giảm từ `77,2 s` xuống `51,1 s`. QPS tăng khoảng **+23,8%** tại `ef_search=20` (`4968,5` vs `4012,1 QPS`, `p99` giảm từ `4,47 ms` xuống `3,38 ms`) vì vector 16-bit nhỏ hơn một nửa, giảm gấp đôi lượng đọc bộ nhớ/cache line và cho phép phần lớn đồ thị + vector nằm gọn hơn trong `shared_buffers`/L3 cache.

**B2.** Ba lần chạy lặp lại cùng một điểm (`pg-hnsw`, `ef_search=40`, `conc=8`, [results/sweep.csv](results/sweep.csv) dòng 8–10, so với lần chạy đầu ở dòng 4):
- Ba lần lặp (dòng 8–10): **QPS = `2792,1`, `2743,6`, `2790,8`** (biên độ `48,5 QPS` ≈ `1,7%`; nếu tính cả dòng 4 là `2591,6 QPS`, chênh lệch tối đa lên tới `200,5 QPS` ≈ `7,5%`), **`p99` = `6,74–6,91 ms`** (dòng 4 là `7,46 ms`), **recall cố định = `0,9554`** (tìm kiếm trên đồ thị cố định là tất định).
- **Khác biệt tối thiểu đáng tin giữa hai cấu hình:** Chênh lệch QPS/p99 chỉ đáng tin khi vượt xa nhiễu nền của máy, tối thiểu **> 10–15%** trên cùng điều kiện đo (chênh lệch dưới ~8–10% có thể chỉ do cache, tần số boost CPU hoặc lịch trình Docker).

**B3.** Bảng PaySim ([results/fraud.csv](results/fraud.csv), `k=10`):

| index | tham số | recall@k | fill | catch@1% | AUC | p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `none` | `exact` | 1,0000 | 1,0000 | 0,8915 | 0,9796 | 10,220 |
| `hnsw` (lần 1) | `m=16,efc=64`, `ef=5` | 0,4706 | 0,5006 | 0,8456 | 0,9588 | 0,234 |
| `hnsw` (lần 1) | `m=16,efc=64`, `ef=10` | 0,9348 | 1,0000 | 0,8599 | 0,9736 | 0,315 |
| `hnsw` (lần 1) | `m=16,efc=64`, `ef=40` | 0,9512 | 1,0000 | 0,8805 | 0,9772 | 0,376 |
| `hnsw` (lần 1) | `m=16,efc=64`, `ef=100` | 0,9602 | 1,0000 | 0,8897 | 0,9791 | 0,526 |
| `hnsw` (lần 2) | `m=16,efc=64`, `ef=5` | 0,4485 | 0,5006 | 0,8243 | 0,9467 | 0,266 |
| `hnsw` (lần 2) | `m=16,efc=64`, `ef=40` | 0,9009 | 1,0000 | 0,8639 | 0,9709 | 0,344 |
| `hnsw` (lần 1) | `m=4,efc=16`, `ef=5` | 0,3992 | 0,5004 | 0,8610 | 0,9477 | 0,219 |
| `hnsw` (lần 1) | `m=4,efc=16`, `ef=40` | 0,7758 | 1,0000 | 0,8721 | 0,9687 | 0,278 |
| `hnsw` (lần 2) | `m=4,efc=16`, `ef=40` | 0,8268 | 1,0000 | 0,8791 | 0,9761 | 0,228 |
| `ivfflat` | `lists=265`, `probes=1` | 0,8763 | 0,9993 | 0,8962 | 0,9767 | 0,342 |
| `ivfflat` | `lists=265`, `probes=2` | 0,9779 | 1,0000 | 0,8906 | 0,9790 | 0,564 |

- **B3a.** Cấu hình có `fill < 1` là `hnsw` tại `ef_search=5` (`fill = 0,5006` với `m=16`; `0,5003–0,5004` với `m=4`) và `ivfflat probes=1` (`0,9993`). Vì `ef_search = 5 < k = 10`, pgvector chỉ giữ tối đa 5 ứng viên trong hàng đợi kết quả (~50% của `k=10`); với `ivfflat probes=1`, một cụm có thể chứa ít hơn 10 điểm. Truy vấn **không phát sinh exception** mà trả thiếu dòng một cách im lặng. Trong production, phải theo dõi metric **`fill_rate = số_hàng_trả_về / k`** (và tỉ lệ truy vấn trả `< k` hàng).
- **B3b.** Ở (i) `hnsw m=16` khi hạ `ef_search` từ `100` xuống `5`: `recall` sụt mạnh (`0,9602 → 0,4706` ở lần 1; `0,9086 → 0,4485` ở lần 2), nhưng `catch@1%` chỉ giảm nhẹ (`0,8897 → 0,8456` và `0,8690 → 0,8243`, tức ~4,4 điểm %). Ở (ii) `hnsw m=4` (`ef_search=10..40`): `recall` tụt xuống `0,7466–0,8268`, song `catch@1%` đạt `0,8575–0,8791` — cao ngang hoặc nhỉnh hơn lần build 2 của `m=16` (`0,8279–0,8639`). Dao động giữa 2 lần build ngẫu nhiên của cùng `m=16` (`0,8805` vs `0,8639` ở `ef=40`) gần tương đương chênh lệch giữa `m=16` và `m=4`. **Cơ chế:** Điểm gian lận dùng trọng số `1 / (d + 0,001)`, nên chỉ 1–3 hàng xóm cực gần (trùng đặc trưng rút cạn tài khoản, loại giao dịch) đã chi phối điểm số, còn các hàng xóm thứ 5–10 (quyết định `recall@10`) ít làm thay đổi thứ tự vượt ngưỡng FPR 1%. **Kết luận cho hội đồng:** Đặt SLO trên **cả hai** — `catch@FPR` đo trực tiếp hiệu quả chống gian lận, còn `recall@k` và `fill` làm chỉ báo sớm bảo vệ chất lượng truy xuất trước khi phân bố lệch làm tụt `catch`.
- **B3c.** Exact trên PaySim (~70K × 10D) có `p99 = 10,22 ms` (nằm trong ngân sách 25 ms), còn HNSW (`m=16, ef_search=40`) giảm `p99` còn `0,344–0,376 ms` (nhanh hơn ~27–30×) với đánh đổi ~0,011 `catch@1%`. Ở quy mô **100 triệu giao dịch** (gấp ~1 430×), exact kNN đòi hỏi quét tuần tự ~14 s/truy vấn (~4 GB cho 10D hoặc ~307 GB nếu vector 768D), chắc chắn vỡ ngân sách 25 ms; lúc đó ANN là bắt buộc để giữ chi phí truy vấn tăng gần logarit thay vì tuyến tính.
- **B3d.** Trong PaySim (`data/paysim/paysim-stats.json`), tỉ lệ gian lận tăng >12× từ tuần 0–1 (`0,00225`, `0,00149`) lên tuần 3–4 (`0,01881`, `0,02815`). Nếu hồ sơ gian lận trong bộ nhớ "già" đi (không nạp các mẫu thủ đoạn mới), hàng xóm gần nhất của giao dịch gian lận mới sẽ là giao dịch hợp lệ cũ → `catch@1%` giảm mạnh dù `recall@k` trên chỉ mục vẫn cao. Đây là lý do Phần D bắt buộc `insert_lag_p99_s ≤ 2 s`.

---

## Phần C: lọc theo chi nhánh và RLS

Bảng Phần C ([results/branch.csv](results/branch.csv), 180K giao dịch, 300 truy vấn, `k=10`, `ef=40`):

| chi nhánh (tỉ lệ) | chế độ | fill | recall | p99 (ms) | `foreign_rows` | `plan` |
|---|---|---:|---:|---:|---:|---|
| 1 (0,0978) | `post-filter` | 0,398 | 0,3760 | 0,461 | 0 | `HNSW index scan` |
| 1 (0,0978) | `iterative-strict` | 1,000 | 0,9093 | 1,533 | 0 | `HNSW index scan` |
| 1 (0,0978) | `iterative-relaxed` | 1,000 | 0,9180 | 0,934 | 0 | `HNSW index scan` |
| 1 (0,0978) | `exact-btree` | 1,000 | 1,0000 | 9,399 | 0 | `btree bitmap + sort` |
| 1 (0,0978) | `rls` | 0,398 | 0,3760 | 0,753 | 0 | `HNSW index scan` |
| 1 (0,0978) | `rls-iterative` | 1,000 | 0,9093 | 1,764 | 0 | `HNSW index scan` |
| 1 (0,0978) | `qdrant` | 1,000 | 1,0000 | 2,134 | 0 | `qdrant filtered HNSW: 17605 points match` |
| 18 (0,0104) | `post-filter` | 0,046 | 0,0457 | 2,421 | 0 | `HNSW index scan` |
| 18 (0,0104) | `iterative-strict` | 1,000 | 0,8880 | 22,234 | 0 | `HNSW index scan` |
| 18 (0,0104) | `iterative-relaxed` | 1,000 | 0,9240 | 5,513 | 0 | `HNSW index scan` |
| 18 (0,0104) | `exact-btree` | 1,000 | 1,0000 | 1,526 | 0 | `btree bitmap + sort` |
| 18 (0,0104) | `rls` | 0,046 | 0,0457 | 1,223 | 0 | `HNSW index scan` |
| 18 (0,0104) | `rls-iterative` | 1,000 | 0,8880 | 21,795 | 0 | `HNSW index scan` |
| 18 (0,0104) | `qdrant` | 1,000 | 1,0000 | 1,064 | 0 | `qdrant payload-index scan (exact): 1864 points match` |
| 95 (0,0020) | `post-filter` / `rls` | 1,000 | 1,0000 | 0,338 / 0,560 | 0 | `btree bitmap + sort` |
| 95 (0,0020) | `iterative-strict` / `rls-iterative` | 1,000 | 1,0000 | 0,346 / 0,536 | 0 | `btree bitmap + sort` |
| 95 (0,0020) | `iterative-relaxed` / `exact-btree` | 1,000 | 1,0000 | 0,397 / 0,403 | 0 | `btree bitmap + sort` |
| 95 (0,0020) | `qdrant` | 1,000 | 1,0000 | 0,920 | 0 | `qdrant payload-index scan (exact): 358 points match` |

- **C1.** Kỳ vọng với `ef_search=40, k=10`:
  - Chi nhánh 1 (`share=0,0978`): $40 \times 0{,}0978 = 3{,}912$ dòng → `fill` kỳ vọng `0,391`; số đo `post-filter` và `rls` đều là **`0,398`**.
  - Chi nhánh 18 (`share=0,0104`): $40 \times 0{,}0104 = 0{,}416$ dòng → `fill` kỳ vọng `0,042`; số đo `post-filter` và `rls` đều là **`0,046`**.
  - Giao dịch viên chi nhánh 1% hầu như chỉ thấy **màn hình trống (0 dòng) hoặc 1 dòng kết quả** thay vì top 10, làm hỏng hoàn toàn khả năng đối chiếu và tính điểm gian lận.
  - Kiểm thử chỉ kiểm `foreign_rows == 0` sẽ báo đạt trên toàn bộ 21 dòng của `branch.csv` dù `post-filter` và `rls` ở chi nhánh 1% đang hỏng nặng (`fill = 0,046`, `recall = 0,0457`).
- **C2.** Ở chi nhánh nhỏ nhất (95, `share=0,002`, 358 điểm), planner Postgres ước lượng chi phí quét B-tree rẻ hơn duyệt đồ thị nên chọn **`btree bitmap + sort`** cho mọi chế độ, tính khoảng cách chính xác trên 358 điểm → `recall = 1,0`, `p99 = 0,338–0,560 ms`. Ngược lại ở chi nhánh 10% (1, 17 605 điểm), `exact-btree` tốn **`p99 = 9,399 ms`** (đắt gấp ~6–10× so với `iterative-strict` `1,533 ms` và `iterative-relaxed` `0,934 ms`). **Luật chọn đường:** Nếu số điểm khớp chi nhánh nhỏ (< ~2 500–3 000 dòng, tương ứng ~1–1,5% tập 180K), dùng **B-tree + exact sort**; nếu lớn hơn, dùng **HNSW + iterative scan** (hoặc filter-aware HNSW).
- **C3.** Tại chi nhánh 1% (18), `iterative-strict` tốn `p99 = 22,234 ms` (`recall=0,8880`), còn `iterative-relaxed` giảm xuống **`5,513 ms`** (nhanh hơn ~4×) và đạt `recall = 0,9240`. `relaxed_order` nới lỏng thứ tự duyệt đồ thị để không kẹt lâu ở danh sách ứng viên chặt, đổi lại kết quả bước trong có thể hơi lệch thứ tự khoảng cách → bắt buộc phải bọc `WITH c AS MATERIALIZED (...) SELECT ... ORDER BY d + 0` (`vlab/txstore.py`). Nếu quên bước sort ngoài này, top-k bị đảo thứ tự khoảng cách gần nhất, làm sai trọng số `1/(d + 0,001)`.
- **C4.** Kết quả 8 phép thử rò rỉ ([results/leak-20261207-171641.json](results/leak-20261207-171641.json)):

| phép thử | số dòng thấy | dòng chi nhánh khác | ý nghĩa |
|---|---:|---:|---|
| `analyst + SET LOCAL branch` | 1 864 | 0 | Đường chuẩn an toàn: RLS lọc đúng chi nhánh 18 |
| `analyst, quên đặt branch` | 0 | 0 | Fail-closed: thiếu `app.branch_id` trả về 0 dòng |
| `pool: request trước SET (session), request sau quên` | 17 605 | 17 605 | **Rò chéo chi nhánh**: context session của request trước còn bám trên connection |
| `view của superuser (security_invoker=false)` | 180 000 | 178 136 | **Rò toàn ngân hàng**: view chạy bằng quyền owner (superuser) bỏ qua RLS |
| `view security_invoker=true` | 1 864 | 0 | Đã sửa: view chạy bằng quyền người gọi (`analyst`) |
| `hàm SECURITY DEFINER (top-k)` | 10 | 8 | **Rò top-k**: hàm chạy bằng quyền owner lấy 8/10 hàng từ chi nhánh khác |
| `hàm SECURITY INVOKER (top-k)` | 2 | 0 | Đã sửa: hàm chạy bằng quyền `analyst` (trả ít hơn 10 vì lọc sau HNSW) |
| `role BYPASSRLS (etl_job)` | 180 000 | 178 136 | Đúng thiết kế cho ETL nhưng phải nằm trong danh sách audit nghiêm ngặt |

  Cách sửa và kiểm thử CI cho **4 đường lách** (`docs/GUIDE.md` mục 2.4):
  1. **Connection pool:** Chỉ dùng `SET LOCAL` / `set_config(..., true)` trong transaction và bật `DISCARD ALL`/transaction pooling ở pooler. *Test CI:* Mở 1 connection, request 1 chạy `SET` ở mức session cho chi nhánh 1 rồi `RESET ROLE`; request 2 giả lập quên set branch dưới role `analyst`, assert `COUNT(*) == 0`.
  2. **View thường:** Mọi view trên bảng nhạy cảm bắt buộc tạo với `WITH (security_invoker = true)`. *Test CI:* Truy vấn `pg_class.reloptions` kiểm không có view nào trên `tx_*` thiếu `security_invoker=true`, kèm SELECT bằng `analyst` assert `foreign_rows = 0`.
  3. **Hàm `SECURITY DEFINER`:** Dùng mặc định `SECURITY INVOKER`, hoặc kiểm soát `SET search_path` và lọc quyền tường minh nếu bắt buộc `DEFINER`. *Test CI:* Kiểm tra `pg_proc WHERE prosecdef = true` phải rỗng (hoặc nằm trong allowlist) và gọi hàm dưới `analyst` assert `foreign_rows = 0`.
  4. **Role `BYPASSRLS`:** Tách tài khoản ứng dụng (`NOBYPASSRLS`) khỏi role ETL; gắn audit chặt cho role có `BYPASSRLS`. *Test CI:* Truy vấn `pg_roles WHERE rolbypassrls = true`, fail pipeline nếu xuất hiện role ngoài danh sách `etl_job`/admin được phê duyệt.
- **C5.** Trên `qdrant` (`branch.csv`), `full_scan_threshold ~2560 vectors` (`QD_FULL_SCAN_KB = 100`): chi nhánh 1 (17 605 điểm ≥ 2560) dùng **filtered HNSW** (`p99 = 2,134 ms`); chi nhánh 18 (1 864 điểm) và 95 (358 điểm < 2560) tự động dùng **payload-index scan (exact)** (`p99 = 1,064 ms`, `0,920 ms`), đều đạt `recall = 1,0`. Ngưỡng này tương đồng trực tiếp với luật chuyển giữa exact B-tree và HNSW ở câu C2. Vì Qdrant không có RLS ở tầng DB, cần **API gateway / backend proxy bắt buộc** đứng trước Qdrant (tắt truy cập mạng trực tiếp vào Qdrant, xác thực JWT/mTLS, trích `branch_id` từ claim phía server và tự động chèn filter `branch_id` vào mọi truy vấn). Cái giá là phát sinh thêm một lớp gateway phải bảo mật, audit và phụ thuộc hoàn toàn vào tính đúng đắn của code ở lớp ứng dụng (thiếu phòng vệ chiều sâu ở DB).

---

## Phần D: cuộc đua giờ cao điểm

Dòng leaderboard tốt nhất ([results/leaderboard.csv](results/leaderboard.csv)) và tệp [results/race-2A202603997-qd-int8-20261207-235939.json](results/race-2A202603997-qd-int8-20261207-235939.json):
`team=2A202603997 · engine=qd-int8 · build="" · params=ef=64 · qps=5352,6 · p99_ms=8,64 · recall=0,954 · ghosts=0 · write_ratio=0,996 · slo_met=True · score=5352,6` (1/3 lượt trong `results/race-attempts.csv`, khớp `submission/race-config.json`).

`insert_lag_p99_s`: **0,094 s** · `erasure_lag_p99_s`: **0,074 s** · `write_ratio`: **0,996** (`2995/3000` inserts, `239/240` khách hàng bị xoá / `656` dòng).

Năm câu giải thích dẫn số đo Phần A–C:
1. Từ Phần A1 (`p99 ≤ 25 ms`) và Phần A3 (`ramp.csv`), `pg-hnsw` đạt đỉnh ở `conc=8` (`2899,5 QPS`) rồi qua đầu gối ở `conc=16` (`p99=17,79 ms`, `2530,8 QPS` chỉ với tải đọc), nên khi thêm ghi/xoá đồng thời ở `conc=16` biên độ trễ của `pg-hnsw` bị thu hẹp (`churn` cho `p99=16,78 ms`), thúc đẩy chọn engine có thông lượng cao hơn.
2. Trên đường cong Pareto Phần B1 (`sweep.csv`), `qd-int8` (`ef=64`) đạt `5739,6 QPS` (`p99=2,60 ms`, `recall=0,9516`) — cao hơn ~2,1× so với `pg-hnsw ef_search=40` (`2591,6–2792,1 QPS`) và ~3,1× so với `pg-vchordrq probes=20` (`1853,6 QPS`, vốn đã trượt SLO `p99=26,54 ms` ở lượt tập `churn`).
3. Rút kinh nghiệm dao động QPS/p99 từ Phần B2 (`sweep.csv`) và yêu cầu tránh sát ngưỡng `recall=0,90` khi giảng viên chạy lại, không chọn `ef=32` (`recall=0,9051` quá sát) mà chọn `ef=64` để giữ `recall=0,954` (+0,054 trên ngưỡng) và `p99=8,64 ms` (còn gần 3× dưới trần 25 ms).
4. Phần B3d (`paysim-stats.json`) chỉ ra tỉ lệ gian lận tăng >12× theo tuần nên đòi hỏi cập nhật tức thì; khi `pg-hnsw` ở lượt `churn` chịu `insert_lag_p99_s=1,056 s` và cần `VACUUM` mất `22,95 s`, `qd-int8` đạt `insert_lag_p99_s=0,094 s`, `erasure_lag_p99_s=0,074 s` và `0 ghost` với `write_ratio=0,996`.
5. Dù Phần C nhắc nhở Qdrant không có RLS nội tại và cần API gateway ép filter `branch_id`, về hiệu năng lọc chi nhánh `qd-int8`/Qdrant ở `branch.csv` vẫn giữ `fill=1,0`, `recall=1,0`, `p99=0,920–2,134 ms` trên cả 3 chi nhánh mà không bị rớt kết quả như `post-filter` (`fill=0,046`).

---

## Phần E: memo kiến trúc cho hội đồng rủi ro

**Đề xuất:** **pgvector trong PostgreSQL sẵn có** (dùng `pg-halfvec` + `iterative_scan` cho chi nhánh vừa/lớn và B-tree cho chi nhánh nhỏ; chỉ tách Qdrant khi thông lượng vượt khả năng mở rộng dọc/read-replica của Postgres).

1. **Số đo vận hành:** Trên cấu hình Postgres tối ưu (`pg-halfvec`, `sweep.csv`), điểm `ef_search=20` đạt `4968,5 QPS` (`recall=0,9021`, `p99=3,38 ms`, `index_mb=185,6 MB`, giảm 50% so với `pg-hnsw`); ở `ef_search=40` đạt `3300,5 QPS` (`recall=0,9525`, `p99=5,48 ms`). Dưới tải hỗn hợp `conc=16` + ghi/xoá (`churn-pg-hnsw`), Postgres giữ `p99 = 16,78 ms ≤ 25 ms`, `QPS = 2891,8`, `recall = 0,9513`, `0 ghost`. Trên PaySim (`fraud.csv`, `hnsw m=16, ef_search=40`), `catch@1% = 0,8805` (so với `0,8915` exact). Trên lọc chi nhánh 1% (`branch.csv`), `post-filter`/`rls` bị tụt `fill = 0,046` nhưng `iterative-relaxed` (`p99 = 5,513 ms`, `recall = 0,9240`) và `exact-btree` (`p99 = 1,526 ms`, `recall = 1,0`) đều khôi phục `fill = 1,0`.
2. **Cô lập chi nhánh:** Thực thi **RLS (`FORCE ROW LEVEL SECURITY`)** dưới role thường `analyst` (`NOBYPASSRLS`) kết hợp `SET LOCAL ROLE` và `set_config('app.branch_id', ..., true)` để fail-closed (`0` dòng nếu thiếu ngữ cảnh). Đã kiểm thử 8 phép thử rò rỉ (`leak-*.json`): chặn được lỗi quên ngữ cảnh (`0` dòng), view `security_invoker=true` (`0` dòng lạ) và hàm `SECURITY INVOKER` (`0` dòng lạ). **Rủi ro còn lại:** rò ngữ cảnh session qua connection pool nếu dev quên `SET LOCAL`, view mặc định của owner, hàm `SECURITY DEFINER` và tài khoản ETL `BYPASSRLS` — cần kiểm soát bằng rule CI tự động và audit role.
3. **Dữ liệu nhạy cảm và quyền xoá:** Theo **Luật BVDLCN 91/2025/QH15** và **NĐ 356/2025/NĐ-CP** (thay thế NĐ 13/2023 đã hết hiệu lực từ 01/01/2026), lịch sử giao dịch và thông tin thẻ là **dữ liệu cá nhân nhạy cảm** (NĐ 356, Điều 4 khoản 1 điểm k), đòi hỏi phân quyền hạn chế và bảo mật (Điều 4 khoản 2). Embedding dựng từ giao dịch gắn `customer_id` vẫn giúp suy đoán hành vi tài chính nên **không mặc nhiên coi là đã khử nhận dạng** theo Luật 91, Điều 2 khoản 1. Khi khách yêu cầu xoá (Luật 91, Điều 4 khoản 1 điểm d & Điều 14 khoản 1), hệ thống xoá theo `customer_id` qua bảng lineage (`DELETE WHERE customer_id = ...`), đạt `erasure_lag_p99_s = 1,044 s` trên `pg-hnsw` (`0,074 s` trên Qdrant) — rất nhanh so với hạn xử lý **20 ngày** (phản hồi trong 2 ngày làm việc, NĐ 356, Điều 5 khoản 4), nên nút thắt nằm ở **quy trình xác minh & phê duyệt**, không ở kỹ thuật. Tuy nhiên, `DELETE` chỉ đánh dấu dead tuple (`3651` dead rows sau `churn`), cần `autovacuum` / `VACUUM` (`22,95 s`) kết hợp mã hoá đĩa/backup để chặn khôi phục trái phép theo yêu cầu "biện pháp an toàn" (Luật 91, Điều 14 khoản 3). Khi thuộc trường hợp miễn trừ không cần đồng ý như phòng chống tội phạm/quy định luật chuyên ngành (Luật 91, Điều 14 khoản 2 & Điều 19 khoản 1 điểm b), ngân hàng thông báo cho chủ thể (Điều 14 khoản 5) và cô lập vector đó sang kho lưu giữ tuân thủ tách khỏi bộ nhớ tra cứu thương mại.
4. **Vận hành theo Thông tư 09/2020/TT-NHNN** *(cần xác minh thêm các văn bản sửa đổi sau năm 2020 trước khi trình ký chính thức)*: Hệ thống tra cứu nằm trong luồng phê duyệt thẻ 24/7 (không chấp nhận ngừng ngoài kế hoạch, và nếu phục vụ ≥ 10 triệu khách) thuộc **Cấp độ 3 hoặc Cấp độ 4** (Điều 5 khoản 4–5, 7). Vector thuộc nhóm thông tin cá nhân/giao dịch và cần xếp vào **thông tin bí mật** để bắt buộc mã hoá khi lưu trữ, truyền dẫn và có giải pháp chống thất thoát (Điều 4 khoản 3–4, Điều 8 khoản 3–4). Chọn **pgvector trong Postgres sẵn có** giúp kế thừa trực tiếp hạ tầng đã đạt chuẩn: sao lưu tự động trong 24 giờ, đưa ra nơi khác ngày làm việc kế tiếp và diễn tập khôi phục hằng năm (Điều 22); ghi log tập trung, đồng bộ thời gian, không cho admin tự sửa/xoá log, lưu 3 tháng online + 1 năm backup (Điều 26); mỗi người một tài khoản, gắn trách nhiệm tài khoản dịch vụ/ETL `BYPASSRLS`, kiểm soát tài khoản quản trị qua máy trung gian (Điều 28, 30); dự phòng thảm hoạ RPO/RTO thay thế trong 4 giờ (Điều 49–52). Nếu thêm Qdrant làm hệ thống thứ hai, ngân hàng phải thẩm định lại toàn bộ các điều khoản an toàn, mã hoá, backup, log tập trung, IAM và gateway ép filter riêng cho Qdrant (Điều 37, 42).
5. **Rollback:** Nếu index mới làm giảm `catch@1%` sau triển khai, chuyển đổi bằng giữ song song index/bảng cũ (hoặc blue-green schema/view định tuyến qua feature flag ở dịch vụ tra cứu), mất **vài giây đến dưới 1 phút** để trỏ lại bản cũ (không cần chờ rebuild ~51–77 s), đáp ứng yêu cầu phương án khôi phục thay đổi thất bại (TT 09/2020, Điều 41).
6. **Giới hạn của bằng chứng:** (i) PaySim là dữ liệu mô phỏng mobile money, không phải log thẻ thật của ngân hàng; (ii) Cohere 100K là vector văn bản Wikipedia, chỉ làm proxy độ khó tính khoảng cách; (iii) phép đo tải sử dụng mô hình **closed-loop** nên đánh giá thấp độ trễ đuôi so với lưu lượng **open-loop** thực tế (coordinated omission); (iv) tập 100K vector nằm gọn trong RAM container, khác xa quy mô hàng chục–trăm triệu giao dịch cần đọc đĩa/DiskANN ở production.

---

## Ghi chú dùng AI

- **Công cụ sử dụng:** Codex (chạy các phép đo ban đầu A–C và tập `churn`) và Antigravity / Gemini 4 Hydrogen (chạy bổ sung `pg-halfvec`, dượt thêm `churn`, chạy 1 lượt `race` chính thức cho mã `2A202603997`, cập nhật biểu đồ `pareto.png`/`ramp.png`, hoàn thiện `submission/race-config.json`, tổng hợp báo cáo `submission/REPORT.md` và đối chiếu kiểm tra bằng `python3 -m labkit`).
- **Kiểm chứng:** Mọi số liệu trong báo cáo được đối chiếu trực tiếp với các tệp gốc do `lab.py` sinh trong `results/` (`fraud.csv`, `ramp.csv`, `sweep.csv`, `branch.csv`, `leak-20261207-171641.json`, `churn-*.json`, `leaderboard.csv`, `race-2A202603997-qd-int8-20261207-235939.json`), đồng thời kiểm tra toàn vẹn các tệp frozen (`FROZEN.sha256`) và định dạng nộp bài qua `python3 -m labkit`. Các trích dẫn pháp lý được đối chiếu theo `docs/LEGAL_NOTES.md`.
