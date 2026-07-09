# Breakout pipeline để đẩy MultimodalText từ 55 lên 80+

## Nhận định cốt lõi

Từ mô tả của bạn và các ảnh bạn gửi, vấn đề hiện tại **không còn là thiếu compute** mà là **pipeline đang tối ưu sai mục tiêu**: nền đã tương đối ổn, nhưng vùng chủ thể mà bạn gọi là **BTS** lại bị mờ. Với 3D Gaussian Splatting nói chung và Splatfacto nói riêng, failure mode kiểu này thường xuất hiện khi các chi tiết tần số cao bị một số Gaussian lớn “nuốt mất”, khâu densification không tách đủ primitive ở vùng khó, hoặc pose/geometry ban đầu chưa đủ sạch; đó là đúng loại lỗi mà AbsGS và TrimGS mô tả là gây ra ảnh mờ ở vùng chi tiết mảnh. Trong khi đó, antialiasing kiểu Mip-Splatting/gsplat chủ yếu xử lý mismatch về sampling rate và zoom-scale, chứ không phải đòn đánh chính cho blur do over-reconstruction ở foreground. citeturn24view0turn21view0turn16view0turn15view0

Điều quan trọng hơn là **default Splatfacto được thiết kế để cân bằng tốc độ, chất lượng và kích thước file**, chứ không phải để bóc tối đa chi tiết ở một ROI nhỏ. Nerfstudio còn ghi rõ biến thể mặc định dùng khoảng **~6 GB**, còn `splatfacto-big` khoảng **~12 GB**; với máy 5090 32 GB của bạn, rõ ràng bạn đang có dư địa VRAM để đi theo một nhánh chất lượng cao hơn và subject-centric hơn thay vì cứ ở gần quanh cấu hình cân bằng mặc định. Nerfstudio cũng khuyến nghị nếu ưu tiên chất lượng hơn tốc độ/kích thước thì nên **giảm `cull_alpha_thresh`** và **không tiếp tục culling sau giai đoạn densification**. citeturn7view0

Tôi cũng cần nói thẳng một hạn chế: trong phiên này tôi **không truy xuất được toàn văn hai file Markdown bạn đã upload** bằng công cụ search file, nên phần dưới đây được xây trên mô tả của bạn, các ảnh đã gửi, và tài liệu kỹ thuật gốc/public về Splatfacto–gsplat–3DGS. Dù vậy, hướng tôi chốt dưới đây là hướng có **expected value cao nhất** nếu mục tiêu là thoát vòng lặp “refactor nhỏ + rerun lâu + không tăng điểm”.

## Vì sao pipeline hiện tại bị loop mà không tăng điểm

Lý do đầu tiên là **objective thực tế của pipeline và objective của cuộc thi đang lệch nhau**. Nếu metric hoặc đánh giá của bài toán đang nhạy với chủ thể “BTS”, thì việc tối ưu global reconstruction sẽ rất dễ cho ra ảnh kiểu “background đẹp, subject mờ”. Điều này phù hợp với nhận xét từ TrimGS rằng Gaussian lớn tuy có contribution cao trong render nhưng lại **giới hạn khả năng biểu diễn hình học tinh vi**, dẫn tới **blur ở vùng high-frequency**; AbsGS cũng chỉ ra chính over-reconstruction ở các vùng chi tiết cao khiến ảnh bị mờ. citeturn21view0turn24view0

Lý do thứ hai là **densification mặc định của 3DGS/Splatfacto không phải lúc nào cũng đủ tốt cho foreground khó**. AbsGS cho thấy chiến lược Adaptive Density Control gốc có thể bị **gradient collision**: các sub-gradient trái dấu triệt tiêu nhau, làm các Gaussian lớn ở vùng over-reconstructed **không bị split**, nên chi tiết mảnh không bao giờ được cấp đủ primitive để sắc lên. gsplat sau đó cũng đưa `absgrad` vào feature set và báo cáo trên Mip-NeRF360 rằng biến thể này cải thiện trung bình so với baseline gốc, đặc biệt ở LPIPS và PSNR, còn antialiased chỉ mang lại thay đổi định lượng nhỏ hơn. citeturn24view0turn15view0

Lý do thứ ba là **nhiều agent code rơi vào loop vì thiếu cơ chế audit–coverage–termination**. NERFIFY chỉ ra rằng với các hệ Nerfstudio/NeRF, generic agents thường fail vì không khóa được architectural invariants, không đi theo DAG dependency hợp lệ, và không có visual feedback đủ cụ thể để sửa đúng lỗi; họ phải dùng CFG ràng buộc, GoT theo thứ tự phụ thuộc, contract validation, và phân tích **PSNR-minima ROI** cùng **cross-view artifact validation** mới tránh được việc vá lan man. Nói ngắn gọn: nếu agent của bạn chưa bắt buộc phải chứng minh “đã đọc file gì, đã loại trừ giả thuyết nào, thí nghiệm này khác thí nghiệm cũ ở đâu, điều kiện kill là gì”, thì nó sẽ tiếp tục lặp. citeturn19view0

Lý do thứ tư là **geometry/pose hygiene có thể đang bị xem nhẹ**. Nerfstudio viết rất rõ rằng Gaussian splatting **hoạt động tốt hơn nhiều khi được khởi tạo từ geometry có sẵn như các điểm SfM/COLMAP**, và gsplat cũng hỗ trợ gradient đi ngược vào camera view matrices để **pose optimization** khi dữ liệu có uncertainty. Nếu BTS là vùng ít texture, mỏng, hoặc coverage xấu hơn background, thì chỉ cần SfM/pose lệch nhẹ là foreground sẽ xuống trước background. citeturn7view0turn15view0

## Hướng chốt cứng nên đi

Tôi không đề xuất bạn nhảy ngay sang một rewrite toàn bộ stack. Hướng tôi chốt cứng là:

**Giữ Splatfacto/gsplat làm backbone, nhưng biến nó thành một pipeline subject-centric gồm**  
**audit pose + fine-detail densification + ROI-weighted refinement + geometry regularization + anti-loop evaluation.**

Lý do của quyết định này là nó tận dụng thẳng hệ sinh thái bạn đang dùng, bám vào các knob đã có trong Nerfstudio/gsplat, và dùng đúng các thay đổi mà literature chỉ ra là hiệu quả cho failure mode “foreground chi tiết bị mờ”: khởi tạo tốt từ SfM, mức culling thiên về quality, `absgrad` để phá gradient collision, scale control/trimming để ngăn Gaussian lớn làm nhoè chi tiết, và depth/semantic guidance quanh ROI chủ thể. citeturn7view0turn15view0turn24view0turn21view0turn16view3turn23view0turn16view1turn16view2

Bảng dưới đây là cách tôi xếp hạng các nhánh theo expected value cho bài của bạn:

| Nhánh | Kỳ vọng tăng điểm | Rủi ro tích hợp | Kết luận |
|---|---:|---:|---|
| **Splatfacto-big + absgrad + ROI refinement + depth regularization** | **Rất cao** | Vừa | **Chốt cứng** |
| Antialiased / Mip-style render tuning đơn lẻ | Thấp–vừa | Thấp | Chỉ làm pha cuối |
| Full 2DGS migration | Vừa–cao | **Cao** | Giữ làm fallback |
| Refactor nhỏ / chạy lại baseline / thay vài hyperparameter rời rạc | Gần như bằng 0 | Thấp nhưng tốn thời gian | **Loại** |

Tôi xếp **2DGS** là fallback chứ không phải mainline dù paper của nó rất mạnh về geometry, vì 2DGS thay primitive sang planar Gaussian disks, thêm depth distortion và normal consistency, nên upside đúng là có cho bề mặt và thin structures; nhưng các thay đổi này đụng sâu vào renderer và quá trình train hơn, tức **chi phí tích hợp cao hơn rõ rệt** so với việc nâng Splatfacto/gsplat trong stack hiện tại. Nếu mục tiêu là “bứt phá nhanh, có quy tắc cứng, không loop”, nhánh subject-centric Splatfacto có EV cao hơn ở vòng đầu tiên. citeturn22academia0turn7view0turn15view0

## Pipeline breakout nên triển khai

### Lõi chiến lược

Pipeline nên được chia thành **một pha dựng nền đúng** và **một pha ép nét chủ thể**. 3DGS gốc vốn đã dựa trên interleaved optimization + density control + visibility-aware rendering; nhưng trong bài của bạn, ta phải biến giai đoạn density control đó thành **BTS-aware** chứ không để nó bị background lấn át. citeturn17academia0turn24view0turn21view0

Về thực thi, tôi đề xuất backbone xuất phát là `splatfacto-big` thay vì default, kèm ba thay đổi “không được thiếu”:  
`absgrad`/AbsGS-style densification, quality-biased culling (`cull_alpha_thresh` thấp hơn + không cull tiếp sau densification), và scale regularization/small-scale bias để giảm các Gaussian lớn ở vùng chi tiết. Nerfstudio đã khuyến nghị giảm `cull_alpha_thresh` và tắt cull tiếp sau densification nếu mục tiêu là quality; gsplat hỗ trợ `absgrad`; còn TrimGS/AbsGS đều chỉ ra Gaussian lớn ở vùng high-frequency là nguồn blur chính. citeturn7view0turn15view0turn24view0turn21view0

### Pha audit trước khi train lại

Trước mỗi dòng code mới, pipeline phải buộc agent làm một **audit phase** ngắn nhưng cứng:

| Hạng mục audit | Điều phải trả lời | Nếu fail thì làm gì |
|---|---|---|
| Coverage của BTS | BTS xuất hiện trong bao nhiêu frame, kích thước median ROI bao nhiêu, góc nhìn có đủ đa dạng không | Nếu coverage kém, ưu tiên lọc/lấy lại frame hoặc tăng crop sampling |
| SfM/COLMAP | ROI BTS có point density thấp hơn background không, có outlier pose không | Nếu có, làm sạch/rebuild COLMAP trước |
| Motion / blur | Có frame motion blur hoặc exposure cực đoan tập trung ở BTS không | Loại frame lỗi hoặc giảm trọng số |
| Prior experiments | Ý tưởng này đã chạy chưa, commit nào, config nào, delta metric bao nhiêu | Nếu đã chạy và không có thay đổi bản chất, cấm rerun |

Đây không phải “quy trình cho đẹp”. Nó bám vào thực tế là Splatfacto dựa mạnh vào geometry khởi tạo từ SfM points, còn gsplat hỗ trợ pose optimization chính vì pose uncertainty là load-bearing issue. Nếu audit chưa xong mà đã sửa code, agent gần như chắc chắn sẽ lặp. citeturn7view0turn15view0turn19view0

### Pha dựng nền đúng

Pha này chỉ nhằm tạo một scene global sạch, **không cố tối đa score**. Cấu hình khởi đầu tôi đề xuất là:

- `splatfacto-big`
- `cull_alpha_thresh = 0.005` hoặc thấp hơn một nấc nếu ROI rất mảnh
- `continue_cull_post_densification = False`
- `use_scale_regularization = True`
- bật `absgrad` nếu bạn đang train qua gsplat / rasterization path có hỗ trợ
- **chưa ưu tiên antialiased** ở vòng đầu
- nếu audit thấy pose nhiễu, cho pose optimization warmup ngắn; nếu không thì giữ pose khá cứng để tránh drift

Những lựa chọn này không phải ngẫu hứng: official docs của Nerfstudio nêu rõ quality path là hạ alpha-cull và tắt cull hậu densification; gsplat chứng minh `absgrad` cải thiện chất lượng định lượng; và scale regularization được docs nhắc đến để xử lý long/spikey Gaussians, trong khi TrimGS nhấn mạnh small-scale bias là quan trọng cho intricate details. citeturn7view0turn15view0turn21view0

Acceptance của pha này nên là: **global render ổn, pose không drift, ROI BTS chưa cần tối đa sharp nhưng không được “vỡ hình”**. Nếu ngay ở pha này BTS đã mờ hơn baseline sau khoảng 20–30% training budget, dừng và quay lại audit dữ liệu/poses thay vì đẩy thêm giờ train.

### Pha ép nét chủ thể

Đây mới là pha bứt phá. Ý tưởng là dùng **2D semantic masks + ROI-weighted sampling + ROI losses** để ép capacity vào BTS.

Literature hiện đã cho ba cơ sở rất rõ cho hướng này.  
Feature 3DGS chứng minh Gaussian Splatting có thể mang semantic features từ các 2D foundation models như **SAM** và **CLIP-LSeg**, phục vụ segmentation và language-guided editing. SAGA cho thấy có thể distill tín hiệu từ **SAM masks** sang Gaussian representation rất nhanh. CLIP-GS cho thấy việc thêm **cross-view semantic consistency** giúp semantic segmentation/view consistency tốt hơn đáng kể. Nói ngắn gọn: dùng prompt “BTS” để tạo mask/semantic guidance và ép consistency quanh chủ thể là hoàn toàn đi đúng hướng nghiên cứu, không phải “hack”. citeturn23view0turn16view1turn16view2

Ở mức implementation thực chiến, tôi khuyên **không cần nhảy thẳng vào full semantic-GS branch** ngay. Bản nhẹ hơn, EV cao hơn là:

- dùng Grounded-SAM / SAM2 / pipeline text-to-mask để lấy **BTS masks** trên training frames;
- propagate và làm sạch mask qua multi-view ở mức 2D trước;
- trong dataloader, trộn **full-image batches** với **ROI crops** quanh BTS;
- tăng loss weight cho ROI bằng perceptual losses, giữ global L1/D-SSIM vừa đủ để background không nát;
- dùng ROI metric làm cổng quyết định thăng hạng experiment.

Về metric, LPIPS là lựa chọn hợp lý vì paper gốc của nó cho thấy deep features khớp với perceptual judgments tốt hơn các metric nông; DISTS cũng được xây để thống nhất structure và texture similarity, tương quan tốt với cảm nhận chất lượng của người xem. Nếu bài của bạn thực sự có yếu tố “MultimodalText” theo đúng tên gọi và score có liên quan đến text-image alignment, CLIP similarity của crop BTS với prompt mục tiêu cũng nên được đưa vào proxy metric vì CLIP được xây để học transferable visual representations trực tiếp từ natural language supervision. citeturn11academia0turn11academia2turn11academia1

Một loss proxy thực chiến mà tôi sẽ bắt đầu như sau:

```text
L_total
= 1.0 * L1_global
+ 0.2 * D-SSIM_global
+ 1.0 * LPIPS_roi
+ 0.5 * DISTS_roi
+ 0.3 * EdgeLoss_roi
+ 0.2 * DepthReg_roi
```

Trong đó `DepthReg_roi` chỉ nên bật sau khi bạn đã xác nhận ROI masks đủ sạch. CDGS cho thấy depth regularization có confidence-aware weighting có thể cải thiện convergence ổn định hơn và tăng PSNR tới 2.31 dB trên benchmark của họ; vì vậy nếu BTS là vùng mảnh/khó/ít texture, **depth prior quanh ROI** là một đòn tăng EV rất cao. citeturn16view3

### Pha geometry rescue nếu BTS vẫn mờ

Nếu sau khi bật ROI refinement mà BTS vẫn mờ, tôi sẽ **không** chuyển sang antialiasing ngay. Tôi sẽ bật một nhánh **geometry rescue** trước:

- thêm confidence-aware depth regularization quanh BTS;
- giảm mạnh split threshold trong ROI;
- bias giữ scale nhỏ hơn trong ROI;
- trim các Gaussian lớn nhưng contribution thấp hoặc gây blur quanh object boundary;
- nếu có thể, thêm simple cross-view edge consistency trên crop BTS.

Thứ tự này được hậu thuẫn khá mạnh από literature: TrimGS nói thẳng rằng large Gaussians gây blurred patterns ở high-frequency regions; CDGS cho thấy depth regularization giúp geometry và convergence; AbsGS cho thấy phải sửa khâu split ở over-reconstructed regions thì mới lấy lại fine details. citeturn21view0turn16view3turn24view0

### Pha anti-aliasing và final render

Chỉ sau khi BTS đã sắc lên rõ ở ROI metric thì mới nên thử **antialiased rasterization / Mip-style filtering** như một pha cuối để ổn định multi-scale render, đặc biệt nếu leaderboard chấm ở độ phân giải hoặc crop scale khác với training regime. gsplat hiện hỗ trợ anti-aliased rendering theo hướng của Mip-Splatting, nhưng chính kết quả feature comparison của gsplat cho thấy lợi ích định lượng trung bình của antialiased mode nhỏ hơn Absgrad trong setting benchmark họ báo cáo. Vì vậy, antialiasing là **refinement pass**, không phải trục chính để bạn đòi từ 55 nhảy qua 80+. citeturn15view0turn16view0

## Nội dung breakout.md có thể dùng ngay

```md
# BREAKOUT

## Objective
Push score from 55 to 80+ by maximizing BTS fidelity first.
Background quality is secondary unless it damages BTS score proxy.

## Hard Thesis
The current failure mode is not lack of GPU.
It is wrong capacity allocation:
- too much capacity on easy background
- not enough densification / geometry quality on BTS
- agents are looping because they skip code+experiment audit

## Non-Negotiables
- No blind refactor.
- No rerun unless one of: data, code path, loss, metric, or renderer changed materially.
- No proposal is allowed without file/function evidence.
- No full run before a smoke run passes promotion gates.
- Every experiment must predict why score should move.

## Mandatory Audit Before Any Change
Agent must output these sections first:
1. Files read
2. Functions/classes touched
3. Existing experiments already covering similar ideas
4. Why previous attempts failed
5. Exact hypothesis for this run
6. Expected score delta
7. Kill criteria

If any section is missing, stop and do not code.

## Chosen Direction
Stay on Splatfacto/gsplat.
Do NOT migrate to a full new stack first.
Main branch:
- splatfacto-big
- absgrad / AbsGS-style densification
- lower alpha cull threshold
- disable continue-cull post densification
- scale regularization on
- BTS ROI masks
- ROI crop sampling
- ROI perceptual/depth losses
- final anti-aliased render only after BTS sharpness improves

## Training Stages

### Stage Global
Goal: stable global scene and reliable geometry.
Acceptance:
- no pose drift
- background stable
- BTS not worse than baseline in early ROI proxy

### Stage BTS-Focus
Goal: transfer capacity toward BTS.
Rules:
- at least 50% of training batches must include BTS crops
- densification threshold is stricter inside BTS ROI
- pruning/culling is more conservative inside BTS ROI
- perceptual and edge losses are weighted higher in BTS ROI

### Stage Geometry Rescue
Enable only if BTS remains blurry.
Actions:
- confidence-aware depth regularization on BTS ROI
- trim large Gaussians hurting object boundaries
- inspect cross-view inconsistency on BTS

### Stage Final
Apply antialiased rendering / Mip-style options only after BTS proxy improves.

## Promotion Gates
A smoke run is promoted only if all are true:
- ROI LPIPS improves
- ROI DISTS improves
- CLIP-on-BTS or task proxy improves
- human side-by-side confirms BTS sharper
- no significant regression on global image

If not, stop the branch.

## Kill Conditions
Stop the experiment immediately if:
- it repeats an already-tested idea
- it changes 3+ components at once
- it improves background only
- it cannot explain why BTS should sharpen
- it lacks before/after ROI diagnostics

## Required Deliverables Per Experiment
- diff summary
- config diff
- exact command
- train time estimate category: smoke or full
- side-by-side BTS crops
- ROI metrics table
- verdict: promote / kill / archive

## Forbidden Behaviors
- "let's try again" without new evidence
- "maybe tune some hypers"
- large refactor without metric hypothesis
- test full run before smoke run
- propose methods already present in repo without checking implementation
```

## Bộ luật chống loop cho agent

Phần `breakout.md` ở trên sẽ mạnh hơn nữa nếu bạn biến nó thành **contract bắt buộc** cho agent. Tôi đặc biệt khuyên bạn thêm ba cơ chế khóa cứng sau, vì chúng gần với những gì NERFIFY cho thấy là cần để tránh kiểu fail của agent tổng quát trên codebase neural fields: **interface freeze**, **dependency-order generation**, và **visual feedback theo ROI** thay vì feedback chung chung. citeturn19view0

Cơ chế thứ nhất là **evidence ledger**. Mỗi agent run phải ghi lại: file nào đã đọc, method nào đã chạy trước đây, config nào đã được thử, commit nào tạo ra kết quả ấy. Nếu không có ledger, agent sẽ tiếp tục “phát minh lại” những ý tưởng đã tồn tại trong repo hoặc đã thí nghiệm rồi.

Cơ chế thứ hai là **single-hypothesis experiments**. Một run chỉ được phép thay **một giả thuyết chính**. Ví dụ: “đổi sang absgrad”, hoặc “bật ROI crops”, hoặc “thêm depth regularization ROI”. Nếu thay ba thứ cùng lúc, bạn sẽ không biết cái gì thật sự làm điểm tăng. Đây là nguyên nhân trực tiếp khiến rất nhiều nhánh “chạy 5–6 tiếng nhưng chẳng rút ra được gì”.

Cơ chế thứ ba là **promotion by ROI evidence**. NERFIFY dùng local-window PSNR/SSIM maps và artifact-focused critique; bạn nên làm phiên bản đơn giản nhưng thực dụng hơn cho bài này: crop BTS cố định, tính LPIPS/DISTS/CLIP proxy trên crop đó, lưu montage trước–sau, và chỉ promote nhánh nào thắng ở chính ROI cần thắng. Nếu background đẹp hơn nhưng BTS không sắc hơn, branch phải chết ngay. citeturn19view0turn11academia0turn11academia2turn11academia1

## Kế hoạch ablation và điều kiện để tiến tới 80+

Tôi sẽ không chạy bài theo kiểu “một phát full training rồi cầu nguyện”. Kế hoạch hợp lý là một **ladder ablation** có cổng kill cứng:

| Nhánh | Thay đổi duy nhất | Mục tiêu kiểm chứng | Nếu thua thì xử lý |
|---|---|---|---|
| Baseline lock | Reproduce đúng branch tốt nhất hiện tại | Có đường chuẩn ROI/global rõ ràng | Không có đường chuẩn thì cấm bàn tiếp |
| Absgrad branch | Chỉ thay densification sang absgrad/AbsGS-style | BTS có nét hơn không khi split tốt hơn | Fail thì archive |
| Quality-cull branch | Chỉ hạ alpha cull + tắt post-densification cull | Fine structures có bị giữ lại hơn không | Fail thì archive |
| ROI branch | Chỉ thêm BTS crop sampling + ROI metrics | Capacity có chuyển sang BTS không | Fail thì archive |
| Depth branch | Chỉ thêm confidence-aware depth on ROI | Boundary/structure BTS có chắc hơn không | Fail thì archive |
| Final render branch | Chỉ thêm anti-aliased final render | Multi-scale consistency có nhích thêm không | Fail thì bỏ, không dây dưa |

Mỗi nhánh chỉ nên được đi tiếp sau một **smoke run ngắn** nếu nó qua các cổng sau: ROI LPIPS tốt hơn, ROI DISTS tốt hơn, crop BTS nhìn sắc hơn bằng mắt người, và không có regression nghiêm trọng ở global image. LPIPS và DISTS đáng dùng ở đây vì chúng phản ánh perceptual quality tốt hơn các metric nông thuần pixel; còn nếu bài có yếu tố text alignment, bạn thêm CLIP similarity cho crop BTS với prompt mục tiêu như một proxy phụ. citeturn11academia0turn11academia2turn11academia1

Nếu bạn buộc tôi phải chốt “nhánh nào đáng all-in”, thì câu trả lời của tôi là:

**All-in vào nhánh**  
**Splatfacto-big → absgrad → quality-biased culling → BTS ROI crop refinement → confidence-aware depth ROI → final anti-aliased render**.

Tôi **không thể bảo đảm tuyệt đối** 80+ nếu chưa biết metric leaderboard chính xác và chưa soi được đầy đủ hai file Markdown bạn upload, nhưng xét trên failure mode bạn mô tả, trên hành vi trong ảnh bạn nói, và trên bằng chứng kỹ thuật từ Splatfacto/gsplat/AbsGS/TrimGS/CDGS/SAM-CLIP-for-GS, đây là nhánh có xác suất cao nhất để tạo ra **bước nhảy thật** thay vì tiếp tục quay vòng. citeturn7view0turn15view0turn24view0turn21view0turn16view3turn23view0turn16view1turn16view2