"""
GUI Để So Sánh 5 Mô Hình và Đếm Phương Tiện Giao Thông
Sử dụng: Streamlit
- YOLOv8 để detect và đếm phương tiện
- 5 mô hình classification để phân loại

Cài đặt: pip install streamlit ultralytics
Chạy: streamlit run traffic_detection_classification_gui.py
"""

import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import cv2
from ultralytics import YOLO

# Cấu hình trang
st.set_page_config(
    page_title="Traffic Detection & Classification - So sánh 5 Mô hình",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Nhận Diện, Phân Loại và Đếm Phương Tiện Giao Thông")
st.markdown("### So sánh 5 Mô hình: VGG16, ResNet50, InceptionV3, MobileNetV2, EfficientNetB0")

# Đường dẫn mô hình - THAY ĐỔI THEO ĐƯỜNG DẪN CỦA BẠN
BASE_DIR = Path(r"D:\CV")
MODELS_DIR = BASE_DIR / "saved_models_v2"
YOLO_MODEL_NAME = "yolov8n.pt"

CLASSES_VI = ["Ô tô", "Xe máy", "Xe bus", "Xe đạp", "Người đi bộ"]
YOLO_TO_CLASS = {
    "car": 0, "motorcycle": 1, "bus": 2, "bicycle": 3, "person": 4
}

# Mapping YOLOv8 class names → Vietnamese
YOLO_TO_CLASS_VI = {
    "car": "Ô tô",
    "motorcycle": "Xe máy",
    "bus": "Xe bus",
    "bicycle": "Xe đạp",
    "person": "Người đi bộ"
}

# Load YOLOv8 model
@st.cache_resource
def load_yolo_model():
    """Load YOLOv8 model"""
    try:
        model = YOLO(YOLO_MODEL_NAME)
        st.sidebar.success("✅ Đã load YOLOv8 model")
        return model
    except Exception as e:
        st.sidebar.error(f"❌ Lỗi khi load YOLOv8: {e}")
        return None

# Load classification models
@st.cache_resource
def load_classification_models():
    """Load tất cả 5 mô hình classification (cached để tăng tốc)"""
    models = {}
    model_names = ["VGG16", "ResNet50", "InceptionV3", "MobileNetV2", "EfficientNetB0"]

    for name in model_names:
        try:
            model_files = [
                MODELS_DIR / f"{name}_final.h5",
                MODELS_DIR / f"{name}_best.h5",
                MODELS_DIR / f"{name}_epoch20.h5"
            ]

            model_path = None
            for path in model_files:
                if path.exists():
                    model_path = path
                    break

            if model_path:
                models[name] = tf.keras.models.load_model(str(model_path))
                st.sidebar.success(f"✅ Đã load {name}")
            else:
                st.sidebar.warning(f"⚠️ Không tìm thấy {name}")
        except Exception as e:
            st.sidebar.error(f"❌ Lỗi khi load {name}: {e}")

    return models

# Load models
yolo_model = load_yolo_model()
classification_models = load_classification_models()

if yolo_model is None or len(classification_models) == 0:
    st.error("❌ Không tìm thấy mô hình! Vui lòng kiểm tra đường dẫn.")
    st.stop()

# Sidebar
st.sidebar.title("⚙️ Cấu hình")

# Chọn loại file input
input_type = st.sidebar.radio(
    "Chọn loại input:",
    ["Ảnh", "Video"],
    horizontal=True
)

# File uploader - hỗ trợ cả ảnh và video
if input_type == "Ảnh":
    uploaded_file = st.sidebar.file_uploader(
        "Chọn ảnh để phân tích",
        type=["jpg", "jpeg", "png", "bmp"]
    )
else:
    uploaded_file = st.sidebar.file_uploader(
        "Chọn video để phân tích",
        type=["mp4", "avi", "mov", "mkv"]
    )

conf_threshold = st.sidebar.slider("YOLOv8 Confidence Threshold", 0.1, 0.9, 0.25, 0.05)

# Cấu hình video (chỉ hiện khi chọn video)
counting_mode = None
save_output_video = False
frame_skip = 1
if input_type == "Video":
    counting_mode = st.sidebar.selectbox(
        "Chế độ đếm:",
        ["Đếm theo từng frame", "Đếm tổng video"],
        help="⚠️ Đếm tổng video có thể double-count cùng object (chưa có tracking)"
    )
    save_output_video = st.sidebar.checkbox("Lưu video output", value=False)
    frame_skip = st.sidebar.slider("Xử lý mỗi N frame", 1, 10, 1, 
                                   help="1 = tất cả frames, 2 = cách 1 frame, ...")

# Hàm preprocess cho classification
def preprocess_for_classification(image):
    """Tiền xử lý ảnh cho classification"""
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    if len(img_array.shape) == 2:  # Grayscale
        img_array = np.stack([img_array] * 3, axis=-1)
    if img_array.shape[-1] == 4:  # RGBA
        img_array = img_array[:, :, :3]
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# Hàm xử lý video cho Streamlit với full tracking
def process_video_streamlit(video_file, yolo_model, classification_models_dict=None,
                            conf_threshold=0.25, counting_mode='per_frame', 
                            frame_skip=1, save_output=False):
    """
    Xử lý video trong Streamlit - trả về frames đã xử lý và thống kê
    """
    import tempfile
    
    # Lưu file tạm
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(video_file.read())
    tfile.close()
    video_path = tfile.name
    
    try:
        # Mở video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            st.error(f"❌ Không thể mở video")
            return None
        
        # Lấy thông tin video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Mapping YOLOv8 classes
        yolo_to_class = {
            'car': 'Ô tô',
            'motorcycle': 'Xe máy',
            'bus': 'Xe bus',
            'bicycle': 'Xe đạp',
            'person': 'Người đi bộ'
        }
        
        # Đếm phương tiện
        frame_counts_list = []
        total_counts = {cls: 0 for cls in CLASSES_VI}
        processed_frames = []
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        frame_idx = 0
        processed_count = 0
        
        # Đọc và xử lý từng frame
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames nếu cần
            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue
            
            # Chuyển BGR sang RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect với YOLOv8
            results = yolo_model(frame_rgb, conf=conf_threshold, verbose=False)
            
            # Đếm phương tiện trong frame này
            frame_counts = {cls: 0 for cls in CLASSES_VI}
            
            # Vẽ boxes và đếm
            annotated_frame = frame_rgb.copy()
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    class_id = int(box.cls[0])
                    class_name = yolo_model.names[class_id]
                    conf = float(box.conf[0])
                    
                    if class_name in yolo_to_class:
                        # Lấy tọa độ
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        
                        # Đếm
                        yolo_class = yolo_to_class[class_name]
                        frame_counts[yolo_class] += 1
                        
                        if counting_mode == 'total':
                            total_counts[yolo_class] += 1
                        
                        # Vẽ box
                        color = (0, 255, 0)
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                        label = f"{yolo_class} {conf:.2f}"
                        cv2.putText(annotated_frame, label, (x1, y1-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Lưu frame đã xử lý (lưu mỗi 10 frame để không tốn bộ nhớ)
            if processed_count % 10 == 0:
                processed_frames.append({
                    'frame_idx': frame_idx,
                    'image': annotated_frame,
                    'counts': frame_counts.copy()
                })
            
            frame_counts_list.append({
                'frame_idx': frame_idx,
                'counts': frame_counts.copy()
            })
            
            frame_idx += 1
            processed_count += 1
            
            # Cập nhật progress
            progress = frame_idx / total_frames
            progress_bar.progress(progress)
            status_text.text(f"Đã xử lý: {processed_count}/{total_frames} frames ({progress*100:.1f}%)")
        
        cap.release()
        progress_bar.empty()
        status_text.empty()
        
        # Tổng hợp kết quả
        result = {
            'processed_frames': processed_frames,
            'frame_counts': frame_counts_list if counting_mode == 'per_frame' else None,
            'total_counts': total_counts if counting_mode == 'total' else None,
            'video_info': {
                'fps': fps,
                'width': width,
                'height': height,
                'total_frames': total_frames,
                'processed_frames': processed_count
            }
        }
        
        return result
    
    finally:
        # Xóa file tạm
        import os
        if os.path.exists(video_path):
            os.unlink(video_path)

# Main content
if uploaded_file is not None:
    # Xử lý theo loại input
    if input_type == "Ảnh":
        # ========== XỬ LÝ ẢNH ==========
        # Đọc ảnh
        image = Image.open(uploaded_file)
        img_array_np = np.array(image)
        if len(img_array_np.shape) == 3 and img_array_np.shape[2] == 4:
            img_array_np = cv2.cvtColor(img_array_np, cv2.COLOR_RGBA2RGB)
        elif len(img_array_np.shape) == 2:
            img_array_np = cv2.cvtColor(img_array_np, cv2.COLOR_GRAY2RGB)

        # YOLOv8 Detection và Đếm
        st.subheader("🔍 YOLOv8 Detection và Đếm Phương Tiện")

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Ảnh gốc", use_container_width=True)

        with col2:
            # Detect với YOLOv8
            results = yolo_model(img_array_np, conf=conf_threshold, verbose=False)

            # Đếm phương tiện
            vehicle_counts = {cls: 0 for cls in CLASSES_VI}

            # Vẽ kết quả lên ảnh
            annotated_img = img_array_np.copy()
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    class_id = int(box.cls[0])
                    class_name = yolo_model.names[class_id]
                    conf = float(box.conf[0])

                    if class_name in YOLO_TO_CLASS:
                        # Đếm
                        class_idx = YOLO_TO_CLASS[class_name]
                        vehicle_counts[CLASSES_VI[class_idx]] += 1

                        # Vẽ box
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"{class_name} {conf:.2f}"
                        cv2.putText(annotated_img, label, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            st.image(annotated_img, caption="Ảnh đã detect (YOLOv8)", use_container_width=True)

            # Hiển thị số lượng
            st.markdown("#### 📊 Số lượng phương tiện (YOLOv8):")
            count_df = pd.DataFrame({
                "Loại phương tiện": list(vehicle_counts.keys()),
                "Số lượng": list(vehicle_counts.values())
            })
            st.dataframe(count_df, use_container_width=True)
            st.metric("Tổng số phương tiện", sum(vehicle_counts.values()))

        # Classification với 5 mô hình
        st.markdown("---")
        st.subheader("📊 Phân Loại Chi Tiết với 5 Mô hình")

        # Crop từng phương tiện và classify
        all_classifications = {}

        for result in results:
            boxes = result.boxes
            for box_idx, box in enumerate(boxes):
                class_id = int(box.cls[0])
                class_name = yolo_model.names[class_id]

                if class_name in YOLO_TO_CLASS:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    # Crop
                    cropped = img_array_np[y1:y2, x1:x2]
                    if cropped.size == 0:
                        continue

                    cropped_pil = Image.fromarray(cropped)
                    cropped_preprocessed = preprocess_for_classification(cropped_pil)

                    # Classify với tất cả mô hình
                    vehicle_predictions = {}
                    for model_name, model in classification_models.items():
                        pred = model.predict(cropped_preprocessed, verbose=0)
                        pred_class_idx = np.argmax(pred[0])
                        pred_class = CLASSES_VI[pred_class_idx]
                        confidence = pred[0][pred_class_idx] * 100
                        vehicle_predictions[model_name] = {
                            "class": pred_class,
                            "confidence": confidence,
                            "all_probs": pred[0]
                        }

                    all_classifications[f"Vehicle_{box_idx}"] = {
                        "yolo_class": class_name,
                        "bbox": (x1, y1, x2, y2),
                        "predictions": vehicle_predictions
                    }

        # Hiển thị kết quả
        tabs = st.tabs(["Tổng hợp", "Chi tiết từng phương tiện"] + list(classification_models.keys()))

        # Tab tổng hợp
        with tabs[0]:
            st.markdown("### Tổng hợp kết quả")

            # Bảng so sánh
            summary_data = []
            for vehicle_id, vehicle_info in all_classifications.items():
                for model_name, pred_info in vehicle_info["predictions"].items():
                    summary_data.append({
                        "Phương tiện": vehicle_id,
                        "YOLOv8 Class": vehicle_info["yolo_class"],
                        "Mô hình": model_name,
                        "Dự đoán": pred_info["class"],
                        "Độ tin cậy (%)": f"{pred_info['confidence']:.2f}"
                    })

            if summary_data:
                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df, use_container_width=True)

        # Tab chi tiết từng phương tiện
        with tabs[1]:
            for vehicle_id, vehicle_info in all_classifications.items():
                with st.expander(f"{vehicle_id} - YOLOv8: {vehicle_info['yolo_class']}"):
                    col1, col2 = st.columns(2)

                    with col1:
                        # Hiển thị ảnh crop
                        x1, y1, x2, y2 = vehicle_info["bbox"]
                        cropped = img_array_np[y1:y2, x1:x2]
                        st.image(cropped, caption=f"{vehicle_id}", use_container_width=True)

                    with col2:
                        # Kết quả từ các mô hình
                        for model_name, pred_info in vehicle_info["predictions"].items():
                            st.markdown(f"**{model_name}:**")
                            st.write(f"  - Dự đoán: {pred_info['class']}")
                            st.write(f"  - Độ tin cậy: {pred_info['confidence']:.2f}%")

        # Tabs cho từng mô hình
        for model_idx, (model_name, model) in enumerate(classification_models.items()):
            with tabs[2 + model_idx]:
                st.markdown(f"### {model_name}")

                # Thống kê
                model_predictions = [v["predictions"][model_name] for v in all_classifications.values()]
                model_classes = [p["class"] for p in model_predictions]
                model_confidences = [p["confidence"] for p in model_predictions]

                # Đếm theo class
                class_counts_model = {cls: model_classes.count(cls) for cls in CLASSES_VI}

                st.markdown("#### Đếm theo lớp:")
                count_df = pd.DataFrame({
                    "Lớp": list(class_counts_model.keys()),
                    "Số lượng": list(class_counts_model.values())
                })
                st.dataframe(count_df, use_container_width=True)

                # Biểu đồ
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.bar(class_counts_model.keys(), class_counts_model.values())
                ax.set_title(f"Đếm phương tiện - {model_name}")
                ax.set_xlabel("Loại phương tiện")
                ax.set_ylabel("Số lượng")
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(fig)
    
    elif input_type == "Video":
        # ========== XỬ LÝ VIDEO ==========
        st.subheader("🎥 Xử lý Video")
        
        counting_mode_str = 'per_frame' if counting_mode == "Đếm theo từng frame" else 'total'
        
        if counting_mode_str == 'total':
            st.warning("⚠️ Lưu ý: Đếm tổng video có thể double-count cùng object trong nhiều frame (chưa có tracking)")
        
        # Xử lý video
        with st.spinner("Đang xử lý video..."):
            video_result = process_video_streamlit(
                uploaded_file,
                yolo_model,
                classification_models_dict=classification_models if classification_models else None,
                conf_threshold=conf_threshold,
                counting_mode=counting_mode_str,
                frame_skip=frame_skip,
                save_output=save_output_video
            )
        
        if video_result:
            # Hiển thị thông tin video
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("FPS", video_result['video_info']['fps'])
            with col2:
                st.metric("Tổng số frames", video_result['video_info']['total_frames'])
            with col3:
                st.metric("Frames đã xử lý", video_result['video_info']['processed_frames'])
            
            # Hiển thị một số frame mẫu
            st.markdown("#### 📹 Frames mẫu đã xử lý:")
            sample_frames = video_result['processed_frames'][::max(1, len(video_result['processed_frames'])//6)]
            
            cols = st.columns(3)
            for idx, frame_data in enumerate(sample_frames[:6]):
                with cols[idx % 3]:
                    st.image(frame_data['image'], caption=f"Frame {frame_data['frame_idx']}", use_container_width=True)
                    # Hiển thị số lượng
                    counts_text = " | ".join([f"{cls}: {count}" for cls, count in frame_data['counts'].items() if count > 0])
                    if counts_text:
                        st.caption(counts_text)
            
            # Kết quả đếm
            st.markdown("---")
            st.subheader("📊 Kết quả đếm phương tiện")
            
            if counting_mode_str == 'per_frame':
                # Tính trung bình và max
                avg_counts = {cls: 0 for cls in CLASSES_VI}
                max_counts = {cls: 0 for cls in CLASSES_VI}
                for fc in video_result['frame_counts']:
                    for cls, count in fc['counts'].items():
                        avg_counts[cls] += count
                        max_counts[cls] = max(max_counts[cls], count)
                for cls in CLASSES_VI:
                    avg_counts[cls] /= len(video_result['frame_counts']) if video_result['frame_counts'] else 1
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("##### Trung bình mỗi frame:")
                    avg_data = {cls: round(count, 2) for cls, count in avg_counts.items() if count > 0}
                    if avg_data:
                        avg_df = pd.DataFrame({
                            "Loại phương tiện": list(avg_data.keys()),
                            "Số lượng trung bình": list(avg_data.values())
                        })
                        st.dataframe(avg_df, use_container_width=True)
                
                with col2:
                    st.markdown("##### Số lượng tối đa trong 1 frame:")
                    max_data = {cls: count for cls, count in max_counts.items() if count > 0}
                    if max_data:
                        max_df = pd.DataFrame({
                            "Loại phương tiện": list(max_data.keys()),
                            "Số lượng tối đa": list(max_data.values())
                        })
                        st.dataframe(max_df, use_container_width=True)
            else:
                st.markdown("##### Tổng số lượng (⚠️ có thể double-count):")
                total_data = {cls: count for cls, count in video_result['total_counts'].items() if count > 0}
                if total_data:
                    total_df = pd.DataFrame({
                        "Loại phương tiện": list(total_data.keys()),
                        "Tổng số lượng": list(total_data.values())
                    })
                    st.dataframe(total_df, use_container_width=True)
                    st.metric("Tổng phương tiện", sum(total_data.values()))

else:
    st.info("👈 Vui lòng upload ảnh hoặc video từ sidebar để bắt đầu phân tích")

# Footer
st.markdown("---")
st.markdown("""
### Hướng dẫn sử dụng:
1. Chọn loại input (Ảnh hoặc Video) từ sidebar
2. Upload ảnh hoặc video phương tiện giao thông
3. Xem kết quả detection và đếm từ YOLOv8
4. Xem kết quả phân loại từ 5 mô hình classification (chỉ cho ảnh)
5. Đối với video: Chọn chế độ đếm (theo frame hoặc tổng video)
6. So sánh độ tin cậy và xác suất giữa các mô hình

### Yêu cầu hệ thống:
- Python 3.7+
- TensorFlow 2.x
- Streamlit: pip install streamlit
- Ultralytics: pip install ultralytics
- Các mô hình đã được huấn luyện và lưu trong thư mục saved_models_v2/
""")
